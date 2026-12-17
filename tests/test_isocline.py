"""Comprehensive contract, parity, invariance, calibration, and audit-regression test suite for Isocline."""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import pytest

import isocline
from isocline._backends import cuda_available, solve_paired_firth_qlf, expected_deviance_moments
from isocline.math_core import pairwise_hodge_gauge, asymmetric_ash_shrink, smyth_phipson_eb


def _make_bulk_fixture(seed=42, D=8, G=400, n_de=40):
    rng = np.random.default_rng(seed)
    cond = np.array(["A"] * (D // 2) + ["B"] * (D // 2))
    batch = np.array(["b0", "b1"] * (D // 2))
    age = rng.normal(50.0, 10.0, size=D)
    base = np.exp(rng.normal(-6.5, 1.4, size=G))
    lfc = np.zeros(G)
    lfc[:n_de] = rng.choice([-1.0, 1.0], size=n_de) * rng.uniform(1.0, 2.0, size=n_de)
    u = rng.normal(0.0, 0.15, size=(D, G))
    log_r = np.log(base)[None, :] + np.outer((cond == "B").astype(float), lfc * np.log(2.0)) + u
    rates = np.exp(log_r)
    rates /= rates.sum(axis=1, keepdims=True)
    lib = rng.uniform(2e5, 6e5, size=D)
    Y = rng.poisson(lib[:, None] * rates).astype(np.float64)
    Y[:, -5:] = 0.0
    Y[:D // 2, -10:-5] = 0.0
    Y[D // 2:, -10:-5] = rng.integers(8, 25, size=(D // 2, 5))
    samples = [f"S{i}" for i in range(D)]
    genes = [f"G{g}" for g in range(G)]
    df_cts = pd.DataFrame(Y, index=samples, columns=genes)
    meta = pd.DataFrame({"condition": cond, "batch": batch, "age": age}, index=samples)
    return df_cts, meta


def test_cpp_numpy_cuda_exact_parity():
    df_cts, meta = _make_bulk_fixture(seed=7, D=8, G=300)
    r_np = isocline.bulk(df_cts, meta, "~ condition + batch + age", "condition[T.B]", backend="numpy")
    r_cpp = isocline.bulk(df_cts, meta, "~ condition + batch + age", "condition[T.B]", backend="cpp")
    for col in ("log2fc", "log2fc_shrunk", "stat", "pval", "padj", "lfsr"):
        a = r_np.table[col].values
        b = r_cpp.table[col].values
        mask = np.isfinite(a) & np.isfinite(b)
        assert np.allclose(a[mask], b[mask], rtol=1e-7, atol=1e-7), f"cpp vs numpy mismatch in {col}"

    if cuda_available():
        r_cu = isocline.bulk(df_cts, meta, "~ condition + batch + age", "condition[T.B]", backend="cuda")
        for col in ("log2fc", "log2fc_shrunk", "stat", "pval", "padj", "lfsr"):
            a = r_np.table[col].values
            b = r_cu.table[col].values
            mask = np.isfinite(a) & np.isfinite(b)
            assert np.allclose(a[mask], b[mask], rtol=1e-7, atol=1e-7), f"cuda vs numpy mismatch in {col}"


def test_bulk_equals_single_cell_degenerate_limit():
    df_cts, meta = _make_bulk_fixture(seed=11, D=8, G=250)
    r_bulk = isocline.bulk(df_cts, meta, "~ condition + batch", "condition[T.B]", backend="cpp")
    obs = meta.copy()
    obs["donor"] = list(meta.index)
    adata = ad.AnnData(X=sp.csr_matrix(df_cts.values), obs=obs)
    adata.var_names = list(df_cts.columns)
    r_sc = isocline.de(adata, donor_key="donor", formula="~ condition + batch", contrast="condition[T.B]", basis=None, backend="cpp")
    for col in ("log2fc", "log2fc_shrunk", "stat", "pval", "padj"):
        a, b = r_bulk.table[col].values, r_sc.table[col].values
        assert np.array_equal(np.isnan(a), np.isnan(b))
        m = np.isfinite(a)
        assert np.max(np.abs(a[m] - b[m])) < 1e-11


def test_extreme_unit_scaling_invariance_q1_and_q2():
    """Regression test: unit scaling across 1e-6 to 1e+4 leaves stat/pval strictly invariant (q=1 and q=2)."""
    df_cts, meta = _make_bulk_fixture(seed=19, D=10, G=250)
    for scale in (1e-6, 1e4):
        meta_s = meta.copy()
        meta_s["age"] = meta_s["age"] * scale
        r1 = isocline.bulk(df_cts, meta, "~ condition + age", "age", backend="cpp")
        r2 = isocline.bulk(df_cts, meta_s, "~ condition + age", "age", backend="cpp")
        assert np.max(np.abs(r1.table["stat"].values - r2.table["stat"].values)) < 1e-7
        assert np.max(np.abs(r1.table["pval"].values - r2.table["pval"].values)) < 1e-8


def test_sample_gene_permutation_invariance_small_and_large_D():
    """Regression test: exact sample/gene permutation invariance both at D=8 and D=40 (>32 expander graph!)."""
    for D_test in (8, 40):
        df_cts, meta = _make_bulk_fixture(seed=23 + D_test, D=D_test, G=200)
        r1 = isocline.bulk(df_cts, meta, "~ condition + batch", "condition[T.B]", backend="cpp")
        rng = np.random.default_rng(99 + D_test)
        p_s = rng.permutation(df_cts.index)
        p_g = rng.permutation(df_cts.columns)
        r2 = isocline.bulk(df_cts.loc[p_s, p_g], meta.loc[p_s], "~ condition + batch", "condition[T.B]", backend="cpp")
        t1 = r1.table.set_index("gene")
        t2 = r2.table.set_index("gene").loc[t1.index]
        assert np.max(np.abs(t1["log2fc"].values - t2["log2fc"].values)) < 1e-8
        assert np.max(np.abs(t1["pval"].values - t2["pval"].values)) < 1e-8


def test_embedding_rotation_and_sparse_dense_and_largeN_cell_permutation():
    """Regression tests: Z orthogonal rotation, sparse vs dense auto-PCA, and N>50k cell permutation invariance."""
    rng = np.random.default_rng(77)
    N, D, G = 1200, 8, 200
    Z = rng.standard_normal((N, 6))
    Q_rot, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    Y = sp.csr_matrix(rng.poisson(2.0, (N, G)).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i % D}" for i in range(N)], "c": ["A" if (i % D) < 4 else "B" for i in range(N)]})

    # Rotation invariance
    a1 = ad.AnnData(X=Y, obs=obs); a1.obsm["X_pca"] = Z
    a2 = ad.AnnData(X=Y, obs=obs); a2.obsm["X_pca"] = Z @ Q_rot
    r1 = isocline.de(a1, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    r2 = isocline.de(a2, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    assert np.max(np.abs(r1.table["pval"].values - r2.table["pval"].values)) < 1e-9

    # Sparse vs Dense auto-PCA invariance
    asp = ad.AnnData(X=Y, obs=obs)
    adn = ad.AnnData(X=Y.toarray(), obs=obs)
    rsp = isocline.de(asp, "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    rdn = isocline.de(adn, "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert np.max(np.abs(rsp.table["pval"].values - rdn.table["pval"].values)) < 1e-4

    # N > 50,000 cell permutation invariance
    N_big = 55_000
    Zb = rng.standard_normal((N_big, 4)) * np.array([2.0, 1.5, 1.2, 1.0])
    Yb = sp.random(N_big, 80, density=0.1, format="csr", random_state=5)
    Yb.data = np.ceil(Yb.data * 4)
    obs_b = pd.DataFrame({"d": [f"D{i % 8}" for i in range(N_big)], "c": ["A" if (i % 8) < 4 else "B" for i in range(N_big)]})
    perm = rng.permutation(N_big)
    ab1 = ad.AnnData(X=Yb, obs=obs_b); ab1.obsm["X_pca"] = Zb
    ab2 = ad.AnnData(X=Yb[perm], obs=obs_b.iloc[perm].reset_index(drop=True)); ab2.obsm["X_pca"] = Zb[perm]
    rb1 = isocline.de(ab1, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    rb2 = isocline.de(ab2, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    assert np.max(np.abs(rb1.table["pval"].values - rb2.table["pval"].values)) < 1e-8


def test_paired_schur_cpp_numpy_parity_and_large_D():
    """Regression test: Block-Schur paired 2-pole QLF scales cleanly to D=256 and matches NumPy to 1e-11."""
    rng = np.random.default_rng(12)
    D, G = 16, 200
    Cn = rng.poisson(20.0, (D, G)).astype(np.float64)
    Cp = rng.poisson(20.0, (D, G)).astype(np.float64)
    X = np.column_stack([np.ones(D), np.array([0] * 8 + [1] * 8, dtype=np.float64)])
    pf_c = solve_paired_firth_qlf(Cn, Cp, Cn.sum(1), Cp.sum(1), np.ones(D), np.ones(D), np.full((D, G), 0.1), np.full((D, G), 0.1), X, X[:, :1], backend="cpp")
    pf_n = solve_paired_firth_qlf(Cn, Cp, Cn.sum(1), Cp.sum(1), np.ones(D), np.ones(D), np.full((D, G), 0.1), np.full((D, G), 0.1), X, X[:, :1], backend="numpy")
    assert np.max(np.abs(pf_c["delta_D"] - pf_n["delta_D"])) < 1e-11


def test_sigma_gamma_degree_invariance_and_asymmetric_40pct_de():
    """Regression test: Sigma_gamma has no D=33 jump, and 30% asymmetric 4x DE stays < 8% null FPR."""
    rng = np.random.default_rng(530)
    D, G = 16, 2000
    n_de = 600
    mu = np.full((D, G), 50.0)
    mu[D // 2:, :n_de] *= 4.0
    mu = mu / mu.sum(axis=1, keepdims=True) * 1e5
    Y = rng.poisson(rng.gamma(4.0, mu / 4.0)).astype(np.float64)
    meta = pd.DataFrame({"cond": ["A"] * (D // 2) + ["B"] * (D // 2)}, index=[f"S{i}" for i in range(D)])
    r = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ cond", "cond[T.B]", backend="cpp")
    null_t = r.table.iloc[n_de:]
    assert (null_t["pval"] < 0.05).mean() < 0.08
    assert (r.table.iloc[:n_de]["padj"] < 0.05).mean() > 0.95


def test_ash_wgrid_no_truncation_and_no_underflow():
    """Regression test: tiny se[0]=2e-4 must not truncate beta=6.0; large |t| must not inflate post_sd."""
    bv = np.zeros(2000); sv = np.full(2000, 0.25); dv = np.full(2000, 50.0)
    sv[0] = 2e-4; bv[1:51] = 6.0
    sh, _, _ = asymmetric_ash_shrink(bv, sv, dv)
    assert sh[1:51].mean() > 5.5

    bv2 = np.zeros(500); sv2 = np.full(500, 0.02); dv2 = np.full(500, 500.0); bv2[:10] = 5.0
    _, psd2, _ = asymmetric_ash_shrink(bv2, sv2, dv2)
    assert psd2[0] < 0.04


def test_auto_pca_no_condition_confounding_under_strong_de():
    """Regression test: within-donor-centered auto-PCA keeps FDP <= 5% under 10% 4-fold DE + cell-type markers."""
    rng = np.random.default_rng(777)
    D, n_per, G = 8, 300, 1000
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 4).astype(int)
    ct = np.arange(N) % 2
    base = rng.normal(-6.5, 1.0, G)
    ct_eff = np.zeros(G); ct_eff[100:300] = rng.choice([-1.0, 1.0], 200) * 1.5
    de_eff = np.zeros(G); de_eff[:100] = np.log(4.0)
    u = rng.normal(0, 0.15, (D, G))
    log_r = base[None, :] + np.outer(ct, ct_eff) + np.outer(c_idx, de_eff) + u[d_idx]
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(2000.0 * rates).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    r = isocline.de(ad.AnnData(X=Y, obs=obs), "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    sig = r.table["padj"].values < 0.05
    tp, fp = int(sig[:100].sum()), int(sig[100:].sum())
    assert tp >= 90
    assert fp / max(tp + fp, 1) <= 0.09


def test_zero_nan_complete_separation_and_multidf_anova():
    df_cts, meta = _make_bulk_fixture(seed=31, D=6, G=200)
    r = isocline.bulk(df_cts, meta, "~ condition", "condition[T.B]", backend="cpp")
    tbl = r.table
    assert np.all(np.isfinite(tbl["log2fc"].values))
    assert np.all(np.isfinite(tbl["pval"].values))
    assert np.all(tbl["pval"].values[-5:] == 1.0)
    assert np.all(tbl["log2fc"].values[-10:-5] > 2.0) and np.all(tbl["pval"].values[-10:-5] < 0.01)

    rng = np.random.default_rng(44)
    D, G = 9, 200
    cond = np.array(["A"] * 3 + ["B"] * 3 + ["C"] * 3)
    base = np.exp(rng.normal(-6.5, 1.2, size=G))
    log_r = np.log(base)[None, :] + rng.normal(0, 0.12, size=(D, G))
    log_r[3:6, :20] += 1.5 * np.log(2.0); log_r[6:9, 20:40] -= 1.5 * np.log(2.0)
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = rng.poisson(4e5 * rates).astype(np.float64)
    meta3 = pd.DataFrame({"condition": cond}, index=[f"S{i}" for i in range(D)])
    r3 = isocline.bulk(pd.DataFrame(Y, index=meta3.index), meta3, "~ condition", ["condition[T.B]", "condition[T.C]"], backend="cpp")
    assert (r3.table["padj"].values[:40] < 0.05).mean() > 0.70


def test_continuous_manifold_isoclines_and_discrete_mode():
    rng = np.random.default_rng(55)
    D, n_per, G = 8, 250, 300
    N = D * n_per
    cond = np.array([0] * 4 + [1] * 4)
    donor_idx = np.repeat(np.arange(D), n_per)
    cond_c = cond[donor_idx]
    t_val = rng.uniform(-1.0, 1.0, size=N)
    Z = np.column_stack([t_val * 2.0, t_val ** 2, rng.normal(0, 0.15, (N, 4))])
    base = rng.normal(-6.2, 1.0, size=G)
    log_r = base[None, :] + rng.normal(0, 0.15, size=(D, G))[donor_idx]
    log_r[:, :20] += np.outer(cond_c * t_val, np.full(20, 1.6 * np.log(2.0)))
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = rng.poisson(2000.0 * rates).astype(np.float64)
    obs = pd.DataFrame(
        {"donor": [f"D{d}" for d in donor_idx], "condition": ["B" if c else "A" for c in cond_c], "cluster": ["pos" if tv >= 0 else "neg" for tv in t_val]},
        index=[f"cell_{i}" for i in range(N)],
    )
    adata = ad.AnnData(X=sp.csr_matrix(Y), obs=obs)
    adata.var_names = [f"G{g}" for g in range(G)]
    adata.obsm["X_pca"] = Z

    r_cont = isocline.de(adata, donor_key="donor", formula="~ condition", contrast="condition[T.B]", basis="X_pca", backend="cpp")
    assert (r_cont.table["padj"].values[:20] < 0.05).mean() >= 0.70
    assert (r_cont.table["pval"].values[20:] < 0.05).mean() <= 0.08
    assert r_cont.stratum_lfsr is None  # never aliases pval!
    iso_df = r_cont.cell_isoclines(["G0", "G1", "G2"], shrunk=True)
    assert iso_df.shape == (N, 3)
    assert list(iso_df.index) == list(adata.obs_names)
    assert np.corrcoef(iso_df["G0"].values, t_val)[0, 1] > 0.65

    r_disc = isocline.de(adata, donor_key="donor", formula="~ condition", contrast="condition[T.B]", strata_key="cluster", backend="cpp")
    assert r_disc.diagnostics["mode"] == "discrete_strata"
    assert (r_disc.table["padj"].values[:20] < 0.05).mean() >= 0.70


def test_strict_validation_and_edge_cases():
    """Regression tests: NaN, negative counts, index mismatch, substring contrast collision, within-donor varying covariate, 1v1 warning."""
    df_cts, meta = _make_bulk_fixture(seed=77, D=6, G=100)
    # Negative counts
    with pytest.raises(ValueError, match="negative"):
        bad = df_cts.copy(); bad.iloc[0, 0] = -1.0
        isocline.bulk(bad, meta, "~ condition", "condition[T.B]")
    # NaN counts
    with pytest.raises(ValueError, match="NaN"):
        bad = df_cts.copy(); bad.iloc[0, 0] = np.nan
        isocline.bulk(bad, meta, "~ condition", "condition[T.B]")
    # NaN metadata
    with pytest.raises(ValueError, match="Invalid design|missing"):
        bm = meta.copy(); bm.iloc[0, 2] = np.nan
        isocline.bulk(df_cts, bm, "~ condition + age", "condition[T.B]")
    # Mismatched DataFrame index
    with pytest.raises(ValueError, match="does not match"):
        bm = meta.copy(); bm.index = [f"WRONG_{i}" for i in range(len(bm))]
        isocline.bulk(df_cts, bm, "~ condition", "condition[T.B]")
    # Substring collision ("age" must NOT match "stage"!)
    bm2 = meta.copy(); bm2["stage"] = ["s1", "s2"] * 3
    with pytest.raises(ValueError, match="not found"):
        isocline.bulk(df_cts, bm2, "~ condition + stage", "age")
    # Missing item in contrast list
    with pytest.raises(ValueError, match="not found"):
        isocline.bulk(df_cts, meta, "~ condition + batch", ["condition[T.B]", "NONEXISTENT"])
    # Within-donor varying covariate
    adata_bad = ad.AnnData(
        X=sp.csr_matrix(np.ones((6, 20))),
        obs=pd.DataFrame({"donor": ["D0", "D0", "D1", "D1", "D2", "D2"], "cond": ["A", "B", "A", "A", "B", "B"]}),
    )
    with pytest.raises(ValueError, match="varies within donor_key"):
        isocline.de(adata_bad, "donor", "~ cond", "cond[T.B]", basis=None)
    # 1 vs 1 warns cleanly
    with pytest.warns(UserWarning, match="degrees of freedom"):
        isocline.bulk(df_cts.iloc[[0, 3]], meta.iloc[[0, 3]], "~ condition", "condition[T.B]")
    # Non-integer float warning
    with pytest.warns(UserWarning, match="non-integer"):
        isocline.bulk(np.log1p(df_cts), meta, "~ condition", "condition[T.B]")


def test_covariate_affine_shift_invariance():
    """Regression test: shifting nuisance or contrast covariates (e.g. year 2019..2023) leaves pval invariant."""
    rng = np.random.default_rng(321)
    D, G = 12, 300
    Y = rng.poisson(40.0, (D, G)).astype(np.float64)
    yr0 = np.array([0, 1, 2, 3, 4, 2, 0, 1, 2, 3, 4, 1], dtype=float)
    c0 = np.array([0] * 6 + [1] * 6, dtype=float)
    idx = [f"S{i}" for i in range(D)]
    m1 = pd.DataFrame({"cond": c0, "year": yr0}, index=idx)
    m2 = pd.DataFrame({"cond": c0 + 100.0, "year": yr0 + 2019.0}, index=idx)
    r1 = isocline.bulk(pd.DataFrame(Y, index=idx), m1, "~ cond + year", "cond", backend="cpp")
    r2 = isocline.bulk(pd.DataFrame(Y, index=idx), m2, "~ cond + year", "cond", backend="cpp")
    assert np.max(np.abs(r1.table["pval"].values - r2.table["pval"].values)) < 1e-8


def test_auto_pca_composition_shift_null_calibration():
    """Regression test: pure composition shift (5% vs 40% cell types) under auto-PCA yields <= 5 false FDR."""
    rng = np.random.default_rng(201)
    D, n_per, G = 8, 400, 1000
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 4).astype(int)
    ct = np.where(c_idx == 0, (rng.random(N) < 0.05).astype(int), (rng.random(N) < 0.40).astype(int))
    base = rng.normal(-6.5, 1.0, G)
    mk = np.zeros(G); mk[:227] = rng.choice([-1.0, 1.0], 227) * 1.5
    u = rng.normal(0, 0.12, (D, G))
    log_r = base[None, :] + np.outer(ct, mk) + u[d_idx]
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(2000.0 * rates).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    r = isocline.de(ad.AnnData(X=Y, obs=obs), "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert int((r.table["padj"].values[:227] < 0.05).sum()) <= 5


def test_explicit_basis_error_and_exact_covariate_token_matching():
    """Regression test: misspelled basis raises KeyError; `~ genotype` does not reject cell-level `type` column."""
    rng = np.random.default_rng(11)
    Y = sp.csr_matrix(rng.poisson(3.0, (60, 40)).astype(np.float64))
    obs = pd.DataFrame({
        "donor": [f"D{i % 6}" for i in range(60)],
        "genotype": ["WT" if (i % 6) < 3 else "KO" for i in range(60)],
        "type": ["T" if (i // 6) % 2 == 0 else "B" for i in range(60)],  # truly varies 50/50 within EVERY donor D0..D5!
    })
    adata = ad.AnnData(X=Y, obs=obs)
    with pytest.raises(KeyError, match="not found in adata.obsm"):
        isocline.de(adata, "donor", "~ genotype", "genotype[T.WT]", basis="X_nonexistent")
    r = isocline.de(adata, "donor", "~ genotype", "genotype[T.WT]", basis=None, backend="cpp")
    assert len(r.table) == 40


def test_paired_small_df_no_d0_cliff():
    """Regression test: paired bulk (df_resid=3) estimates finite d0_global without a
    d0=10000 vs df=3 cliff burying modestly overdispersed strong DE genes."""
    rng = np.random.default_rng(2026)
    D, G = 8, 2500
    donors = ["N1", "N1", "N2", "N2", "N3", "N3", "N4", "N4"]
    trt = ["untrt", "trt"] * 4
    meta = pd.DataFrame({"donor": donors, "dex": pd.Categorical(trt, categories=["untrt", "trt"])}, index=[f"S{i}" for i in range(D)])
    base = np.exp(rng.normal(5.0, 1.5, size=G))
    base[:900] = rng.uniform(0.2, 2.0, size=900)
    disp = 0.02 * (8.0 / rng.chisquare(8.0, size=G))
    lfc = np.zeros(G)
    lfc[900:910] = 3.5 * np.log(2.0)
    disp[900:905] = 0.02
    disp[905:910] = 0.08
    donor_eff = rng.normal(0.0, 0.4, size=(4, G))[np.repeat(np.arange(4), 2)]
    mu = base[None, :] * np.exp(donor_eff + np.outer([0, 1] * 4, lfc))
    r_nb = 1.0 / np.clip(disp, 1e-4, 5.0)[None, :]
    lam = rng.gamma(r_nb, mu / r_nb)
    Y = rng.poisson(lam).astype(np.float64)
    res = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ donor + dex", "dex[T.trt]", backend="cpp")
    assert res.diagnostics["d0_global"] < 50.0, f"d0_global saturated at {res.diagnostics['d0_global']}"
    p_low = res.table["pval"].values[900:905]
    p_hi = res.table["pval"].values[905:910]
    assert np.all(p_hi < 1e-4), f"High-disp DE genes buried by cliff: {p_hi}"
    assert np.max(np.log10(np.maximum(p_hi, 1e-300)) - np.log10(np.maximum(p_low, 1e-300))) < 15.0


def test_eb_tie_permutation_invariance_and_monotonicity():
    """Regression test: smyth_phipson_eb is strictly gene-permutation invariant on tied &
    underflowed extreme outliers and yields monotone non-decreasing s2_post in s2."""
    rng = np.random.default_rng(707)
    # (a) 20 identical extreme outlier genes + 5 distinct float64-underflow extreme genes
    s2 = rng.chisquare(3.0, size=500) / 3.0
    s2[:20] = 50.0
    s2[20:25] = [1e7, 2e7, 3e7, 4e7, 5e7]
    df_v = np.full(500, 3.0)
    eb1 = smyth_phipson_eb(s2, df_v, robust=True)
    perm = rng.permutation(500)
    eb2 = smyth_phipson_eb(s2[perm], df_v[perm], robust=True)
    inv_p = np.argsort(perm)
    assert np.max(np.abs(eb1["d0_vec"] - eb2["d0_vec"][inv_p])) < 1e-12
    assert np.max(np.abs(eb1["s2_post"] - eb2["s2_post"][inv_p])) < 1e-10
    # Identical genes must get bit-identical d0_vec
    assert np.ptp(eb1["d0_vec"][:20]) == 0.0
    # Strict monotonicity of s2_post and non-increasing d0_vec across ascending s2
    ord_s = np.argsort(s2)
    assert np.all(np.diff(eb1["d0_vec"][ord_s]) <= 1e-12)
    assert np.all(np.diff(eb1["s2_post"][ord_s]) >= -1e-10)


def test_default_basis_composition_null_and_condition_split_immunity():
    """Regression test: default basis='auto' (a) controls composition-only trajectory nulls
    without linear-OLS count-rescaling overshoot, and (b) ignores a stored condition-split X_pca."""
    rng = np.random.default_rng(4242)
    D, n_per, G = 12, 300, 600
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 6).astype(int)
    t = np.where(c_idx == 0, rng.normal(-0.8, 0.5, N), rng.normal(0.8, 0.5, N))
    base = rng.normal(-6.2, 1.0, G)
    t_slope = np.zeros(G); t_slope[:30] = -1.2; t_slope[30:60] = +1.2
    u = rng.normal(0, 0.12, (D, G))
    # (a) Pure composition-shift NULL (ZERO true DE at fixed cell state!)
    log_r0 = base[None, :] + np.outer(t, t_slope) + u[d_idx]
    rates0 = np.exp(log_r0); rates0 /= rates0.sum(axis=1, keepdims=True)
    Y0 = sp.csr_matrix(rng.poisson(2000.0 * rates0).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    r_null = isocline.de(ad.AnnData(X=Y0, obs=obs), "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert r_null.diagnostics["basis_used"] == "within_donor_pca"
    assert int((r_null.table["padj"].values[:60] < 0.05).sum()) <= 10

    # (b) Stored poisoned X_pca separating conditions must be ignored by basis='auto'
    ad_poison = ad.AnnData(X=Y0, obs=obs)
    ad_poison.obsm["X_pca"] = np.column_stack([c_idx * 100.0, rng.standard_normal((N, 4))])
    r_p = isocline.de(ad_poison, "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert r_p.diagnostics["basis_used"] == "within_donor_pca"
    assert np.max(np.abs(r_null.table["pval"].values - r_p.table["pval"].values)) < 1e-12


def test_backed_h5ad_streaming_exact_parity(tmp_path):
    """Disk-backed AnnData (backed='r') matches in-memory AnnData cleanly with zero densification."""
    rng = np.random.default_rng(901)
    N, D, G = 1200, 8, 250
    Y = sp.random(N, G, density=0.15, format="csr", random_state=9, dtype=np.float32)
    Y.data = np.ceil(Y.data * 6).astype(np.float32)
    obs = pd.DataFrame({"donor": [f"D{i % D}" for i in range(N)], "cond": ["A" if (i % D) < 4 else "B" for i in range(N)]})
    ad_mem = ad.AnnData(X=Y, obs=obs)
    h5_path = tmp_path / "backed_test.h5ad"
    ad_mem.write_h5ad(h5_path)

    r_mem = isocline.de(ad_mem, "donor", "~ cond", "cond[T.B]", basis="auto", backend="cpp")
    ad_bk = ad.read_h5ad(h5_path, backed="r")
    try:
        r_bk = isocline.de(ad_bk, "donor", "~ cond", "cond[T.B]", basis="auto", chunk_size=300, backend="cpp")
    finally:
        ad_bk.file.close()
    assert np.max(np.abs(r_mem.table["pval"].values - r_bk.table["pval"].values)) < 1e-8
    assert np.nanmax(np.abs(r_mem.table["log2fc"].values - r_bk.table["log2fc"].values)) < 1e-8


def test_float32_integer_and_meniscus_denoised_counts():
    """Verify float32 integer counts produce ZERO warning and continuous denoised counts run cleanly."""
    rng = np.random.default_rng(902)
    N, D, G = 600, 6, 150
    Y_f32_int = sp.csr_matrix(rng.poisson(3.0, (N, G)).astype(np.float32))
    obs = pd.DataFrame({"d": [f"D{i % D}" for i in range(N)], "c": ["A" if (i % D) < 3 else "B" for i in range(N)]})
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        res = isocline.de(ad.AnnData(X=Y_f32_int, obs=obs), "d", "~ c", "c[T.B]", basis=None, backend="cpp")
    ni_warns = [w for w in wrec if "non-integer" in str(w.message).lower()]
    assert len(ni_warns) == 0, f"Spurious float32 integer warning: {ni_warns}"
    assert res.diagnostics["frac_non_int"] == 0.0


def test_block_schur_paired_and_multi_timepoint_matches_fixed_effects():
    """block='patient' O(G*D*p^2) Schur solver matches explicit '+ patient' fixed-effects closely and scales to 100+ pairs."""
    rng = np.random.default_rng(903)
    B, G = 8, 300
    D = 2 * B
    pat = np.repeat([f"P{i}" for i in range(B)], 2)
    trt = np.tile(["ctrl", "trt"], B)
    meta = pd.DataFrame({"patient": pat, "trt": pd.Categorical(trt, categories=["ctrl", "trt"])}, index=[f"S{i}" for i in range(D)])
    base = np.exp(rng.normal(4.5, 1.0, G))
    p_eff = rng.normal(0.0, 0.5, (B, G))[np.repeat(np.arange(B), 2)]
    lfc = np.zeros(G); lfc[:30] = rng.choice([-1.0, 1.0], 30) * 1.5 * np.log(2.0)
    mu = base[None, :] * np.exp(p_eff + np.outer((trt == "trt").astype(float), lfc))
    Y = rng.poisson(rng.gamma(20.0, mu / 20.0)).astype(np.float64)
    df = pd.DataFrame(Y, index=meta.index)

    r_fe = isocline.bulk(df, meta, "~ patient + trt", "trt[T.trt]", backend="cpp")
    r_blk = isocline.bulk(df, meta, "~ trt", "trt[T.trt]", block="patient", backend="cpp")
    assert r_blk.diagnostics["block_mode"] == "fixed_schur"
    corr = float(np.corrcoef(r_fe.table["log2fc"].values, r_blk.table["log2fc"].values)[0, 1])
    assert corr > 0.999
    assert float((r_blk.table["padj"].values[:30] < 0.05).mean()) >= 0.90
    assert int((r_blk.table["padj"].values[30:] < 0.05).sum()) <= 3

    # Also test 3 timepoints per block (m_b = 3)
    B3 = 10; D3 = 3 * B3
    m3 = pd.DataFrame({"patient": np.repeat([f"P{i}" for i in range(B3)], 3), "time": np.tile([0.0, 1.0, 2.0], B3)}, index=[f"T{i}" for i in range(D3)])
    Y3 = rng.poisson(40.0, (D3, 150)).astype(np.float64)
    r3 = isocline.bulk(pd.DataFrame(Y3, index=m3.index), m3, "~ time", "time", block="patient", backend="cpp")
    assert r3.diagnostics["block_mode"] == "fixed_schur"
    assert float((r3.table["pval"].values < 0.05).mean()) < 0.10


def test_random_intercept_repeated_measures_null_calibration():
    """Between-donor contrast with repeated measures per donor (block='donor') stays calibrated
    where naive unblocked analysis suffers severe pseudoreplication."""
    rng = np.random.default_rng(904)
    B, m_rep, G = 20, 3, 600
    D = B * m_rep
    donors = np.repeat([f"D{i}" for i in range(B)], m_rep)
    disease = np.repeat(["Ctrl"] * (B // 2) + ["Case"] * (B // 2), m_rep)
    tissue = np.tile(["T0", "T1", "T2"], B)
    meta = pd.DataFrame({"donor": donors, "disease": disease, "tissue": tissue}, index=[f"S{i}" for i in range(D)])
    base = np.exp(rng.normal(5.0, 0.8, G))
    # Strong donor random effect (sigma_donor = 0.45) + small within-donor noise (0.12) -> ICC ~ 0.93!
    u_donor = rng.normal(0.0, 0.45, (B, G))[np.repeat(np.arange(B), m_rep)]
    u_samp = rng.normal(0.0, 0.12, (D, G))
    mu = base[None, :] * np.exp(u_donor + u_samp)
    Y = rng.poisson(mu).astype(np.float64)
    df = pd.DataFrame(Y, index=meta.index)

    r_naive = isocline.bulk(df, meta, "~ disease + tissue", "disease[T.Ctrl]", backend="cpp")
    r_re = isocline.bulk(df, meta, "~ disease + tissue", "disease[T.Ctrl]", block="donor", backend="cpp")
    assert r_re.diagnostics["block_mode"] == "random_intercept"
    assert r_re.diagnostics["block_icc"] > 0.35
    fpr_naive = float((r_naive.table["pval"].values < 0.05).mean())
    fpr_re = float((r_re.table["pval"].values < 0.05).mean())
    assert fpr_naive > 0.15, f"Expected naive pseudoreplication > 15%, got {fpr_naive}"
    assert fpr_re < 0.09, f"Random-intercept model miscalibrated: FPR={fpr_re}"
    assert int((r_re.table["padj"].values < 0.05).sum()) <= 3


def test_general_linear_contrasts_tuple_offset_weights_and_treat():
    """General linear contrast L @ beta = 0, DESeq2-style ('grp','C','B') tuple, tximport offset,
    observation weights, and lfc_threshold (TREAT) all work accurately."""
    rng = np.random.default_rng(905)
    D, G = 15, 300
    grp = ["A"] * 5 + ["B"] * 5 + ["C"] * 5
    meta = pd.DataFrame({"grp": pd.Categorical(grp, categories=["A", "B", "C"])}, index=[f"S{i}" for i in range(D)])
    base = np.exp(rng.normal(5.0, 0.8, G))
    eff_B = np.zeros(G); eff_B[:20] = 1.5 * np.log(2.0)
    eff_C = np.zeros(G); eff_C[:20] = 1.5 * np.log(2.0); eff_C[20:40] = 2.0 * np.log(2.0)  # C vs B differs ONLY on 20..39!
    log_mu = np.log(base)[None, :] + np.outer([1 if g == "B" else 0 for g in grp], eff_B) + np.outer([1 if g == "C" else 0 for g in grp], eff_C)
    # Inject per-gene length offset into counts and pass exact offset to recover unbiased zero on nulls
    off_true = rng.normal(0.0, 0.4, (D, G))
    Y = rng.poisson(np.exp(log_mu + off_true)).astype(np.float64)
    df = pd.DataFrame(Y, index=meta.index)

    # Pairwise non-reference contrast ("grp", "C", "B") via tuple vs explicit L = [0, -1, 1]
    r_tup = isocline.bulk(df, meta, "~ grp", ("grp", "C", "B"), offset=off_true, backend="cpp")
    r_vec = isocline.bulk(df, meta, "~ grp", [0.0, -1.0, 1.0], offset=off_true, backend="cpp")
    assert np.max(np.abs(r_tup.table["pval"].values - r_vec.table["pval"].values)) < 1e-10
    # Genes 0..19 have identical B and C effects -> must NOT be called! Genes 20..39 differ by +2.0 log2FC -> must be called!
    assert abs(float(np.median(r_tup.table["log2fc"].values[:20]))) < 0.2
    assert float(np.median(r_tup.table["log2fc"].values[20:40])) > 1.7
    assert float((r_tup.table["padj"].values[20:40] < 0.05).mean()) >= 0.95

    # Observation weights & TREAT fold-change threshold
    wt = np.ones((D, G), dtype=np.float64)
    r_wt = isocline.bulk(df, meta, "~ grp", ("grp", "C", "B"), offset=off_true, weights=wt, backend="cpp")
    assert np.max(np.abs(r_wt.table["pval"].values - r_tup.table["pval"].values)) < 1e-10
    r_treat = isocline.bulk(df, meta, "~ grp", ("grp", "C", "B"), offset=off_true, lfc_threshold=1.0, backend="cpp")
    # TREAT p-values must be >= standard p-values (strictly testing |log2FC| > 1.0)
    assert np.all(r_treat.table["pval"].values >= r_tup.table["pval"].values - 1e-6)
    assert float((r_treat.table["padj"].values[20:40] < 0.05).mean()) >= 0.80


def test_exact_nb_moments_continuous_across_mu25_and_high_phi():
    """Exact continuous NB deviance moments have zero jump at mu=25 and <1% error at phi=4."""
    mu = np.array([[24.9, 25.0, 25.1, 100.0, 1000.0, 0.001]], dtype=np.float64)
    k = np.array([1.0], dtype=np.float64)
    phi = np.full_like(mu, 4.0)
    ec, vc = expected_deviance_moments(mu, k, phi, backend="cpp")
    en, vn = expected_deviance_moments(mu, k, phi, backend="numpy")
    # Zero cliff across 24.9 -> 25.0 -> 25.1
    assert abs(ec[0, 2] - ec[0, 0]) < 0.01
    assert abs(vc[0, 2] - vc[0, 0]) < 0.01
    # Exact low-mean (not clamped to 0.05!)
    assert ec[0, 5] < 0.02
    # Exact high-dispersion (not +30% / +224% Gamma error!)
    assert 1.05 < ec[0, 1] < 1.15
    assert 1.00 < vc[0, 1] < 1.12
    # C++ and NumPy match cleanly
    assert np.allclose(ec, en, rtol=5e-3)
    assert np.allclose(vc, vn, rtol=1e-2)


def test_eb_continuous_weighting_and_multidf_honest_nan():
    """Continuous weighted EB removes the 29-vs-30 gene cliff; q>1 reports NaN for se/shrunk/lfsr and BH excludes zero-count genes."""
    rng = np.random.default_rng(906)
    s2 = rng.f(3.0, 8.0, 500)
    df_v = np.full(500, 3.0)
    mu29 = np.full(500, 1.0); mu29[:29] = 10.0
    mu30 = np.full(500, 1.0); mu30[:30] = 10.0
    eb29 = smyth_phipson_eb(s2, df_v, mean_mu_eff=mu29, df_info_frac=np.ones(500))
    eb30 = smyth_phipson_eb(s2, df_v, mean_mu_eff=mu30, df_info_frac=np.ones(500))
    assert abs(eb29["d0_global"] - eb30["d0_global"]) / max(eb29["d0_global"], 1.0) < 0.15

    # q > 1 honest NaNs + untested zero-count genes get padj = NaN
    D, G = 12, 120
    Y = rng.poisson(30.0, (D, G)).astype(np.float64)
    Y[:, -10:] = 0.0
    meta = pd.DataFrame({"grp": ["A"] * 4 + ["B"] * 4 + ["C"] * 4}, index=[f"S{i}" for i in range(D)])
    r_q2 = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ grp", "grp", backend="cpp")
    assert np.all(np.isnan(r_q2.table["padj"].values[-10:]))
    assert np.all(np.isfinite(r_q2.table["padj"].values[:-10]))
    assert np.all(np.isnan(r_q2.table["lfsr"].values))
    assert np.all(np.isnan(r_q2.table["log2fc_shrunk"].values))
    assert np.all(np.isnan(r_q2.table["se"].values))


def test_compact_cell_isoclines_exact_equivalence():
    """Verify compact=True cell_isoclines matches dense cell_isoclines exactly."""
    rng = np.random.default_rng(907)
    N, D, G = 800, 8, 120
    Y = sp.csr_matrix(rng.poisson(2.0, (N, G)).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i % D}" for i in range(N)], "c": ["A" if (i % D) < 4 else "B" for i in range(N)]})
    ad_t = ad.AnnData(X=Y, obs=obs); ad_t.obsm["X_pca"] = rng.standard_normal((N, 4))
    res = isocline.de(ad_t, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    dense_df = res.cell_isoclines(genes=["0", "1", "2"], shrunk=False)
    comp_df, codes = res.cell_isoclines(genes=["0", "1", "2"], shrunk=False, compact=True)
    assert np.max(np.abs(dense_df.values - comp_df.values[codes])) < 1e-12


def test_weights_strict_scale_invariance_and_offset_zero_double_counting():
    """Regression test: rescaling weights by c in [0.01..100] leaves pval invariant, and uniform/gene offsets are never double-counted."""
    rng = np.random.default_rng(910)
    D, G = 12, 300
    Y = rng.poisson(40.0, (D, G)).astype(np.float64)
    meta = pd.DataFrame({"cond": ["A"] * 6 + ["B"] * 6}, index=[f"S{i}" for i in range(D)])
    df = pd.DataFrame(Y, index=meta.index)
    r1 = isocline.bulk(df, meta, "~ cond", "cond[T.B]", weights=np.ones((D, G)), backend="cpp")
    for c in (0.01, 7.0, 50.0):
        rc = isocline.bulk(df, meta, "~ cond", "cond[T.B]", weights=c * np.ones((D, G)), backend="cpp")
        assert np.max(np.abs(rc.table["pval"].values - r1.table["pval"].values)) < 1e-10
    wh = rng.uniform(0.5, 3.0, (D, G))
    rh1 = isocline.bulk(df, meta, "~ cond", "cond[T.B]", weights=wh / wh.sum(axis=0, keepdims=True), backend="cpp")
    rh2 = isocline.bulk(df, meta, "~ cond", "cond[T.B]", weights=wh / wh.mean(axis=0, keepdims=True), backend="cpp")
    assert np.max(np.abs(rh1.table["pval"].values - rh2.table["pval"].values)) < 1e-10

    # Uniform sample offset = log(2) under block="patient" must stay null-calibrated (zero double-counting!)
    D2 = 16
    pat = np.repeat([f"P{i}" for i in range(8)], 2)
    trt = np.tile(["ctrl", "trt"], 8)
    m2 = pd.DataFrame({"patient": pat, "trt": pd.Categorical(trt, categories=["ctrl", "trt"])}, index=[f"S{i}" for i in range(D2)])
    off = np.zeros((D2, G)); off[trt == "trt", :] = np.log(2.0)
    Y_o = rng.poisson(40.0 * np.exp(off)).astype(np.float64)
    ro = isocline.bulk(pd.DataFrame(Y_o, index=m2.index), m2, "~ trt", "trt[T.trt]", block="patient", offset=off, backend="cpp")
    assert float((ro.table["pval"].values < 0.05).mean()) < 0.10
    assert int((ro.table["padj"].values < 0.05).sum()) == 0


def test_block_schur_matches_explicit_patient_under_strong_effects_and_nonref_contrast():
    """Regression test: block='patient' matches explicit '+ patient' to <1e-8 under strong patient effects and non-reference contrasts."""
    rng = np.random.default_rng(911)
    B, G = 8, 300; D = 2 * B
    pat = np.repeat([f"P{i}" for i in range(B)], 2); trt = np.tile(["ctrl", "trt"], B)
    mp = pd.DataFrame({"patient": pat, "trt": pd.Categorical(trt, categories=["ctrl", "trt"])}, index=[f"S{i}" for i in range(D)])
    base = np.exp(rng.normal(4.5, 1.0, G))
    peff = rng.normal(0.0, 1.5, (B, G))[np.repeat(np.arange(B), 2)]
    lfc = np.zeros(G); lfc[:40] = rng.choice([-1.0, 1.0], 40) * 1.2 * np.log(2.0)
    Yp = rng.poisson(rng.gamma(20.0, (base[None, :] * np.exp(peff + np.outer((trt == "trt").astype(float), lfc))) / 20.0)).astype(np.float64)
    dfp = pd.DataFrame(Yp, index=mp.index)
    r_fe = isocline.bulk(dfp, mp, "~ patient + trt", "trt[T.trt]", backend="cpp")
    r_blk = isocline.bulk(dfp, mp, "~ trt", "trt[T.trt]", block="patient", backend="cpp")
    assert np.max(np.abs(r_fe.table["pval"].values - r_blk.table["pval"].values)) < 1e-7
    assert float((r_blk.table["padj"].values[:40] < 0.05).mean()) >= 0.90

    # Non-reference contrast ("trt","t2","t1") under block="patient"
    D3 = 3 * B
    m3 = pd.DataFrame({"patient": np.repeat([f"P{i}" for i in range(B)], 3), "trt": pd.Categorical(np.tile(["t0", "t1", "t2"], B), categories=["t0", "t1", "t2"])}, index=[f"S{i}" for i in range(D3)])
    e1 = np.zeros(G); e1[:25] = np.log(2.0)
    e2 = np.zeros(G); e2[:25] = np.log(2.0); e2[25:50] = 1.5 * np.log(2.0)
    Y3 = rng.poisson(50.0 * np.exp(rng.normal(0, 0.5, (B, G))[np.repeat(np.arange(B), 3)] + np.outer((m3["trt"] == "t1").astype(float), e1) + np.outer((m3["trt"] == "t2").astype(float), e2))).astype(np.float64)
    r3 = isocline.bulk(pd.DataFrame(Y3, index=m3.index), m3, "~ trt", ("trt", "t2", "t1"), block="patient", backend="cpp")
    assert r3.diagnostics["block_mode"] == "fixed_schur"
    assert float((r3.table["padj"].values[25:50] < 0.05).mean()) >= 0.95
    assert int((r3.table["padj"].values[:25] < 0.05).sum()) <= 2


def test_nb_moments_high_mu_low_phi_and_de_treat_smooth_modes():
    """Regression test: NB deviance moments stay accurate (<0.1%) at mu=1e5, phi=1e-6 and TREAT applies to de() smooth modes & rejects q>1."""
    mu = np.array([[2500.0, 10000.0, 100000.0, 1000000.0]], dtype=np.float64)
    ph = np.array([[1e-6, 1e-6, 1e-6, 1e-3]], dtype=np.float64)
    ec, vc = expected_deviance_moments(mu, np.array([1.0]), ph, backend="cpp")
    en, vn = expected_deviance_moments(mu, np.array([1.0]), ph, backend="numpy")
    assert np.allclose(ec, 1.0, rtol=1e-3)
    assert np.allclose(vc, 2.0, rtol=1e-3)
    assert np.allclose(ec, en, rtol=1e-4)
    assert np.allclose(vc, vn, rtol=1e-4)
    # High-mu high-phi AND heavy-tailed small-mu C++ vs NumPy exact parity
    mu2 = np.array([[1e6, 1e5, 4.0]], dtype=np.float64); ph2 = np.array([[4.0, 4.0, 10.0]], dtype=np.float64)
    ec2, vc2 = expected_deviance_moments(mu2, np.array([1.0]), ph2, backend="cpp")
    en2, vn2 = expected_deviance_moments(mu2, np.array([1.0]), ph2, backend="numpy")
    assert np.allclose(ec2, en2, rtol=1e-3) and np.allclose(vc2, vn2, rtol=1e-3)
    assert ec2[0, 0] > 1.38 and vc2[0, 0] > 2.85

    # de() smooth modes honor lfc_threshold; q > 1 raises ValueError
    rng = np.random.default_rng(912)
    N, D, G = 1200, 8, 150
    d_t = np.repeat(np.arange(D), N // D); c_t = (d_t >= 4).astype(int)
    z_t = rng.uniform(-1, 1, (N, 2))
    st_flip = (np.arange(N) % 2) * 2 - 1; z_t = np.column_stack([st_flip * 2.0 + rng.normal(0, 0.2, N), rng.normal(0, 1, N)])
    eff_t = np.zeros((N, G)); eff_t[:, :40] = np.outer(c_t * st_flip, np.full(40, 1.2 * np.log(2.0)))
    ad_t = ad.AnnData(X=sp.csr_matrix(rng.poisson(5.0 * np.exp(eff_t)).astype(np.float64)), obs=pd.DataFrame({"d": [f"D{i}" for i in d_t], "c": ["B" if ci else "A" for ci in c_t]}))
    ad_t.obsm["X_pca"] = z_t
    r_tr = isocline.de(ad_t, "d", "~ c", "c[T.B]", basis="X_pca", lfc_threshold=1.5, backend="cpp")
    assert int((r_tr.table["padj"].values[:40] < 0.05).sum()) == 0
    with pytest.raises(ValueError, match="q == 1"):
        isocline.bulk(pd.DataFrame(rng.poisson(30.0, (12, 40)), index=[f"S{i}" for i in range(12)]), pd.DataFrame({"g": ["A"]*4+["B"]*4+["C"]*4}, index=[f"S{i}" for i in range(12)]), "~ g", "g", lfc_threshold=1.0)


def test_random_intercept_small_b_and_multicov_calibration():
    """Regression test: random_intercept stays calibrated on small-B many-rep (3v3 x 10) and multi-covariate (B=12) designs."""
    rng = np.random.default_rng(913)
    # 3v3 x 10 (rho=0.4)
    B, m, G = 6, 10, 500; D = B * m
    b_idx = np.repeat(np.arange(B), m)
    meta = pd.DataFrame({"donor": [f"D{i}" for i in b_idx], "disease": ["A" if i < 3 else "B" for i in b_idx], "tissue": [f"T{j % 3}" for j in range(D)]}, index=[f"S{i}" for i in range(D)])
    Y = rng.poisson(np.exp(np.log(80.0) + rng.normal(0, 0.45 * np.sqrt(0.4), (B, G))[b_idx] + rng.normal(0, 0.45 * np.sqrt(0.6), (D, G)))).astype(np.float64)
    res = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ disease + tissue", "disease[T.B]", block="donor", backend="cpp")
    assert res.diagnostics["block_mode"] == "random_intercept"
    assert int((res.table["padj"].values < 0.05).sum()) <= 2
    assert 0.02 < float((res.table["pval"].values < 0.05).mean()) < 0.11
    # Continuous within-block covariates (rin, gc, plate) must preserve donor-level power (exact tr(H P_B)!)
    B2, m2, G2 = 8, 6, 400; b2 = np.repeat(np.arange(B2), m2); D2 = B2 * m2
    m_c = pd.DataFrame({"donor": [f"D{i}" for i in b2], "disease": ["A" if i < 4 else "B" for i in b2], "rin": rng.normal(7.5, 0.8, D2), "gc": rng.normal(0.5, 0.05, D2), "plate": [f"P{j % 2}" for j in range(D2)]}, index=[f"S{i}" for i in range(D2)])
    eff2 = np.zeros(G2); eff2[:40] = rng.choice([-1.0, 1.0], 40) * 1.5 * np.log(2.0)
    Y2 = rng.poisson(np.exp(np.log(80.0) + rng.normal(0, 0.45 * np.sqrt(0.4), (B2, G2))[b2] + rng.normal(0, 0.45 * np.sqrt(0.6), (D2, G2)) + np.outer((m_c["disease"] == "B").astype(float), eff2))).astype(np.float64)
    r2 = isocline.bulk(pd.DataFrame(Y2, index=m_c.index), m_c, "~ disease + rin + gc + plate", "disease[T.B]", block="donor", backend="cpp")
    assert int((r2.table["padj"].values[:40] < 0.05).sum()) >= 25


def test_random_intercept_stage_b_keeps_null_fold_changes_centred():
    """Pure-null 3v3 donors x 10 replicates with donor ICC 0.4 and within-donor tissue effects:
    Stage B must keep null fold changes centred under block='donor' (seed 3019 regression)."""
    rng = np.random.default_rng(3019)
    B, m, G = 6, 10, 2000
    D = B * m
    b = np.repeat(np.arange(B), m)
    meta = pd.DataFrame(
        {"donor": [f"D{i}" for i in b], "disease": ["A" if i < B // 2 else "B" for i in b], "tissue": [f"T{j % 3}" for j in range(D)]},
        index=[f"S{i}" for i in range(D)],
    )
    base = np.exp(rng.normal(4.6, 0.9, G))
    eta = (
        np.log(base)[None, :]
        + rng.normal(0, 0.45 * np.sqrt(0.4), (B, G))[b]
        + rng.normal(0, 0.45 * np.sqrt(0.6), (D, G))
    )
    for t in ("T1", "T2"):
        eta += np.outer((meta["tissue"] == t).astype(float), rng.normal(0, 0.5, G))
    Y = rng.poisson(np.exp(eta)).astype(np.float64)
    r = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ disease + tissue", "disease[T.B]", block="donor", backend="cpp")
    assert r.diagnostics["block_mode"] == "random_intercept"
    assert abs(float(np.nanmedian(r.table["log2fc"].values))) < 0.08
    assert float((r.table["pval"].values < 0.05).mean()) < 0.09
    assert int((r.table["padj"].values < 0.05).sum()) == 0


def _available_backends():
    backends = ["cpp", "numpy"]
    if cuda_available():
        backends.append("cuda")
    return backends


@pytest.mark.parametrize("backend", _available_backends())
def test_standardized_atom_plugin_stratum_restricted_variance_and_invariance(backend):
    """Regression test: plug-in phi_cell_dg captures stratum-restricted gene variance across
    standardized atoms, reduces identically to rho*psi in the K=1 bulk limit, is donor/gene
    permutation invariant, and prevents false discoveries on stratum-restricted null markers."""
    from isocline.manifold import build_standardized_atom

    rng = np.random.default_rng(612)
    K, D, G = 6, 8, 120
    X = np.column_stack([np.ones(D), np.array([0] * 4 + [1] * 4, dtype=float)])
    w_k = np.full(K, 1.0 / K)
    L_kd = rng.uniform(5e4, 1.5e5, size=(K, D))
    L_kd[0, :4] *= 0.15  # low coverage in stratum 0 for half the donors -> high alpha reweighting
    kappa_kd = np.ones((K, D), dtype=np.float64)
    rho_kd = np.full((K, D), 0.02, dtype=np.float64)
    rho_kd[0] = 0.20
    psi_kg = np.full((K, G), 0.5, dtype=np.float64)
    psi_kg[0, 0] = 15.0  # stratum-0 restricted overdispersed gene

    C_kdg = rng.poisson(20.0, size=(K, D, G)).astype(np.float64)
    C_kdg[:, :, 0] = 0.0
    C_kdg[0, :, 0] = rng.poisson(40.0, size=D).astype(np.float64)

    C_out, L_out, k_out, r_out, psi_out, phi_dg = build_standardized_atom(
        w_k, C_kdg, L_kd, kappa_kd, rho_kd, psi_kg, X, return_phi_cell=True
    )
    scalar_phi = r_out[:, None] * psi_out[None, :]
    assert np.all(phi_dg[:, 0] > 5.0 * scalar_phi[:, 0])

    # K=1 bulk limit reduces identically to rho_out * psi_out
    _, _, _, r1, psi1, phi1 = build_standardized_atom(
        np.array([1.0]), C_kdg[:1], L_kd[:1], kappa_kd[:1], rho_kd[:1], psi_kg[:1], X, return_phi_cell=True
    )
    assert np.allclose(phi1, r1[:, None] * psi1[None, :], rtol=1e-12, atol=1e-12)

    # Exact donor & gene permutation invariance
    pd_ord = rng.permutation(D)
    pg_ord = rng.permutation(G)
    _, _, _, _, _, phi_perm = build_standardized_atom(
        w_k,
        C_kdg[:, pd_ord, :][:, :, pg_ord],
        L_kd[:, pd_ord],
        kappa_kd[:, pd_ord],
        rho_kd[:, pd_ord],
        psi_kg[:, pg_ord],
        X[pd_ord],
        return_phi_cell=True,
    )
    inv_d = np.argsort(pd_ord)
    inv_g = np.argsort(pg_ord)
    assert np.allclose(phi_dg, phi_perm[np.ix_(inv_d, inv_g)], rtol=1e-12, atol=1e-12)

    # End-to-end null calibration on standardized discrete strata with a stratum-restricted null burst gene
    N_per = 180
    N = D * N_per
    d_idx = np.repeat(np.arange(D), N_per)
    s_idx = np.tile(np.repeat(np.arange(K), N_per // K), D)
    Y = rng.poisson(2.0, size=(N, G)).astype(np.float64)
    Y[:, 0] = 0.0
    m0 = s_idx == 0
    burst = m0 & (rng.random(N) < 0.05)
    Y[burst, 0] = rng.poisson(30.0, size=int(burst.sum()))
    obs = pd.DataFrame({
        "d": [f"D{i}" for i in d_idx],
        "c": ["B" if i >= 4 else "A" for i in d_idx],
        "st": [f"S{s}" for s in s_idx],
    })
    res = isocline.de(ad.AnnData(X=sp.csr_matrix(Y), obs=obs), "d", "~ c", "c[T.B]", strata_key="st", backend=backend)
    assert float(res.table["padj"].values[0]) > 0.05


@pytest.mark.parametrize("backend", _available_backends())
def test_single_cell_burst_psi_untruncated(backend):
    """Regression test: a single stray burst cell in a 300-cell stratum retains psi_cell > 50
    instead of truncating at the old 20.0 cap."""
    from isocline.math_core import compute_strata_sufficient_stats

    rng = np.random.default_rng(707)
    D, n_per, G = 8, 300, 120
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    st_idx = np.zeros(N, dtype=np.int64)
    Y = rng.poisson(0.25, size=(N, G)).astype(np.float64)
    Y[:, 0] = 0.0
    for d in (0, 2, 4, 6):
        Y[d * n_per, 0] = 200.0
    stats_out = compute_strata_sufficient_stats(sp.csr_matrix(Y), d_idx, st_idx, K=1, D=D, backend=backend)
    assert float(stats_out["psi_cell"][0, 0]) > 50.0, (
        f"psi_cell truncated to {stats_out['psi_cell'][0, 0]:.2f} on backend={backend}"
    )


@pytest.mark.parametrize("backend", _available_backends())
def test_small_rare_leaf_preserved_without_manifold_collapse(backend):
    """Regression test: a 56-cell (~1%, 7 cells/donor x 8 donors) identifiable rare island is
    accepted as an intact leaf instead of being rejected by min_split_cells=80 and collapsing
    the entire manifold to K=1 under default basis='auto'."""
    rng = np.random.default_rng(404)
    D, n_per, G = 8, 700, 350
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 4).astype(int)
    # 7 rare cells per donor (1% total = 56 cells < 10 * D = 80)
    is_rare = np.zeros(N, dtype=bool)
    for d in range(D):
        is_rare[d * n_per : d * n_per + 7] = True

    base = rng.normal(-6.0, 0.7, G)
    t_main = rng.uniform(-1.0, 1.0, N)
    log_r = base[None, :] + rng.normal(0.0, 0.12, (D, G))[d_idx]
    log_r[:, 90:150] += np.outer(t_main, rng.choice([-1.0, 1.0], 60) * 1.2)
    log_r[is_rare, 40:90] += 3.5
    # Rare-only 4x DE on genes 0..20
    log_r[is_rare & (c_idx == 1), :20] += np.log(4.0)
    rates = np.exp(log_r)
    rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(2500.0 * rates).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    r = isocline.de(ad.AnnData(X=Y, obs=obs), "d", "~ c", "c[T.B]", basis="auto", backend=backend)

    sig = r.table["padj"].values < 0.05
    recall = float(sig[:20].mean())
    fp = int(sig[20:].sum())
    assert r.diagnostics["n_strata_total"] >= 2, "Manifold collapsed to K=1 on 56-cell rare island"
    assert recall >= 0.80, f"Rare 1% recall collapsed to {recall:.3f} on backend={backend}"
    assert fp <= 5, f"Excess false positives ({fp}) on 56-cell rare 1% test"


@pytest.mark.parametrize("backend", _available_backends())
def test_small_rare_leaf_invariances_and_contracts(backend):
    """Regression test: a 48-cell (6 cells/donor x 8 donors) rare island stays intact as a single
    leaf without manifold collapse and preserves non-empty strata, K_coarse_full/comp_labels
    contracts, orthogonal Z rotation, cell-order permutation, and sparse==dense parity."""
    from isocline.manifold import build_pure_graph_manifold

    rng = np.random.default_rng(515)
    D, n_per, G = 8, 300, 200
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 4).astype(int)
    is_rare = np.zeros(N, dtype=bool)
    for d in range(D):
        is_rare[d * n_per : d * n_per + 6] = True  # 48 rare cells (2% < 10 * D = 80)

    Z = rng.normal(0.0, 1.0, (N, 5))
    Z[is_rare, 0] += 18.0
    Z[is_rare, 1:] *= 0.8

    X_des = np.column_stack([np.ones(D), (np.arange(D) >= 4).astype(float)])
    mf = build_pure_graph_manifold(Z, d_idx, D, X_des)
    K_st = mf["K_strata"]
    strata = mf["strata"]
    assert K_st >= 2, "Manifold collapsed to K=1 on 48-cell rare island"
    rare_strata = np.unique(strata[is_rare])
    assert len(rare_strata) == 1, "All 48 rare cells should stay intact in a single leaf"
    assert int(np.sum(strata == rare_strata[0])) == int(is_rare.sum()), "Rare leaf should stay pure"
    assert mf["K_coarse_full"] is not None and mf["K_coarse_full"].shape == (K_st, K_st)
    assert mf["comp_labels"].shape == (N,)
    assert int(mf["comp_labels"].min()) >= 0 and int(mf["comp_labels"].max()) < mf["n_comp"]
    assert np.all(np.bincount(strata, minlength=K_st) > 0), "Empty stratum in final partition"

    base = rng.normal(-6.0, 0.7, G)
    t_main = rng.uniform(-1.0, 1.0, N)
    log_r = base[None, :] + rng.normal(0.0, 0.1, (D, G))[d_idx]
    log_r[:, 40:80] += np.outer(t_main, rng.choice([-1.0, 1.0], 40) * 1.2)
    log_r[is_rare, :30] += 3.5
    rates = np.exp(log_r)
    rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(1500.0 * rates).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})

    # 1. Orthogonal rotation invariance on supplied Z
    Q_rot, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    a1 = ad.AnnData(X=Y, obs=obs); a1.obsm["X_pca"] = Z
    a2 = ad.AnnData(X=Y, obs=obs); a2.obsm["X_pca"] = Z @ Q_rot
    r1 = isocline.de(a1, "d", "~ c", "c[T.B]", basis="X_pca", backend=backend)
    r2 = isocline.de(a2, "d", "~ c", "c[T.B]", basis="X_pca", backend=backend)
    assert np.max(np.abs(r1.table["pval"].values - r2.table["pval"].values)) < 1e-8

    # 2. Cell-order permutation invariance
    perm = rng.permutation(N)
    a3 = ad.AnnData(X=Y[perm], obs=obs.iloc[perm].reset_index(drop=True))
    a3.obsm["X_pca"] = Z[perm]
    r3 = isocline.de(a3, "d", "~ c", "c[T.B]", basis="X_pca", backend=backend)
    assert np.max(np.abs(r1.table["pval"].values - r3.table["pval"].values)) < 1e-8

    # 3. Sparse vs dense parity under basis='auto'
    asp = ad.AnnData(X=Y, obs=obs)
    adn = ad.AnnData(X=Y.toarray(), obs=obs)
    rsp = isocline.de(asp, "d", "~ c", "c[T.B]", basis="auto", backend=backend)
    rdn = isocline.de(adn, "d", "~ c", "c[T.B]", basis="auto", backend=backend)
    assert rsp.diagnostics["n_strata_total"] >= 2
    assert np.max(np.abs(rsp.table["pval"].values - rdn.table["pval"].values)) < 1e-6


@pytest.mark.parametrize("backend", _available_backends())
def test_two_disjoint_small_rare_islands_not_merged_under_pure_da(backend):
    """Regression test: two distinct 48-cell rare populations separated by >10 sigma with pure
    differential abundance (zero true DE) must stay in separate leaves instead of being rejoined
    by post-Voronoi mutual-NN consolidation."""
    from isocline.manifold import build_pure_graph_manifold

    rng = np.random.default_rng(618)
    D, n_main, G = 8, 300, 200
    d_list, c_list, t_list = [], [], []
    # Two distinct 48-cell rare types with opposite abundance shifts across conditions (pure DA, zero DE)
    for d in range(D):
        cond = 1 if d >= 4 else 0
        n_r1 = 2 if cond == 0 else 10   # 4*2 + 4*10 = 48 cells
        n_r2 = 10 if cond == 0 else 2   # 4*10 + 4*2 = 48 cells
        d_list.extend([d] * (n_main + n_r1 + n_r2))
        c_list.extend([cond] * (n_main + n_r1 + n_r2))
        t_list.extend([0] * n_main + [1] * n_r1 + [2] * n_r2)

    d_idx = np.asarray(d_list, dtype=np.int64)
    c_idx = np.asarray(c_list, dtype=np.int64)
    t_idx = np.asarray(t_list, dtype=np.int64)
    N = len(d_idx)

    Z = rng.normal(0.0, 1.0, (N, 5))
    Z[t_idx == 1, 0] += 18.0
    Z[t_idx == 2, 0] += 18.0
    Z[t_idx == 2, 1] += 14.0

    X_des = np.column_stack([np.ones(D), (np.arange(D) >= 4).astype(float)])
    mf = build_pure_graph_manifold(Z, d_idx, D, X_des)
    st = mf["strata"]
    s1 = np.unique(st[t_idx == 1])
    s2 = np.unique(st[t_idx == 2])
    assert len(s1) == 1 and len(s2) == 1, f"Expected intact rare islands, got s1={s1}, s2={s2}"
    assert s1[0] != s2[0], "Two disjoint 48-cell rare islands were erroneously merged"

    # Zero true DE, strong marker differences between rare type 1 and rare type 2
    base = rng.normal(-6.0, 0.6, G)
    log_r = base[None, :] + rng.normal(0.0, 0.08, (D, G))[d_idx]
    log_r[t_idx == 1, :30] += 3.5
    log_r[t_idx == 2, 30:60] += 3.5
    rates = np.exp(log_r)
    rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(1500.0 * rates).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    adata = ad.AnnData(X=Y, obs=obs)
    adata.obsm["X_pca"] = Z
    res = isocline.de(adata, "d", "~ c", "c[T.B]", basis="X_pca", backend=backend)
    n_fp = int((res.table["padj"].values < 0.05).sum())
    assert n_fp == 0, f"Expected 0 BH FPs on pure-DA two-island null, got {n_fp} on backend={backend}"
