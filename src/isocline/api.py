"""Public user API for Isocline v0.2.0: unified Bulk, Discrete, Mixed/Blocked & Continuous Single-Cell DE."""
from __future__ import annotations
from dataclasses import dataclass, field
import time
import re
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from statsmodels.stats.multitest import multipletests

from ._backends import resolve_backend
from .math_core import (
    iter_row_chunks,
    build_design_and_contrast,
    compute_strata_sufficient_stats,
    fit_isocline_atom,
    fit_paired_isocline_atom,
    asymmetric_ash_shrink,
)
from .manifold import (
    build_pure_graph_manifold,
    classify_identifiable_strata,
    compute_overlap_reference_measure,
    build_standardized_atom,
    combine_weighted_simes,
    interpolate_cell_isoclines,
)


@dataclass
class IsoclineResult:
    """Result container returned by `isocline.bulk()` and `isocline.de()`."""
    table: pd.DataFrame
    diagnostics: dict = field(default_factory=dict)
    stratum_log2fc: pd.DataFrame | None = None
    stratum_log2fc_shrunk: pd.DataFrame | None = None
    stratum_pval: pd.DataFrame | None = None
    stratum_lfsr: pd.DataFrame | None = None
    _stratum_se: pd.DataFrame | None = field(default=None, repr=False)
    _stratum_df: pd.DataFrame | None = field(default=None, repr=False)
    _obs_names: object | None = field(default=None, repr=False)
    _strata: np.ndarray | None = field(default=None, repr=False)
    _K_coarse: np.ndarray | None = field(default=None, repr=False)
    _valid_strata: np.ndarray | None = field(default=None, repr=False)

    def cell_isoclines(
        self, genes=None, shrunk: bool = True, smooth_steps: int = 2, compact: bool = False,
    ):
        """Return stratum-diffused cell-level log2FC fields (N cells x len(genes)).

        When `compact=True`, returns `(stratum_fields_df, strata_codes)` (shape `(K, len(genes))` and `(N,)`),
        which carries the exact same information in O(K * G + N) RAM instead of materializing dense N x G.
        """
        if self._strata is None or self.stratum_log2fc is None:
            raise ValueError("Cell-level isoclines are only available for single-cell results from `isocline.de()`.")
        if shrunk and self.stratum_log2fc_shrunk is None:
            if self._stratum_se is not None and self._stratum_df is not None:
                K, G = self.stratum_log2fc.shape
                sh_mat = np.zeros((K, G), dtype=np.float64)
                lfsr_mat = np.ones((K, G), dtype=np.float64)
                lfc_arr = self.stratum_log2fc.values
                se_arr = self._stratum_se.values
                df_arr = self._stratum_df.values
                for k in range(K):
                    if self._valid_strata is not None and not self._valid_strata[k]:
                        continue
                    sh_k, _, lf_k = asymmetric_ash_shrink(lfc_arr[k], se_arr[k], df_arr[k])
                    sh_mat[k] = sh_k
                    lfsr_mat[k] = lf_k
                self.stratum_log2fc_shrunk = pd.DataFrame(sh_mat, index=self.stratum_log2fc.index, columns=self.stratum_log2fc.columns)
                self.stratum_lfsr = pd.DataFrame(lfsr_mat, index=self.stratum_log2fc.index, columns=self.stratum_log2fc.columns)
        src = self.stratum_log2fc_shrunk if (shrunk and self.stratum_log2fc_shrunk is not None) else self.stratum_log2fc
        if genes is None:
            sig_mask = self.table["padj"].notna() & (self.table["padj"] < 0.05)
            sig = self.table.loc[sig_mask, "gene"].tolist()
            genes = sig[:50] if sig else self.table.nsmallest(min(20, len(self.table)), "pval")["gene"].tolist()
        genes = [str(g) for g in genes]
        sub = src.loc[:, genes].values

        if compact:
            K = sub.shape[0]
            val_mask_k = np.ones(K, dtype=np.float64) if self._valid_strata is None else self._valid_strata.astype(np.float64)
            v = sub * val_mask_k[:, None]
            if self._K_coarse is not None:
                Kc_v = self._K_coarse * val_mask_k[None, :]
                dc = Kc_v.sum(axis=1)
                Pc = np.where(dc > 1e-12, 1.0 / np.maximum(dc, 1e-12), 0.0)[:, None] * Kc_v
                for _ in range(smooth_steps):
                    v = Pc @ v
            return pd.DataFrame(v, index=src.index, columns=genes), self._strata.copy()

        N_c = len(self._strata)
        if N_c * len(genes) > 250_000_000:
            warnings.warn(
                f"Materializing dense ({N_c:,} x {len(genes)}) cell_isoclines DataFrame (~{N_c * len(genes) * 8 / 1e9:.1f} GB). "
                "Pass compact=True to return exact (K x genes, strata) representation in O(K*G + N) memory.",
                ResourceWarning,
                stacklevel=2,
            )
        cell_mat = interpolate_cell_isoclines(sub, self._strata, self._valid_strata, self._K_coarse, n_smooth=smooth_steps)
        idx_out = [str(x) for x in self._obs_names] if self._obs_names is not None else None
        return pd.DataFrame(cell_mat, index=idx_out, columns=genes)


def _bh_tested_only(pvals: np.ndarray, tested: np.ndarray) -> np.ndarray:
    """Apply Benjamini-Hochberg strictly over tested/expressed genes (NaN for never-expressed genes)."""
    padj = np.full(len(pvals), np.nan, dtype=np.float64)
    if np.any(tested):
        _, q_t, _, _ = multipletests(pvals[tested], method="fdr_bh")
        padj[tested] = q_t
    return padj


def _auto_pca_embedding(Y, donor_idx: np.ndarray, D: int, max_comps: int = 50, chunk_size: int = 25_000) -> np.ndarray:
    """3-pass streaming exact within-donor-eigenvector state PCA (O(G_sub^2) = 32 MB RAM even at 50M cells!).

    Pass 1: Streams chunks of Y (in-memory CSR/CSC/dense, backed h5py/AnnData, Zarr, or Dask) to compute exact
            per-gene mean & variance of log1p(1e4 * Y / lib) without copying the full matrix.
    Pass 2: Streams chunks over top-2,000 variable genes to accumulate the 2000 x 2000 total Gram matrix
            G_tot = Y^T Y (32 MB) and (D, 2000) donor sums S_don (8 MB), forming the exact within-donor
            covariance S_within = G_tot - sum_d (1/n_d) S_don[d] S_don[d]^T. Selects signal rank via the
            Gavish-Donoho (2014) unknown-noise median singular-value threshold (up to max_comps).
    Pass 3: Streams chunks to project globally centered cells Y_gc @ V into Z (N x n_keep).
    """
    N, G = Y.shape
    n_c = min(max_comps, max(1, N - 1), max(1, G - 1))

    # Pass 1: Exact per-gene mean & variance of log1p(1e4 * Y / lib) in O(G) RAM!
    sum_g = np.zeros(G, dtype=np.float64)
    sum2_g = np.zeros(G, dtype=np.float64)
    for s, e, blk in iter_row_chunks(Y, chunk_size=chunk_size):
        if sp.issparse(blk):
            lib = np.maximum(np.asarray(blk.sum(axis=1)).ravel().astype(np.float64), 1.0)
            bn = sp.diags(1e4 / lib) @ blk.astype(np.float64)
            bn.data = np.log1p(np.maximum(bn.data, 0.0))
            sum_g += np.asarray(bn.sum(axis=0)).ravel()
            bn.data = bn.data ** 2
            sum2_g += np.asarray(bn.sum(axis=0)).ravel()
        else:
            arr = np.maximum(np.asarray(blk, dtype=np.float64), 0.0)
            lib = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
            bn = np.log1p(arr * (1e4 / lib))
            sum_g += bn.sum(axis=0)
            sum2_g += np.sum(bn * bn, axis=0)

    mean_g = sum_g / float(N)
    var_g = np.maximum(sum2_g / float(N) - mean_g ** 2, 0.0)

    if G > 2000:
        top_g = np.sort(np.argsort(var_g)[-2000:])
    else:
        top_g = np.arange(G, dtype=np.int64)
    G_sub = len(top_g)
    mean_sub = mean_g[top_g]

    # Pass 2: Accumulate exact 2000 x 2000 total Gram + (D, 2000) donor sums -> exact S_within = Y_dc^T Y_dc!
    gram_tot = np.zeros((G_sub, G_sub), dtype=np.float64)
    donor_sums = np.zeros((D, G_sub), dtype=np.float64)
    donor_counts = np.bincount(donor_idx, minlength=D).astype(np.float64)

    for s, e, blk in iter_row_chunks(Y, chunk_size=chunk_size):
        d_c = donor_idx[s:e]
        if sp.issparse(blk):
            lib = np.maximum(np.asarray(blk.sum(axis=1)).ravel().astype(np.float64), 1.0)
            sub_blk = blk[:, top_g].tocsr().astype(np.float64)
            sub_blk = sp.diags(1e4 / lib) @ sub_blk
            sub_blk.data = np.log1p(np.maximum(sub_blk.data, 0.0))
            Yc = sub_blk.toarray()
        else:
            arr = np.maximum(np.asarray(blk, dtype=np.float64), 0.0)
            lib = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
            Yc = np.log1p(arr[:, top_g] * (1e4 / lib))

        gram_tot += Yc.T @ Yc
        # Fast O(n_c * G_sub) donor-sum accumulation using sparse indicator matmul (zero O(D*N) loop!)
        M_d = sp.csr_matrix(
            (np.ones(e - s, dtype=np.float64), (d_c, np.arange(e - s))),
            shape=(D, e - s),
        )
        donor_sums += M_d @ Yc

    # Exact identity: Y_dc^T Y_dc = Y^T Y - sum_{d: n_d > 0} (1/n_d) S_d S_d^T
    pres_d = donor_counts > 0
    if np.any(pres_d):
        S_scaled = donor_sums[pres_d] / np.sqrt(donor_counts[pres_d])[:, None]
        gram_within = gram_tot - S_scaled.T @ S_scaled
    else:
        gram_within = gram_tot
    gram_within = 0.5 * (gram_within + gram_within.T)

    evals_all, evecs_all = np.linalg.eigh(gram_within)
    ord_all = np.argsort(evals_all)[::-1]
    evals = np.maximum(evals_all[ord_all], 0.0)
    V_all = evecs_all[:, ord_all]

    # Gavish-Donoho (2014) unknown-noise median rule omega(beta) * median(singular values)
    m_dim, n_dim = float(min(N, G_sub)), float(max(N, G_sub))
    beta = m_dim / max(n_dim, 1.0)
    omega_sv = 0.56 * (beta ** 3) - 0.95 * (beta ** 2) + 1.82 * beta + 1.43
    nz = evals[evals > 1e-12 * max(float(evals[0]), 1e-12)]
    s_med = float(np.median(np.sqrt(nz))) if len(nz) > 0 else 0.0
    ev_thresh = (omega_sv * s_med) ** 2
    n_keep = max(1, min(n_c, int(np.sum(evals[:n_c] > ev_thresh))))

    V = V_all[:, :n_keep].copy()
    max_abs_idx = np.argmax(np.abs(V), axis=0)
    signs = np.sign(V[max_abs_idx, np.arange(n_keep)])
    signs = np.where(signs == 0, 1.0, signs)
    V = V * signs[None, :]

    # Pass 3: Stream-project globally centered cells (Yc - mean_sub) @ V directly into Z (N x n_keep)
    Z = np.empty((N, n_keep), dtype=np.float64)
    shift_v = mean_sub @ V  # (n_keep,)
    for s, e, blk in iter_row_chunks(Y, chunk_size=chunk_size):
        if sp.issparse(blk):
            lib = np.maximum(np.asarray(blk.sum(axis=1)).ravel().astype(np.float64), 1.0)
            sub_blk = blk[:, top_g].tocsr().astype(np.float64)
            sub_blk = sp.diags(1e4 / lib) @ sub_blk
            sub_blk.data = np.log1p(np.maximum(sub_blk.data, 0.0))
            Z[s:e] = sub_blk.dot(V) - shift_v[None, :]
        else:
            arr = np.maximum(np.asarray(blk, dtype=np.float64), 0.0)
            lib = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
            Yc = np.log1p(arr[:, top_g] * (1e4 / lib))
            Z[s:e] = Yc @ V - shift_v[None, :]
    return Z


def _deduplicate_names(names: list[str]) -> list[str]:
    if len(names) == len(set(names)):
        return names
    warnings.warn("Duplicate gene names detected in var_names; disambiguating with suffixes for internal tables.", UserWarning, stacklevel=3)
    seen: dict[str, int] = {}
    out = []
    for g in names:
        c = seen.get(g, 0)
        out.append(g if c == 0 else f"{g}_{c}")
        seen[g] = c + 1
    return out


def _first_occurrence_positions(codes: np.ndarray, n_unique: int) -> np.ndarray:
    """Exact O(N) first-occurrence positions for integer codes in [0..n_unique-1] (replaces O(N*D) argmax loop!)."""
    # Reversing and writing indices overwrites with earliest index in a single vectorized O(N) pass!
    first = np.full(n_unique, -1, dtype=np.int64)
    first[codes[::-1]] = np.arange(len(codes) - 1, -1, -1, dtype=np.int64)
    return first


def _validate_optional_dg_matrix(mat, D: int, G: int, name: str, nonneg: bool = False) -> np.ndarray | None:
    if mat is None:
        return None
    arr = np.asarray(mat.values if isinstance(mat, pd.DataFrame) else mat, dtype=np.float64)
    if arr.shape != (D, G):
        raise ValueError(f"{name} must have shape ({D}, {G}), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values.")
    if nonneg and float(np.min(arr)) < 0.0:
        raise ValueError(f"{name} must be nonnegative.")
    return arr


def bulk(
    counts,
    metadata: pd.DataFrame,
    formula: str,
    contrast,
    gene_names=None,
    block: str | None = None,
    offset=None,
    weights=None,
    lfc_threshold: float = 0.0,
    backend: str = "auto",
) -> IsoclineResult:
    """Zero-tuning bulk RNA-seq differential expression (exact N=D limit of Isocline).

    Supports fixed-effect block-Schur paired/multi-timepoint designs (`block=`), exchangeable random-intercept
    repeated-measures designs (`block=` with between-block contrast), per-gene `offset` (e.g. tximport log-lengths),
    observation `weights` (e.g. quality weights), general linear contrasts `L @ beta = 0` or `("factor","B","C")`,
    and fold-change threshold testing (`lfc_threshold > 0`, TREAT).
    """
    t0 = time.perf_counter()
    b = resolve_backend(backend)
    if isinstance(counts, pd.DataFrame):
        if gene_names is None:
            gene_names = [str(g) for g in counts.columns]
        sample_ids = list(counts.index)
        if not set(sample_ids).issubset(set(metadata.index)):
            missing = sorted(set(sample_ids) - set(metadata.index))[:5]
            raise ValueError(f"counts sample index does not match metadata.index (e.g. missing {missing}).")
        meta_aligned = metadata.loc[sample_ids]
        Y = np.asarray(counts.values, dtype=np.float64)
    else:
        Y = counts
        meta_aligned = metadata
        if gene_names is None:
            gene_names = [f"G{g}" for g in range(Y.shape[1])]
        else:
            gene_names = [str(g) for g in gene_names]

    if Y.shape[0] != len(meta_aligned):
        raise ValueError(f"counts has {Y.shape[0]} samples but metadata has {len(meta_aligned)} rows.")

    gene_names = _deduplicate_names(gene_names)
    D, G = Y.shape
    off_dg = _validate_optional_dg_matrix(offset, D, G, "offset", nonneg=False)
    wt_dg = _validate_optional_dg_matrix(weights, D, G, "weights", nonneg=True)

    block_id = None
    if block is not None:
        if block not in meta_aligned.columns:
            raise ValueError(f"block column {block!r} not found in metadata.")
        if meta_aligned[block].isna().any():
            raise ValueError(f"block column {block!r} contains missing (NaN) values.")
        block_id, _ = pd.factorize(meta_aligned[block], sort=True)
        block_id = block_id.astype(np.int32)

    donor_idx = np.arange(D, dtype=np.int64)
    stratum_idx = np.zeros(D, dtype=np.int64)
    X, X0, X1, coef_cols, _ = build_design_and_contrast(meta_aligned, formula, contrast)

    st = compute_strata_sufficient_stats(Y, donor_idx, stratum_idx, K=1, D=D, backend=b)
    res = fit_isocline_atom(
        st["C"][0], st["L"][0], st["kappa"][0], st["rho"][0], st["psi_cell"][0],
        X, X0, X1, block_id=block_id, offset_dg=off_dg, weights_dg=wt_dg,
        lfc_threshold=float(lfc_threshold), run_shrink=True, warn_low_df=True, backend=b,
    )
    padj = _bh_tested_only(res["pval"], res["tested"])
    table = pd.DataFrame({
        "gene": gene_names,
        "log2fc": res["log2fc"],
        "log2fc_shrunk": res["log2fc_shrunk"],
        "se": res["se"],
        "stat": res["stat"],
        "pval": res["pval"],
        "padj": padj,
        "lfsr": res["lfsr"],
        "pval_global": res["pval"],
        "pval_smooth": np.ones(G, dtype=np.float64),
        "pval_rare": np.ones(G, dtype=np.float64),
        "converged": res["converged"],
    })
    return IsoclineResult(
        table=table,
        diagnostics={
            "mode": "bulk",
            "block_mode": res["block_mode"],
            "block_icc": float(res["block_icc"]),
            "backend": b,
            "n_samples": D,
            "n_genes": G,
            "n_genes_tested": int(np.sum(res["tested"])),
            "n_nonconverged": int(np.sum(res["tested"] & ~res["converged"])),
            "contrast_cols": coef_cols,
            "d0_global": float(res["d0_global"]),
            "kappa4_donor": float(res["kappa4_donor"]),
            "geff_ratio": float(res["geff_ratio"]),
            "gamma": res["gamma"],
            "frac_non_int": float(st["frac_non_int"]),
            "runtime_s": time.perf_counter() - t0,
        },
    )


def de(
    adata,
    donor_key: str,
    formula: str,
    contrast,
    basis: str | None = "auto",
    strata_key: str | None = None,
    layer: str | None = None,
    donor_metadata: pd.DataFrame | None = None,
    block: str | None = None,
    offset=None,
    weights=None,
    lfc_threshold: float = 0.0,
    compute_stratum_shrink: bool = False,
    chunk_size: int = 100_000,
    backend: str = "auto",
) -> IsoclineResult:
    """Unified streaming donor-aware continuous manifold, discrete cell-type, blocked/mixed, and bulk DE.

    Supports in-memory CSR/CSC/dense matrices as well as backed `.h5ad` (`backed="r"`), Zarr, and Dask arrays
    in constant streaming memory.
    """
    t0 = time.perf_counter()
    b = resolve_backend(backend)
    Y = adata.layers[layer] if layer is not None else adata.X
    N, G = Y.shape
    gene_names = _deduplicate_names([str(g) for g in adata.var_names])
    obs_names = adata.obs_names

    if donor_key not in adata.obs.columns:
        raise ValueError(f"donor_key {donor_key!r} not found in adata.obs.")
    if adata.obs[donor_key].isna().any():
        raise ValueError(f"donor_key {donor_key!r} contains missing (NaN) values.")
    donor_col = adata.obs[donor_key]

    if donor_metadata is None:
        codes_raw, uniques_raw = pd.factorize(donor_col, sort=False)
        uniq_strs = [str(u) for u in uniques_raw]
        sort_ord = np.argsort(uniq_strs)
        uniq_donors = [uniq_strs[i] for i in sort_ord]
        inv_ord = np.empty(len(sort_ord), dtype=np.int64)
        inv_ord[sort_ord] = np.arange(len(sort_ord), dtype=np.int64)
        donor_idx = inv_ord[codes_raw].astype(np.int64)
        D = len(uniq_donors)
        # True O(N) first-row extraction (zero O(N*D) loop!)
        first_pos = _first_occurrence_positions(donor_idx, D)
        meta_donor = adata.obs.iloc[first_pos].copy()
        meta_donor.index = uniq_donors
        X, X0, X1, coef_cols, factor_keys = build_design_and_contrast(meta_donor, formula, contrast)
        formula_tokens = set()
        for fk in factor_keys:
            formula_tokens.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(fk.name())))
        if block is not None:
            formula_tokens.add(block)
        for col_c in adata.obs.columns:
            if col_c == donor_key or col_c not in formula_tokens:
                continue
            vals_c = adata.obs[col_c]
            c_codes, _ = pd.factorize(vals_c, use_na_sentinel=True)
            first_c = c_codes[first_pos]
            if np.any(c_codes != first_c[donor_idx]):
                bad_mask = c_codes != first_c[donor_idx]
                bad_d = [uniq_donors[i] for i in np.unique(donor_idx[bad_mask])[:3]]
                raise ValueError(
                    f"Design covariate {col_c!r} varies within donor_key={donor_key!r} (e.g. donors {bad_d}). "
                    "For paired/repeated-measures within-donor designs, pass a sample-level donor_key (e.g. "
                    "`sample_id`) and pass `block='patient'` for O(G*D*p^2) block-Schur or random-intercept modeling."
                )
    else:
        uniq_donors = list(donor_metadata.index.astype(str))
        codes_raw, uniques_raw = pd.factorize(donor_col, sort=False)
        uniq_strs = [str(u) for u in uniques_raw]
        d_map = {d: i for i, d in enumerate(uniq_donors)}
        missing = sorted(set(uniq_strs) - set(uniq_donors))[:5]
        if missing:
            raise ValueError(f"Donors in adata.obs[{donor_key!r}] missing from donor_metadata.index: {missing}.")
        remap = np.array([d_map[u] for u in uniq_strs], dtype=np.int64)
        donor_idx = remap[codes_raw]
        D = len(uniq_donors)
        meta_donor = donor_metadata.copy()
        meta_donor.index = uniq_donors
        X, X0, X1, coef_cols, _ = build_design_and_contrast(meta_donor, formula, contrast)
    p, p0, q = X.shape[1], X0.shape[1], X1.shape[1]

    off_dg = _validate_optional_dg_matrix(offset, D, G, "offset", nonneg=False)
    wt_dg = _validate_optional_dg_matrix(weights, D, G, "weights", nonneg=True)
    block_id = None
    if block is not None:
        if block not in meta_donor.columns:
            raise ValueError(f"block column {block!r} not found in donor metadata.")
        if meta_donor[block].isna().any():
            raise ValueError(f"block column {block!r} contains missing (NaN) values.")
        block_id, _ = pd.factorize(meta_donor[block], sort=True)
        block_id = block_id.astype(np.int32)

    # Exact Bulk / Global Pseudobulk limit when N == D or both basis and strata_key are None!
    if N == D or (basis is None and strata_key is None):
        st = compute_strata_sufficient_stats(
            Y, donor_idx, np.zeros(N, dtype=np.int64), K=1, D=D, backend=b, chunk_size=chunk_size,
        )
        res = fit_isocline_atom(
            st["C"][0], st["L"][0], st["kappa"][0], st["rho"][0], st["psi_cell"][0],
            X, X0, X1, block_id=block_id, offset_dg=off_dg, weights_dg=wt_dg,
            lfc_threshold=float(lfc_threshold), run_shrink=True, warn_low_df=True, backend=b,
        )
        padj = _bh_tested_only(res["pval"], res["tested"])
        table = pd.DataFrame({
            "gene": gene_names,
            "log2fc": res["log2fc"], "log2fc_shrunk": res["log2fc_shrunk"],
            "se": res["se"], "stat": res["stat"], "pval": res["pval"], "padj": padj, "lfsr": res["lfsr"],
            "pval_global": res["pval"], "pval_smooth": np.ones(G), "pval_rare": np.ones(G),
            "converged": res["converged"],
        })
        return IsoclineResult(
            table=table,
            diagnostics={
                "mode": "bulk_unified" if N == D else "global_pseudobulk",
                "block_mode": res["block_mode"],
                "block_icc": float(res["block_icc"]),
                "backend": b, "n_cells": N, "n_donors": D, "n_genes": G,
                "n_genes_tested": int(np.sum(res["tested"])),
                "n_nonconverged": int(np.sum(res["tested"] & ~res["converged"])),
                "contrast_cols": coef_cols, "d0_global": float(res["d0_global"]),
                "kappa4_donor": float(res["kappa4_donor"]), "geff_ratio": float(res["geff_ratio"]),
                "frac_non_int": float(st["frac_non_int"]), "runtime_s": time.perf_counter() - t0,
            },
        )

    # Build continuous manifold OR discrete cell-type strata
    if strata_key is not None:
        if strata_key not in adata.obs.columns:
            raise ValueError(f"strata_key {strata_key!r} not found in adata.obs.")
        # Fast O(N) vectorized factorization (zero string sort on 50M cells!)
        codes_s, uniques_s = pd.factorize(adata.obs[strata_key], sort=False)
        if np.any(codes_s < 0):
            raise ValueError(f"strata_key {strata_key!r} contains missing (NaN) values.")
        s_strs = [str(u) for u in uniques_s]
        s_ord = np.argsort(s_strs)
        stratum_names = [s_strs[i] for i in s_ord]
        inv_s = np.empty(len(s_ord), dtype=np.int64)
        inv_s[s_ord] = np.arange(len(s_ord), dtype=np.int64)
        strata = inv_s[codes_s].astype(np.int64)
        K = len(stratum_names)
        mf = {"strata": strata, "K_strata": K, "K_coarse_full": None, "n_comp": K, "k_eff": 0}
        mode_name = "discrete_strata"
        basis_used = f"strata:{strata_key}"
    else:
        if basis in ("auto", "within_donor_pca"):
            Z = _auto_pca_embedding(Y, donor_idx, D, max_comps=50, chunk_size=min(chunk_size, 25_000))
            basis_used = "within_donor_pca"
        elif basis in adata.obsm:
            Z = np.asarray(adata.obsm[basis], dtype=np.float64)
            if not np.all(np.isfinite(Z)):
                raise ValueError(f"Embedding adata.obsm[{basis!r}] contains NaN or Inf values.")
            basis_used = f"obsm:{basis}"
        else:
            raise KeyError(
                f"Requested basis {basis!r} not found in adata.obsm (available: {list(adata.obsm.keys())}). "
                "Pass basis='within_donor_pca', basis='auto', or basis=None for global mode."
            )
        mf = build_pure_graph_manifold(Z, donor_idx, D, X)
        strata = mf["strata"]
        K = mf["K_strata"]
        stratum_names = [f"stratum_{k}" for k in range(K)]
        mode_name = "continuous_manifold"

    # Step 1: Streaming 2-pass zero-copy sufficient statistics (never allocates (K,D,G) Q or CYe!)
    st_all = compute_strata_sufficient_stats(
        Y, donor_idx, strata, K=K, D=D, backend=b, chunk_size=chunk_size,
    )
    C_kdg = st_all["C"]
    valid_strata, da_only_strata = classify_identifiable_strata(st_all["L"], X)
    L_kd, kappa_kd, rho_kd, psi_kg = st_all["L"], st_all["kappa"], st_all["rho"], st_all["psi_cell"]

    # Single continuous harmonic-mean donor-overlap reference measure pi_k (zero 75%/50% cliff!)
    pi_k = compute_overlap_reference_measure(L_kd, valid_strata)
    reference_measure_mode = "continuous_overlap"
    atom_glob = (
        build_standardized_atom(pi_k, C_kdg, L_kd, kappa_kd, rho_kd, psi_kg, X, return_phi_cell=True)
        if pi_k.sum() > 1e-12
        else None
    )

    if atom_glob is not None:
        C_g, L_g, k_g, r_g, psi_g, phi_cell_g = atom_glob
    else:
        warnings.warn(
            "No identifiable micro-stratum spans full donor design rank; "
            "falling back to unstandardized global donor counts for the global test.",
            UserWarning,
            stacklevel=2,
        )
        mode_name = f"{mode_name}_global_fallback"
        reference_measure_mode = "global_unstandardized_fallback"
        C_g = C_kdg.sum(axis=0)
        L_g = L_kd.sum(axis=0)
        k_g = np.ones(D, dtype=np.float64)
        r_g = np.where(L_g > 0, np.sum(rho_kd * (L_kd ** 2), axis=0) / np.maximum(L_g ** 2, 1e-30), 1.0)
        psi_g = np.mean(psi_kg, axis=0)
        phi_cell_g = None

    n_donors_used_global = int(np.sum(L_g > 0))
    res_glob = fit_isocline_atom(
        C_g, L_g, k_g, r_g, psi_g, X, X0, X1,
        phi_cell_override=phi_cell_g,
        block_id=block_id, offset_dg=off_dg, weights_dg=wt_dg,
        lfc_threshold=float(lfc_threshold), run_shrink=True, warn_low_df=True, backend=b,
    )
    p_global = res_glob["pval"]
    tested_any = res_glob["tested"].copy()

    # Component 2: Exact Block-Schur Paired 2-Pole Firth-QLF Smooth Spectral Modes (O(G*D*p^2))
    p_smooth = np.ones(G, dtype=np.float64)
    has_smooth = False
    std_strata = np.where(pi_k > 1e-12)[0]
    Ks = len(std_strata)
    if mf["K_coarse_full"] is not None and Ks >= 3 and block_id is None:
        Kc = mf["K_coarse_full"][np.ix_(std_strata, std_strata)]
        dc = np.maximum(Kc.sum(axis=1), 1e-12)
        Sc = Kc / np.sqrt(np.outer(dc, dc))
        evals_c, evecs_c = np.linalg.eigh(Sc)
        order = np.argsort(evals_c)[::-1]
        evals_c, evecs_c = evals_c[order], evecs_c[:, order]
        lam_c = np.maximum(0.0, 1.0 - evals_c[1:])
        R_s = min(int(np.sum(lam_c < 0.95)), 6)

        if R_s > 0:
            pi_s = pi_k[std_strata]
            pi_s = pi_s / pi_s.sum()
            Phi_raw = evecs_c[:, 1:1 + R_s] / np.sqrt(np.maximum(dc, 1e-12))[:, None]
            # Canonicalize eigenvector signs for exact permutation invariance
            m_idx = np.argmax(np.abs(Phi_raw), axis=0)
            s_phi = np.sign(Phi_raw[m_idx, np.arange(Phi_raw.shape[1])])
            Phi_raw = Phi_raw * np.where(s_phi == 0, 1.0, s_phi)[None, :]
            p_modes, w_modes = [], []
            for r_i in range(R_s):
                v = Phi_raw[:, r_i].copy()
                v -= np.sum(pi_s * v)
                v_pos = np.maximum(v, 0.0) * pi_s
                v_neg = np.maximum(-v, 0.0) * pi_s
                if v_pos.sum() <= 1e-10 or v_neg.sum() <= 1e-10:
                    continue
                w_pos = np.zeros(K, dtype=np.float64); w_pos[std_strata] = v_pos / v_pos.sum()
                w_neg = np.zeros(K, dtype=np.float64); w_neg[std_strata] = v_neg / v_neg.sum()
                ap = build_standardized_atom(w_pos, C_kdg, L_kd, kappa_kd, rho_kd, psi_kg, X, return_phi_cell=True)
                an = build_standardized_atom(w_neg, C_kdg, L_kd, kappa_kd, rho_kd, psi_kg, X, return_phi_cell=True)
                if ap is None or an is None:
                    continue
                Cp, Lp, kp, rp, psip, phi_cell_p = ap
                Cn, Ln, kn, rn, psin, phi_cell_n = an
                res_m = fit_paired_isocline_atom(
                    Cn, Cp, Ln, Lp, kn, kp, rn, rp, psin, psip, X, X0, X1,
                    phi_cell_n_override=phi_cell_n, phi_cell_p_override=phi_cell_p,
                    lfc_threshold=float(lfc_threshold), backend=b,
                )
                p_modes.append(res_m["pval"])
                w_modes.append(1.0 / (1.0 + lam_c[r_i]))

            if p_modes:
                has_smooth = True
                p_smooth = combine_weighted_simes(np.vstack(p_modes), np.array(w_modes, dtype=np.float64))

    # Component 3: Fine Micro-Strata / Rare Niche DE (Weighted Simes)
    val_k = np.where(valid_strata)[0]
    p_rare = np.ones(G, dtype=np.float64)
    has_rare = False
    peak_lfc = res_glob["log2fc"].copy()

    stratum_lfc = np.full((K, G), np.nan, dtype=np.float64)
    stratum_se = np.full((K, G), np.nan, dtype=np.float64)
    stratum_df = np.ones((K, G), dtype=np.float64)
    stratum_p = np.ones((K, G), dtype=np.float64)
    stratum_lfc_s = np.full((K, G), np.nan, dtype=np.float64) if compute_stratum_shrink else None
    stratum_lfsr = np.full((K, G), np.nan, dtype=np.float64) if compute_stratum_shrink else None

    if len(val_k) >= 1:
        p_rmg = np.ones((len(val_k), G), dtype=np.float64)
        lfc_rmg = np.zeros((len(val_k), G), dtype=np.float64)
        for i_m, k in enumerate(val_k):
            am = fit_isocline_atom(
                C_kdg[k], L_kd[k], kappa_kd[k], rho_kd[k], psi_kg[k],
                X, X0, X1, block_id=block_id, offset_dg=off_dg, weights_dg=wt_dg,
                lfc_threshold=float(lfc_threshold), run_shrink=compute_stratum_shrink, backend=b,
            )
            tested_any |= am["tested"]
            p_rmg[i_m] = am["pval"]
            lfc_rmg[i_m] = np.nan_to_num(am["log2fc"], nan=0.0)
            stratum_lfc[k] = am["log2fc"]
            stratum_se[k] = am["se"]
            stratum_df[k] = am["df_total"]
            stratum_p[k] = am["pval"]
            if compute_stratum_shrink:
                stratum_lfc_s[k] = am["log2fc_shrunk"]
                stratum_lfsr[k] = am["lfsr"]
        if len(val_k) > 1:
            has_rare = True
            p_rare = combine_weighted_simes(p_rmg, weights=None)
            best_r = np.argmin(p_rmg, axis=0)
            best_r_p = p_rmg[best_r, np.arange(G)]
            if q == 1:
                peak_lfc = np.where(best_r_p < p_global, lfc_rmg[best_r, np.arange(G)], res_glob["log2fc"])

    active_p = [p_global]
    if has_smooth:
        active_p.append(p_smooth)
    if has_rare:
        active_p.append(p_rare)
    p_omni = combine_weighted_simes(np.vstack(active_p), weights=None)
    padj = _bh_tested_only(p_omni, tested_any)

    table = pd.DataFrame({
        "gene": gene_names,
        "log2fc": res_glob["log2fc"],
        "log2fc_shrunk": res_glob["log2fc_shrunk"],
        "peak_log2fc": peak_lfc,
        "se": res_glob["se"],
        "stat": res_glob["stat"],
        "pval": p_omni,
        "padj": padj,
        "lfsr": res_glob["lfsr"],
        "pval_global": p_global,
        "pval_smooth": p_smooth,
        "pval_rare": p_rare,
        "converged": res_glob["converged"],
    })

    return IsoclineResult(
        table=table,
        diagnostics={
            "mode": mode_name,
            "block_mode": res_glob["block_mode"],
            "block_icc": float(res_glob["block_icc"]),
            "basis_used": basis_used,
            "reference_measure_mode": reference_measure_mode,
            "backend": b,
            "n_cells": N,
            "n_donors": D,
            "n_donors_used_global": n_donors_used_global,
            "n_genes": G,
            "n_genes_tested": int(np.sum(tested_any)),
            "n_nonconverged": int(np.sum(res_glob["tested"] & ~res_glob["converged"])),
            "contrast_cols": coef_cols,
            "d0_global": float(res_glob["d0_global"]),
            "kappa4_donor": float(res_glob["kappa4_donor"]),
            "geff_ratio": float(res_glob["geff_ratio"]),
            "n_strata_total": int(K),
            "n_strata_identifiable": int(len(val_k)),
            "n_strata_da_only": int(np.sum(da_only_strata)),
            "n_components": int(mf["n_comp"]),
            "has_smooth": has_smooth,
            "has_rare": has_rare,
            "k_eff": int(mf["k_eff"]),
            "frac_non_int": float(st_all["frac_non_int"]),
            "runtime_s": time.perf_counter() - t0,
        },
        stratum_log2fc=pd.DataFrame(stratum_lfc, index=stratum_names, columns=gene_names),
        stratum_log2fc_shrunk=(
            pd.DataFrame(stratum_lfc_s, index=stratum_names, columns=gene_names) if compute_stratum_shrink else None
        ),
        stratum_pval=pd.DataFrame(stratum_p, index=stratum_names, columns=gene_names),
        stratum_lfsr=(
            pd.DataFrame(stratum_lfsr, index=stratum_names, columns=gene_names) if compute_stratum_shrink else None
        ),
        _stratum_se=pd.DataFrame(stratum_se, index=stratum_names, columns=gene_names),
        _stratum_df=pd.DataFrame(stratum_df, index=stratum_names, columns=gene_names),
        _obs_names=obs_names,
        _strata=strata,
        _K_coarse=mf["K_coarse_full"],
        _valid_strata=valid_strata,
    )
