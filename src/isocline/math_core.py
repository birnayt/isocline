"""Core count-physics statistical engine for Isocline v0.2.0."""
from __future__ import annotations
import warnings
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.special as special
import scipy.stats as stats
import patsy

from ._backends import (
    solve_firth_qlf,
    solve_block_firth_qlf,
    solve_paired_firth_qlf,
    expected_deviance_moments,
    pairwise_shifts,
    accumulate_csr_chunk,
    accumulate_psi_chunk,
)


def iter_row_chunks(Y, chunk_size: int = 100_000):
    """Unified out-of-core row-chunk iterator for SciPy CSR/CSC, NumPy, backed h5py/AnnData, Zarr, and Dask."""
    N = Y.shape[0]
    is_inmem_csr = sp.isspmatrix_csr(Y) or isinstance(Y, sp.csr_array)
    is_inmem_sp = sp.issparse(Y)
    is_inmem_dense = isinstance(Y, np.ndarray)
    is_dask = hasattr(Y, "chunks") and hasattr(Y, "compute") and not is_inmem_dense

    for start in range(0, N, chunk_size):
        end = min(N, start + chunk_size)
        if is_inmem_csr:
            yield start, end, Y[start:end]
        elif is_inmem_sp:
            yield start, end, Y[start:end].tocsr()
        elif is_inmem_dense:
            yield start, end, Y[start:end]
        elif is_dask:
            blk = Y[start:end].compute()
            yield start, end, (blk.tocsr() if sp.issparse(blk) else np.asarray(blk))
        else:
            # Backed AnnData CSRDataset / CSCDataset / h5py.Dataset / Zarr array
            blk = Y[start:end]
            if sp.issparse(blk):
                yield start, end, blk.tocsr()
            else:
                yield start, end, np.asarray(blk)


def _match_contrast_token(cols: list[str], token: str) -> list[int]:
    """Match a contrast column name strictly (exact match or factor-level prefix — never substring)."""
    exact = [i for i, c in enumerate(cols) if c == token]
    if exact:
        return exact
    pref = [i for i, c in enumerate(cols) if c.startswith(f"{token}[") or c.startswith(f"C({token})[")]
    return pref


def _reparameterize_linear_contrast(X_raw: np.ndarray, L_mat: np.ndarray, cols: list[str]):
    """Exact QR reparameterization X_rot = [X0_rot, X1_rot] so L_mat @ beta == last q coordinates!
    Enables arbitrary general linear contrasts L @ beta = 0 (including B vs C & combinations) with zero IRLS changes!
    """
    L = np.atleast_2d(np.asarray(L_mat, dtype=np.float64))
    q, p = L.shape
    if p != X_raw.shape[1]:
        raise ValueError(f"Contrast matrix has {p} columns but design matrix has {X_raw.shape[1]} ({cols}).")
    if np.linalg.matrix_rank(L) < q:
        raise ValueError("Contrast matrix L is rank-deficient.")
    if q >= p:
        raise ValueError("Contrast rank q must be strictly smaller than design rank p.")

    # Complete L^T (p x q) to an invertible p x p transform T = [N_null, L^+] so L @ T = [0, I_q]
    # Then X @ beta = (X @ T) @ (T^{-1} @ beta) where the last q entries of gamma = T^{-1} @ beta are EXACTLY L @ beta!
    u, s, vt = np.linalg.svd(L, full_matrices=True)
    N_null = vt[q:].T  # (p, p - q), L @ N_null == 0
    L_pinv = vt[:q].T @ (np.diag(1.0 / s) @ u.T)  # (p, q), L @ L_pinv == I_q
    T = np.hstack([N_null, L_pinv])  # (p, p), invertible!
    X_rot = X_raw @ T
    p0 = p - q
    X0 = X_rot[:, :p0]
    X1 = X_rot[:, p0:]
    return X_rot, X0, X1


def build_design_and_contrast(meta_donor, formula: str, contrast):
    """Build full-rank donor design X = [X0, X1] supporting column names, factor names,
    DESeq2-style ('factor', 'num_level', 'den_level') tuples, and arbitrary linear contrast vectors/matrices L.
    """
    try:
        dmat = patsy.dmatrix(formula, data=meta_donor, return_type="dataframe", NA_action=patsy.NAAction(on_NA="raise"))
    except patsy.PatsyError as exc:
        raise ValueError(f"Invalid design formula or missing (NaN) values in metadata for {formula!r}: {exc}") from exc

    if len(dmat) != len(meta_donor):
        raise ValueError(
            f"Design matrix has {len(dmat)} rows but metadata has {len(meta_donor)} rows (missing values detected)."
        )
    cols = list(dmat.columns)
    X_raw = np.asarray(dmat.values, dtype=np.float64)
    if not np.all(np.isfinite(X_raw)):
        raise ValueError("Design matrix contains NaN or Inf values.")
    if np.linalg.matrix_rank(X_raw) < X_raw.shape[1]:
        raise ValueError(
            f"Design matrix for formula {formula!r} is rank-deficient "
            f"(rank {np.linalg.matrix_rank(X_raw)} < {X_raw.shape[1]} columns: {cols})."
        )

    factor_keys = list(dmat.design_info.factor_infos.keys())

    # 1. Numeric contrast vector or matrix L (shape (p,) or (q, p))
    if isinstance(contrast, np.ndarray) or (
        isinstance(contrast, (list, tuple)) and len(contrast) > 0 and isinstance(contrast[0], (int, float, np.number, list, tuple, np.ndarray))
    ):
        L_arr = np.atleast_2d(np.asarray(contrast, dtype=np.float64))
        X, X0, X1 = _reparameterize_linear_contrast(X_raw, L_arr, cols)
        coef_names = [f"contrast_{i}" for i in range(L_arr.shape[0])]
        return X, X0, X1, coef_names, factor_keys

    # 2. DESeq2-style pairwise level tuple: ("factor", "level_num", "level_den") -> beta[num] - beta[den]
    if isinstance(contrast, tuple) and len(contrast) == 3 and all(isinstance(x, str) for x in contrast):
        fac, lev_num, lev_den = contrast
        if fac in meta_donor.columns:
            p = len(cols)
            L_vec = np.zeros((1, p), dtype=np.float64)
            col_num = [i for i, c in enumerate(cols) if c in (f"{fac}[T.{lev_num}]", f"C({fac})[T.{lev_num}]")]
            col_den = [i for i, c in enumerate(cols) if c in (f"{fac}[T.{lev_den}]", f"C({fac})[T.{lev_den}]")]
            present_levels = set(meta_donor[fac].astype(str).unique())
            if lev_num not in present_levels:
                raise ValueError(f"Contrast level {lev_num!r} not found in metadata column {fac!r} ({sorted(present_levels)}).")
            if lev_den not in present_levels:
                raise ValueError(f"Contrast level {lev_den!r} not found in metadata column {fac!r} ({sorted(present_levels)}).")
            if col_num:
                L_vec[0, col_num[0]] += 1.0
            if col_den:
                L_vec[0, col_den[0]] -= 1.0
            if np.all(L_vec == 0.0):
                raise ValueError(f"Contrast tuple {contrast!r} produced a zero contrast vector.")
            X, X0, X1 = _reparameterize_linear_contrast(X_raw, L_vec, cols)
            return X, X0, X1, [f"{fac}:{lev_num}_vs_{lev_den}"], factor_keys

    # 3. String column/factor name or list of column/factor names
    if isinstance(contrast, str):
        idx = _match_contrast_token(cols, contrast)
        if not idx:
            raise ValueError(f"Contrast {contrast!r} not found in design columns {cols}.")
    else:
        contrast_list = list(contrast)
        if not contrast_list:
            raise ValueError("Contrast list cannot be empty.")
        idx_seen = []
        for tok in contrast_list:
            m = _match_contrast_token(cols, str(tok))
            if not m:
                raise ValueError(f"Contrast term {tok!r} not found in design columns {cols}.")
            for ii in m:
                if ii not in idx_seen:
                    idx_seen.append(ii)
        idx = idx_seen

    idx0 = [i for i in range(len(cols)) if i not in idx]
    if not idx0:
        raise ValueError("Design matrix must include an intercept or baseline term besides the contrast.")
    X0 = X_raw[:, idx0]
    X1 = X_raw[:, idx]
    X = np.hstack([X0, X1])
    return X, X0, X1, [cols[i] for i in idx], factor_keys


def _warn_if_non_integer(frac_ni: float, looks_log: bool = False):
    if frac_ni > 0.05:
        if looks_log:
            warnings.warn(
                f"Input matrix has {frac_ni * 100:.1f}% non-integer entries and low max value (appears log-normalized); "
                "Isocline count-physics inference requires raw unnormalized counts (or nonnegative expected counts).",
                UserWarning,
                stacklevel=4,
            )
        else:
            warnings.warn(
                f"Input matrix has {frac_ni * 100:.1f}% non-integer entries (e.g. ambient-denoised or length-scaled expected counts); "
                "proceeding with continuous count-physics quasi-likelihood.",
                UserWarning,
                stacklevel=4,
            )


def compute_strata_sufficient_stats(
    Y,
    donor_idx: np.ndarray,
    stratum_idx: np.ndarray,
    K: int,
    D: int,
    backend: str = "auto",
    chunk_size: int = 100_000,
    validate_counts: bool = True,
):
    """Streaming 2-pass zero-copy sufficient statistics (C, L, kappa, rho, psi_cell) — NEVER allocates (K,D,G) Q or CYe!"""
    N, G = Y.shape
    counts_per_d = np.bincount(donor_idx, minlength=D)

    # Exact Bulk limit (N == D, 1 sample per donor, K == 1)
    if N == D and K == 1 and np.all(counts_per_d == 1):
        arr = Y.toarray() if sp.issparse(Y) else np.asarray(Y)
        arr = np.asarray(arr, dtype=np.float64)
        frac_ni = 0.0
        if validate_counts and arr.size > 0:
            if not np.all(np.isfinite(arr)):
                raise ValueError("Input count matrix contains NaN or Inf values.")
            if float(np.min(arr)) < -1e-9:
                raise ValueError("Isocline requires nonnegative raw counts (found negative values).")
            step = max(1, arr.size // 200_000)
            sub = arr.ravel()[::step]
            frac_ni = float(np.mean(np.abs(sub - np.round(sub)) > 1e-5 * np.maximum(1.0, np.abs(sub))))
            _warn_if_non_integer(frac_ni, looks_log=(float(np.max(sub)) < 25.0))
        order = np.argsort(donor_idx)
        C = arr[order][None, :, :]
        ell = arr.sum(axis=1)
        L = ell[order][None, :]
        return {
            "C": C, "L": L,
            "kappa": np.ones((1, D), dtype=np.float64),
            "rho": np.ones((1, D), dtype=np.float64),
            "psi_cell": np.zeros((1, G), dtype=np.float64),
            "count": np.ones((1, D), dtype=np.int64),
            "ell": ell,
            "frac_non_int": frac_ni,
        }

    C = np.zeros((K, D, G), dtype=np.float64)
    L = np.zeros((K, D), dtype=np.float64)
    S2 = np.zeros((K, D), dtype=np.float64)
    T3 = np.zeros((K, D), dtype=np.float64)
    cnt = np.zeros((K, D), dtype=np.int64)
    ell = np.empty(N, dtype=np.float64)

    bad_nf_tot, bad_neg_tot, nonint_tot, chk_tot = 0, 0, 0, 0
    max_val_seen = 0.0

    # Pass 1: Zero-copy chunked accumulation of C, L, S2, T3, cnt + forensic check!
    for s, e, blk in iter_row_chunks(Y, chunk_size=chunk_size):
        d_c = donor_idx[s:e]
        s_c = stratum_idx[s:e]
        if sp.issparse(blk):
            if blk.nnz > 0:
                mv = float(np.max(blk.data[:min(len(blk.data), 10000)]))
                if np.isfinite(mv) and mv > max_val_seen:
                    max_val_seen = mv
            ell_c, bnf, bneg, nni, nck = accumulate_csr_chunk(
                blk, d_c, s_c, K, D, G, C, L, S2, T3, cnt, backend=backend
            )
            ell[s:e] = ell_c
            bad_nf_tot += bnf; bad_neg_tot += bneg; nonint_tot += nni; chk_tot += nck
        else:
            arr_c = np.asarray(blk, dtype=np.float64)
            if validate_counts and arr_c.size > 0:
                if not np.all(np.isfinite(arr_c)):
                    bad_nf_tot += 1
                elif float(np.min(arr_c)) < -1e-9:
                    bad_neg_tot += 1
                else:
                    mv = float(np.max(arr_c))
                    if mv > max_val_seen:
                        max_val_seen = mv
                    sub = arr_c.ravel()[::max(1, arr_c.size // 50_000)]
                    tol = 1e-4 if getattr(blk, "dtype", np.float64).itemsize <= 4 else 1e-5
                    nonint_tot += int(np.sum(np.abs(sub - np.round(sub)) > tol * np.maximum(1.0, np.abs(sub))))
                    chk_tot += len(sub)
            if bad_nf_tot == 0 and bad_neg_tot == 0:
                ell_c = arr_c.sum(axis=1)
                ell[s:e] = ell_c
                bucket = s_c * D + d_c
                KD = K * D
                C_flat = C.reshape(KD, G)
                np.add.at(C_flat, bucket, arr_c)
                L += np.bincount(bucket, weights=ell_c, minlength=KD).reshape(K, D)
                S2 += np.bincount(bucket, weights=ell_c ** 2, minlength=KD).reshape(K, D)
                T3 += np.bincount(bucket, weights=ell_c ** 3, minlength=KD).reshape(K, D)
                cnt += np.bincount(bucket, minlength=KD).astype(np.int64).reshape(K, D)

        if validate_counts and bad_nf_tot > 0:
            raise ValueError("Input count matrix contains NaN or Inf values.")
        if validate_counts and bad_neg_tot > 0:
            raise ValueError("Isocline requires nonnegative raw counts (found negative values).")

    frac_ni = float(nonint_tot / max(chk_tot, 1))
    if validate_counts:
        _warn_if_non_integer(frac_ni, looks_log=(max_val_seen < 25.0 and max_val_seen > 0.0))

    kappa = np.ones((K, D), dtype=np.float64)
    rho = np.where(L > 0, S2 / np.maximum(L ** 2, 1e-30), 1.0)

    # Pass 2: Stream Q - 2*lam*CYe directly into (K, G) num_psi (ZERO (K,D,G) Q/CYe allocation!)
    num_psi = np.zeros((K, G), dtype=np.float64)
    den_psi = np.zeros((K, G), dtype=np.float64)
    has_multi_cell = bool(np.any((L > 0) & (rho < 0.999) & (cnt >= 2)))
    if has_multi_cell:
        for s, e, blk in iter_row_chunks(Y, chunk_size=chunk_size):
            d_c = donor_idx[s:e]
            s_c = stratum_idx[s:e]
            ell_c = ell[s:e]
            if sp.issparse(blk):
                accumulate_psi_chunk(blk, d_c, s_c, ell_c, K, D, G, C, L, S2, cnt, num_psi, backend=backend)
            else:
                arr_c = np.asarray(blk, dtype=np.float64)
                for k in range(K):
                    mk = (s_c == k)
                    if not np.any(mk):
                        continue
                    for d in range(D):
                        if L[k, d] <= 0 or rho[k, d] >= 0.999 or cnt[k, d] < 2:
                            continue
                        mkd = mk & (d_c == d)
                        if not np.any(mkd):
                            continue
                        lam = C[k, d] / L[k, d]
                        yc = arr_c[mkd]
                        ec = ell_c[mkd][:, None]
                        num_psi[k] += np.sum(yc * (yc - 2.0 * lam[None, :] * ec), axis=0)

        for k in range(K):
            for d in range(D):
                if L[k, d] <= 0 or rho[k, d] >= 0.999 or cnt[k, d] < 2:
                    continue
                Ld, S2d, T3d, rd = L[k, d], S2[k, d], T3[k, d], rho[k, d]
                lam = C[k, d] / Ld
                c_pois = max(Ld - S2d / Ld, 0.0)
                c_psi = max(S2d - 2.0 * T3d / Ld + rd * S2d, 0.0)
                num_psi[k] += (lam ** 2) * S2d - lam * c_pois
                den_psi[k] += (lam ** 2) * c_psi

    psi_raw = np.where(den_psi > 1e-24, np.maximum(0.0, num_psi / np.maximum(den_psi, 1e-24)), 0.0)
    psi_cell = np.zeros_like(psi_raw)
    for k in range(K):
        tot_g = C[k].sum(axis=0)
        expr = tot_g > 0
        if int(np.sum(expr)) > 20 and np.any(psi_raw[k, expr] > 0):
            lg = np.log1p(tot_g[expr])
            p_m = psi_raw[k, expr]
            n_bins = min(10, max(2, int(np.sqrt(np.sum(expr)) / 5)))
            qs = np.quantile(lg, np.linspace(0, 1, n_bins + 1))
            prior_m = np.full_like(p_m, float(np.median(p_m)))
            for b in range(n_bins):
                mb = (lg >= qs[b]) & (lg <= qs[b + 1] + 1e-12)
                if np.any(mb):
                    prior_m[mb] = np.median(p_m[mb])
            med_tot = max(float(np.median(tot_g[expr])), 10.0)
            w_g = tot_g[expr] / (tot_g[expr] + med_tot)
            psi_cell[k, expr] = np.clip(w_g * p_m + (1.0 - w_g) * prior_m, 0.0, 500.0)
        else:
            psi_cell[k] = np.clip(psi_raw[k], 0.0, 500.0)

    return {
        "C": C, "L": L, "kappa": kappa, "rho": rho, "psi_cell": psi_cell,
        "count": cnt, "ell": ell, "frac_non_int": frac_ni,
    }


def _binned_median_trend(x_vals: np.ndarray, y_vals: np.ndarray, max_bins: int = 10, min_per_bin: int = 8, trim: tuple[float, float] | None = None):
    """Unified smooth binned trend helper (replaces 4 copy-pasted trend loops cleanly)."""
    n = len(x_vals)
    if n < 20:
        return np.full(n, float(np.median(y_vals)), dtype=np.float64), False
    n_bins = min(max_bins, max(2, int(np.sqrt(n) / 6)))
    qs = np.unique(np.quantile(x_vals, np.linspace(0.02, 0.98, n_bins)))
    if len(qs) < 2:
        return np.full(n, float(np.median(y_vals)), dtype=np.float64), False
    edges = np.concatenate([[-np.inf], 0.5 * (qs[:-1] + qs[1:]), [np.inf]])
    bx, bv = [], []
    for b in range(len(qs)):
        mb = (x_vals >= edges[b]) & (x_vals < edges[b + 1])
        if int(np.sum(mb)) >= min_per_bin:
            bx.append(float(np.median(x_vals[mb])))
            yb = y_vals[mb]
            if trim is not None:
                lo, hi = np.quantile(yb, list(trim))
                bv.append(float(np.mean(np.clip(yb, lo, hi))))
            else:
                bv.append(float(np.median(yb)))
    if len(bx) >= 2:
        return np.interp(x_vals, bx, bv), True
    return np.full(n, float(np.median(y_vals)), dtype=np.float64), False


def fit_smooth_dispersion_trend(
    C_dg, L_d, kappa_d, rho_d, psi_g, gamma_d, X, offset_dg=None, block_id=None, phi_cell_override=None
):
    """Estimate smooth mean-dispersion trend tau2_trend(log_mean_g), projecting out block intercepts when given."""
    D, G = C_dg.shape
    p = X.shape[1]
    active = L_d > 0
    Da = int(np.sum(active))
    if Da <= p:
        return np.full(G, 0.05, dtype=np.float64)

    eff_L = np.maximum(L_d * np.exp(gamma_d), 1e-12)
    La = eff_L[active]
    ka = kappa_d[active]
    ra = rho_d[active]
    Ca = C_dg[active]
    off_a = 0.0 if offset_dg is None else offset_dg[active]
    phi_cell_a = (
        np.asarray(phi_cell_override, dtype=np.float64)[active]
        if phi_cell_override is not None
        else ra[:, None] * psi_g[None, :]
    )

    y_init = np.log((Ca + 0.5 * ka[:, None]) / La[:, None]) - off_a
    if block_id is not None:
        _, bid_a = np.unique(block_id[active], return_inverse=True)
        B_a = int(np.max(bid_a)) + 1
        m_b = np.maximum(np.bincount(bid_a, minlength=B_a).astype(np.float64), 1.0)
        y_bm = np.zeros((B_a, G), dtype=np.float64)
        np.add.at(y_bm, bid_a, y_init)
        y_bm /= m_b[:, None]
        y_bc = y_init - y_bm[bid_a]
        X_bc = X[active].copy()
        for bi in range(B_a):
            mb = (bid_a == bi)
            if np.any(mb):
                X_bc[mb] -= X_bc[mb].mean(axis=0, keepdims=True)
        u_x, s_x, _ = np.linalg.svd(X_bc, full_matrices=False)
        rk = int(np.sum(s_x > 1e-8 * max(float(s_x[0]) if len(s_x) else 0.0, 1e-12)))
        Q = u_x[:, :rk]
        eta_hat = y_bm[bid_a] + (Q @ (Q.T @ y_bc) if rk > 0 else 0.0)
        h_diag = (1.0 / m_b[bid_a]) + (np.sum(Q ** 2, axis=1) if rk > 0 else 0.0)
        nu = max(Da - B_a - rk, 1)
    else:
        Q, _ = np.linalg.qr(X[active], mode="reduced")
        eta_hat = Q @ (Q.T @ y_init)
        h_diag = np.sum(Q ** 2, axis=1)
        nu = max(Da - p, 1)

    mu0 = La[:, None] * np.exp(np.clip(eta_hat + off_a, -20.0, 20.0))
    one_m_h = np.maximum(1.0 - h_diag, 0.05)[:, None]
    ss_num = np.sum((Ca - mu0) ** 2 - one_m_h * (ka[:, None] * mu0 + phi_cell_a * (mu0 ** 2)), axis=0)
    ss_den = np.sum(one_m_h * (mu0 ** 2), axis=0)
    tau2_mom = np.where(ss_den > 1e-12, np.maximum(0.0, ss_num / np.maximum(ss_den, 1e-12)), 0.05)

    tot_g = Ca.sum(axis=0)
    expr = tot_g > 0
    tau2_trend = np.full(G, 0.05, dtype=np.float64)
    if int(np.sum(expr)) >= 20:
        lm = np.log1p(np.mean(Ca[:, expr] / La[:, None], axis=0) * np.median(La))
        t_raw = np.clip(tau2_mom[expr], 1e-4, 4.0)
        med_to_mean = 1.0 / max((1.0 - 2.0 / (9.0 * nu)) ** 3, 0.4)
        tr, ok = _binned_median_trend(lm, t_raw, max_bins=10, min_per_bin=8, trim=(0.10, 0.90))
        if ok:
            tau2_trend[expr] = np.clip(tr, 1e-3, 4.0)
        else:
            tau2_trend[expr] = float(np.clip(np.median(t_raw) * med_to_mean, 1e-3, 4.0))
    else:
        tau2_trend[:] = float(np.clip(np.median(tau2_mom), 1e-3, 4.0))
    return tau2_trend


def pairwise_hodge_gauge(
    C_dg, L_d, kappa_d, phi_dg, geff_ratio: float = 1.0,
    offset_dg: np.ndarray | None = None, block_id: np.ndarray | None = None, backend: str = "auto",
):
    """Overdispersed Pairwise-Hodge Scale-Model Gauge on a complete (Da <= 32) or doubling-stride expander graph.
    Solves L_sp @ gamma = rhs in O(D log D) via sparse linear algebra and returns compact 1D v_donor.
    """
    D, G = C_dg.shape
    active_d = np.where(L_d > 0)[0]
    Da = len(active_d)
    if Da <= 1:
        return np.zeros(D, dtype=np.float64), np.zeros(D, dtype=np.float64)

    # Canonical count-signature ordering -> sample-permutation invariant
    sig_l = L_d[active_d]
    sig_q = np.sum(C_dg[active_d] ** 2, axis=1)
    sig_m = np.max(C_dg[active_d], axis=1)
    active_ord = active_d[np.lexsort((sig_m, sig_q, sig_l))]

    # Complete graph for Da <= 32; logarithmic doubling-stride expander [1, 2, 4, ..., Da//2] above (spectral gap >= 4.0)
    if Da <= 32:
        strides = list(range(1, (Da // 2) + 1))
    else:
        strides = sorted(set([1 << k for k in range(int(np.floor(np.log2(Da - 1))) + 1) if (1 << k) < Da] + [Da // 2]))

    pairs_local = []
    seen = set()
    for i in range(Da):
        for s in strides:
            j = (i + s) % Da
            if i != j:
                a, b = (i, j) if i < j else (j, i)
                if (a, b) not in seen:
                    seen.add((a, b))
                    pairs_local.append((a, b))

    # For blocked designs above Da=32, ensure every pair of same-block samples is directly linked
    if block_id is not None and Da > 32:
        b_ord = block_id[active_ord]
        by_b: dict[int, list[int]] = {}
        for i_loc, bv in enumerate(b_ord):
            by_b.setdefault(int(bv), []).append(i_loc)
        for members in by_b.values():
            m_len = len(members)
            if 2 <= m_len <= 16:
                for ii in range(m_len):
                    for jj in range(ii + 1, m_len):
                        a, b = (members[ii], members[jj]) if members[ii] < members[jj] else (members[jj], members[ii])
                        if (a, b) not in seen:
                            seen.add((a, b))
                            pairs_local.append((a, b))

    pairs_global = np.array([[active_ord[i], active_ord[j]] for i, j in pairs_local], dtype=np.int32)
    deltas, curvs = pairwise_shifts(C_dg, L_d, kappa_d, phi_dg, pairs_global, offset_dg=offset_dg, backend=backend)

    # Build sparse weighted graph Laplacian L_sp in O(P) = O(D log D)
    P_cnt = len(pairs_local)
    rows = np.empty(2 * P_cnt + Da, dtype=np.int32)
    cols = np.empty(2 * P_cnt + Da, dtype=np.int32)
    vals = np.empty(2 * P_cnt + Da, dtype=np.float64)
    diag_L = np.zeros(Da, dtype=np.float64)
    rhs = np.zeros(Da, dtype=np.float64)
    inv_I_sum = np.zeros(Da, dtype=np.float64)
    deg_d = np.zeros(Da, dtype=np.float64)

    for idx, (i, j) in enumerate(pairs_local):
        I_eff = max(float(curvs[idx]) * geff_ratio, 1e-8)
        d_ij = float(deltas[idx])
        diag_L[i] += I_eff
        diag_L[j] += I_eff
        rows[2 * idx] = i; cols[2 * idx] = j; vals[2 * idx] = -I_eff
        rows[2 * idx + 1] = j; cols[2 * idx + 1] = i; vals[2 * idx + 1] = -I_eff
        rhs[i] += I_eff * d_ij
        rhs[j] -= I_eff * d_ij
        v_half = 0.5 / I_eff
        inv_I_sum[i] += v_half
        inv_I_sum[j] += v_half
        deg_d[i] += 1.0
        deg_d[j] += 1.0

    rows[2 * P_cnt:] = np.arange(Da, dtype=np.int32)
    cols[2 * P_cnt:] = np.arange(Da, dtype=np.int32)
    vals[2 * P_cnt:] = diag_L
    L_sp = sp.csr_matrix((vals, (rows, cols)), shape=(Da, Da))

    # Sparse O(D) Laplacian solve (ground node 0, then zero-mean project -> exact minimum-norm pseudoinverse solution!)
    if Da <= 64:
        L_dense = L_sp.toarray()
        # Ground node 0 via (Da-1)x(Da-1) SPD solve (exact & fast for small D)
        eps_r = max(1e-12 * float(np.mean(diag_L)), 1e-15)
        gamma_a = np.zeros(Da, dtype=np.float64)
        gamma_a[1:] = np.linalg.solve(L_dense[1:, 1:] + eps_r * np.eye(Da - 1), rhs[1:])
        gamma_a -= gamma_a.mean()
    else:
        # Sparse CG with Jacobi preconditioner on grounded (Da-1)x(Da-1) SPD Laplacian (O(D log D)!)
        L_sub = L_sp[1:, 1:].tocsr()
        rhs_sub = rhs[1:]
        M_inv = 1.0 / np.maximum(diag_L[1:], 1e-12)
        M_op = spla.LinearOperator((Da - 1, Da - 1), matvec=lambda v: M_inv * v, dtype=np.float64)
        sol, info = spla.cg(L_sub, rhs_sub, M=M_op, rtol=1e-11, maxiter=500)
        if info != 0 or not np.all(np.isfinite(sol)):
            sol = spla.spsolve(L_sub + sp.diags(np.full(Da - 1, 1e-10 * float(np.mean(diag_L)))), rhs_sub)
        gamma_a = np.zeros(Da, dtype=np.float64)
        gamma_a[1:] = sol
        gamma_a -= gamma_a.mean()

    v_donor_a = inv_I_sum / np.maximum(deg_d, 1.0)
    gamma = np.zeros(D, dtype=np.float64)
    v_donor = np.zeros(D, dtype=np.float64)
    gamma[active_ord] = gamma_a
    v_donor[active_ord] = v_donor_a
    return gamma, v_donor


def _contract_gauge_variance_od(
    Finv_c: np.ndarray, Xa: np.ndarray, w_full: np.ndarray, v_active: np.ndarray, block_id: np.ndarray | None = None,
) -> np.ndarray:
    """Exact O(G * D * q^2) gauge variance contraction for Sigma = P_orth diag(v) P_orth (zero D x D matrix)."""
    Ge, q, p = Finv_c.shape
    Da = Xa.shape[0]
    if not np.any(v_active > 0):
        return np.zeros((Ge, q, q), dtype=np.float64)
    if block_id is not None:
        # Exact Schur-complement score influence: A[g, i, d] = sum_j Sinv_c[g, i, j] * w[d,g] * (X[d,j] - xbar_b[b,g,j])
        B_a = int(np.max(block_id)) + 1
        B_ind = sp.csr_matrix((np.ones(Da, dtype=np.float64), (block_id, np.arange(Da))), shape=(B_a, Da))
        A_b = np.maximum(B_ind @ w_full, 1e-15)  # (B_a, Ge)
        # Compute M_raw[g, i, d] = (Finv_c @ Xa.T)[g, i, d], then subtract block w-weighted mean along d!
        FX = Finv_c @ Xa.T  # (Ge, q, Da)
        A = FX * w_full.T[:, None, :]
        # For each contrast row i, block sum of A[g, i, d] is (A[:, i, :] @ B_ind.T), subtract w_full * block_sum / A_b!
        B_T = B_ind.T
        for i in range(q):
            bsum = A[:, i, :] @ B_T  # (Ge, B_a)
            bmean = (bsum / A_b.T)[:, block_id]  # (Ge, Da)
            A[:, i, :] -= bmean * w_full.T
    else:
        A = (Finv_c @ Xa.T) * w_full.T[:, None, :]
    A_c = A - np.mean(A, axis=2, keepdims=True)
    if q == 1:
        v_out = np.sum((A_c[:, 0, :] ** 2) * v_active[None, :], axis=1)
        return v_out[:, None, None]
    Aw = A_c * v_active[None, None, :]
    return np.einsum("gid,gjd->gij", Aw, A_c, optimize=True)


def signal_free_kurtosis_and_geff(res_dg: np.ndarray, W_dg: np.ndarray, X: np.ndarray, block_id: np.ndarray | None = None):
    """Implicit-P_perp O(D * G * p) signal-free residual kurtosis and permutation-invariant G_eff / G."""
    D, G = res_dg.shape
    p = X.shape[1]
    w_bar = np.maximum(np.median(W_dg, axis=1), 1e-12)
    sw = np.sqrt(w_bar)
    Yw = res_dg * np.sqrt(np.maximum(W_dg, 0.0))

    if block_id is not None:
        _, bid = np.unique(block_id, return_inverse=True)
        B = int(np.max(bid)) + 1
        nu = D - B - p
        if nu < 2 or G < 10:
            return 0.0, 1.0
        # Exact O(D * G * p) projection onto complement of span([diag(sw)*I_block, diag(sw)*X])!
        wb_sum = np.maximum(np.bincount(bid, weights=w_bar, minlength=B), 1e-15)
        # First project out weighted block indicators from Xw and Yw
        Xw = X * sw[:, None]
        xb_w = np.zeros((B, p), dtype=np.float64)
        np.add.at(xb_w, bid, Xw * sw[:, None])
        Xw_bc = Xw - sw[:, None] * (xb_w / wb_sum[:, None])[bid]
        Q_w, _ = np.linalg.qr(Xw_bc, mode="reduced")
        # h_w = h_block + h_X_orth (exact diagonal of full projection matrix H!)
        h_blk = w_bar / wb_sum[bid]
        h_w = h_blk + np.sum(Q_w ** 2, axis=1)
        diag_p = np.maximum(1.0 - h_w, 1e-6)
        yb_w = np.zeros((B, G), dtype=np.float64)
        np.add.at(yb_w, bid, Yw * sw[:, None])
        Yw_bc = Yw - sw[:, None] * (yb_w / wb_sum[:, None])[bid]
        R = Yw_bc - Q_w @ (Q_w.T @ Yw_bc)
    else:
        nu = D - p
        if nu < 2 or G < 10:
            return 0.0, 1.0
        Q_w, _ = np.linalg.qr(X * sw[:, None], mode="reduced")
        h_blk = None
        h_w = np.sum(Q_w ** 2, axis=1)
        diag_p = np.maximum(1.0 - h_w, 1e-6)
        R = Yw - Q_w @ (Q_w.T @ Yw)
    col_norms = np.linalg.norm(R, axis=0)
    valid = col_norms > 1e-10
    Gv = int(np.sum(valid))
    if Gv < 20:
        return 0.0, 1.0
    Rv = R[:, valid]
    E_unit = Rv / col_norms[valid][None, :]

    # 1. Exact permutation-invariant finite-rank-debiased G_eff / G
    # Exact Frobenius norm squared ||E_unit E_unit^T||_F^2 = ||E_unit^T E_unit||_F^2:
    # For D <= 1024 compute D x D gram directly (~15 ms); for huge D > 1024 use chunked exact row-blocks!
    if D <= 1024:
        gram = E_unit @ E_unit.T
        frob2 = float(np.sum(gram * gram))
    else:
        frob2 = 0.0
        blk = 256
        for s in range(0, D, blk):
            G_blk = E_unit[s:s + blk] @ E_unit.T
            frob2 += float(np.sum(G_blk * G_blk))
    if nu > 1 and Gv > 1:
        num = frob2 - Gv - Gv * (Gv - 1.0) / nu
        den = Gv * (Gv - 1.0) * (1.0 - 1.0 / nu)
        rho2_bar = max(0.0, num / max(den, 1e-12))
        geff_ratio = float(1.0 / (1.0 + (Gv - 1.0) * rho2_bar))
    else:
        geff_ratio = 1.0

    # 2. Exact closed-form implicit-P_perp leverage-standardized kurtosis (ZERO D x D matrix!)
    U = Rv / np.sqrt(diag_p)[:, None]
    u2_mean = np.mean(U ** 2, axis=0)
    u4_mean = np.mean(U ** 4, axis=0)
    gene_m4 = u4_mean / np.maximum(u2_mean ** 2, 1e-24)

    # Exact identity: c_frob2 = sum_{i,j} P_perp[i,j]^2 / (diag_p[i] * diag_p[j])
    # Since P_perp = I - H:
    #   diag terms (i==j): sum_i (1 - h_i)^2 / diag_p_i^2 = D
    #   off-diag terms: sum_{i!=j} H_ij^2 / (diag_p_i * diag_p_j) = ||M M^T||_F^2 - sum_i h_i^2 / diag_p_i^2
    #   where M = Q_w / sqrt(diag_p)[:, None] -> ||M M^T||_F^2 = ||M^T M||_F^2 in O(D * p^2)!!
    if block_id is not None and D <= 512:
        # Exact H = H_blk + Q_w Q_w^T in O(D^2) for small/moderate D
        P_p = np.eye(D) - Q_w @ Q_w.T
        for bi in range(B):
            idx_b = np.where(bid == bi)[0]
            sv_b = sw[idx_b] / np.sqrt(wb_sum[bi])
            P_p[np.ix_(idx_b, idx_b)] -= np.outer(sv_b, sv_b)
        c_frob2 = float(np.sum((P_p ** 2) / np.outer(diag_p, diag_p)))
        c4_bar = max(float(np.mean(np.sum(P_p ** 4, axis=1) / (diag_p ** 2))), 1e-6)
    elif block_id is not None:
        # Exact O(D) block + O(D*p^2) orthogonal projection Frobenius norm (zero D x D matrix!)
        M = Q_w / np.sqrt(diag_p)[:, None]
        MtM = M.T @ M
        # Sum of H_blk[i,j]^2 / (diag_p_i * diag_p_j) within blocks = sum_b (sum_{i in b} h_blk_i / diag_p_i)^2
        b_tr = np.bincount(bid, weights=h_blk / diag_p, minlength=B)
        c_frob2 = float(D - np.sum((h_w ** 2) / (diag_p ** 2)) + np.sum(MtM * MtM) + np.sum(b_tr ** 2))
        c4_bar = max(float(np.mean(diag_p ** 2)), 1e-6)
    else:
        M = Q_w / np.sqrt(diag_p)[:, None]
        MtM = M.T @ M
        c_frob2 = float(D - np.sum((h_w ** 2) / (diag_p ** 2)) + np.sum(MtM * MtM))
        if D <= 512:
            P_p = np.eye(D) - Q_w @ Q_w.T
            c4_bar = max(float(np.mean(np.sum(P_p ** 4, axis=1) / (diag_p ** 2))), 1e-6)
        else:
            c4_bar = max(float(np.mean(diag_p ** 2)), 1e-6)
    m4_gauss = 3.0 * (D * D) / (D * D + 2.0 * c_frob2)

    cap_hi = np.quantile(gene_m4, 0.98)
    m4_obs = float(np.mean(np.minimum(gene_m4, cap_hi)))
    excess = max(0.0, m4_obs - m4_gauss)
    sens = max(c4_bar * ((D * D) / (D * D + 2.0 * c_frob2)), 0.05)
    kappa4_donor = float(np.clip(excess / sens, 0.0, 20.0))
    return kappa4_donor, float(np.clip(geff_ratio, 1e-4, 1.0))


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, qs: list[float]) -> list[float]:
    """Exact permutation-invariant weighted quantile."""
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    tot = float(cw[-1])
    if tot <= 0.0:
        return [float(np.quantile(v, q)) for q in qs]
    cdf = (cw - 0.5 * w) / tot
    return [float(np.interp(q, cdf, v)) for q in qs]


def smyth_phipson_eb(
    s2: np.ndarray,
    df_vec: np.ndarray,
    log_mean: np.ndarray | None = None,
    mean_mu_eff: np.ndarray | None = None,
    df_info_frac: np.ndarray | None = None,
    robust: bool = True,
):
    """Robust Empirical Bayes variance moderation with continuous chi-square information weighting
    (zero <30-gene discontinuity!) and monotone log-survival upper-tail outlier protection.
    """
    s2 = np.asarray(s2, dtype=np.float64)
    df_vec = np.asarray(df_vec, dtype=np.float64)
    G = len(s2)
    valid = np.isfinite(s2) & (s2 > 1e-12) & np.isfinite(df_vec) & (df_vec >= 0.5)
    n_val = int(np.sum(valid))
    if n_val < 10:
        s0 = float(np.nanmedian(s2[valid])) if n_val > 0 else 1.0
        return {
            "s2_post": np.where(valid, s2, s0),
            "s2_prior": np.full(G, s0),
            "d0_vec": np.zeros(G),
            "df_total": np.maximum(df_vec, 0.5),
            "d0_global": 0.0,
        }

    # Smooth continuous chi-square reliability weight (ZERO hard >=5 / <30 regime switch!)
    # Combines Satterthwaite chi-square df fraction (df_count / (Da - p)) and continuous-count saturation mu/(mu+5)
    w_inf = np.ones(n_val, dtype=np.float64)
    if df_info_frac is not None:
        w_inf *= np.clip(np.asarray(df_info_frac, dtype=np.float64)[valid], 0.01, 1.0)
    if mean_mu_eff is not None:
        mu_v = np.maximum(np.asarray(mean_mu_eff, dtype=np.float64)[valid], 0.0)
        # Smooth Hill weight: -> 0 for 0.1-read discrete zeros, -> 1 for continuous counts (no discontinuity at 29 vs 30 genes!)
        w_inf *= (mu_v ** 2) / (mu_v ** 2 + 25.0)
    if float(np.sum(w_inf)) <= 1e-6:
        w_inf = np.ones(n_val, dtype=np.float64)

    z = np.log(np.maximum(s2, 1e-12))
    med_chi2_shift = np.zeros(G, dtype=np.float64)
    med_chi2_shift[valid] = np.log(np.maximum(stats.chi2.ppf(0.5, df_vec[valid]) / df_vec[valid], 1e-12))
    z_adj = z - med_chi2_shift

    if log_mean is not None and n_val >= 40:
        lm = np.asarray(log_mean, dtype=np.float64)
        tr_v, ok = _binned_median_trend(lm[valid], z_adj[valid], max_bins=12, min_per_bin=8)
        if ok:
            # Interpolate smoothly to all G genes via sorted valid lm
            ord_lm = np.argsort(lm[valid])
            trend_z = np.interp(lm, lm[valid][ord_lm], tr_v[ord_lm])
        else:
            trend_z = np.full(G, float(np.median(z_adj[valid])))
    else:
        trend_z = np.full(G, float(np.median(z_adj[valid])))

    r_val = z_adj[valid] - trend_z[valid]
    df_med = _weighted_quantile(df_vec[valid], w_inf, [0.50])[0]
    q50, q90 = _weighted_quantile(r_val, w_inf, [0.50, 0.90])
    obs_hi = q90 - q50

    def _th_hi(d0_val: float) -> float:
        return float(
            np.log(max(stats.f.ppf(0.90, df_med, d0_val), 1e-15) / max(stats.f.ppf(0.50, df_med, d0_val), 1e-15))
        )

    d0_max = 100.0
    if obs_hi <= _th_hi(d0_max):
        d0_global = d0_max
    elif obs_hi >= _th_hi(0.5):
        d0_global = 0.5
    else:
        lo_l, hi_l = np.log(0.5), np.log(d0_max)
        for _ in range(40):
            mid = 0.5 * (lo_l + hi_l)
            if _th_hi(np.exp(mid)) > obs_hi:
                lo_l = mid
            else:
                hi_l = mid
        d0_global = float(np.exp(0.5 * (lo_l + hi_l)))

    f_med_shift = np.zeros(G, dtype=np.float64)
    f_med_shift[valid] = np.log(np.maximum(stats.f.ppf(0.5, df_vec[valid], d0_global), 1e-12)) - med_chi2_shift[valid]
    s2_prior = np.exp(trend_z - f_med_shift)

    # Order-statistic upper-tail prior-df adjustment in log-survival space + running-minimum monotone envelope
    d0_vec = np.full(G, d0_global, dtype=np.float64)
    if robust:
        val_idx = np.where(valid)[0]
        fr_v = s2[val_idx] / np.maximum(s2_prior[val_idx], 1e-12)
        df_v = np.maximum(df_vec[val_idx], 0.5)
        log_p_out_v = stats.f.logsf(fr_v, df_v, d0_global)
        ranks = stats.rankdata(log_p_out_v, method="average")
        p_exp_v = (ranks - 0.5) / float(n_val)
        log_p_exp_v = np.log(p_exp_v)
        d0_val = np.full(n_val, d0_global, dtype=np.float64)
        out_m = (fr_v > 1.0) & (log_p_out_v < log_p_exp_v) & (p_exp_v < 0.5)
        if np.any(out_m):
            fr_o = fr_v[out_m]
            df_o = df_v[out_m]
            lpe_o = log_p_exp_v[out_m]
            lo = np.full(len(fr_o), np.log(0.1))
            hi = np.full(len(fr_o), np.log(d0_global))
            lsf_lo = stats.f.logsf(fr_o, df_o, 0.1)
            for _ in range(32):
                mid = 0.5 * (lo + hi)
                lsf_m = stats.f.logsf(fr_o, df_o, np.exp(mid))
                hi = np.where(lsf_m < lpe_o, mid, hi)
                lo = np.where(lsf_m >= lpe_o, mid, lo)
            d0_sol = np.where(lsf_lo < lpe_o, 0.0, np.exp(0.5 * (lo + hi)))
            d0_val[out_m] = np.minimum(d0_global, d0_sol)
        uniq_lp, inv_u = np.unique(-log_p_out_v, return_inverse=True)
        min_per_u = np.full(len(uniq_lp), d0_global, dtype=np.float64)
        np.minimum.at(min_per_u, inv_u, d0_val)
        env_u = np.minimum.accumulate(min_per_u)
        d0_vec[val_idx] = env_u[inv_u]

    df_total = d0_vec + np.maximum(df_vec, 0.0)
    s2_post = np.where(valid, (d0_vec * s2_prior + df_vec * s2) / np.maximum(df_total, 1e-12), s2_prior)
    return {
        "s2_post": s2_post, "s2_prior": s2_prior, "d0_vec": d0_vec,
        "df_total": np.maximum(df_total, 0.5), "d0_global": d0_global,
    }


def _inv_mills(a: np.ndarray) -> np.ndarray:
    out = np.empty_like(a)
    hi = a > -5.0
    out[hi] = np.exp(-0.5 * a[hi] ** 2) / (np.sqrt(2.0 * np.pi) * np.maximum(special.ndtr(a[hi]), 1e-300))
    lo = ~hi
    if np.any(lo):
        al = a[lo]
        out[lo] = -al - 1.0 / al
    return out


def asymmetric_ash_shrink(beta_hat: np.ndarray, se_hat: np.ndarray, df_vec: np.ndarray):
    """Zero-tuning Asymmetric Unimodal Student-t Scale-Mixture NPMLE shrinkage."""
    beta = np.asarray(beta_hat, dtype=np.float64)
    se = np.asarray(se_hat, dtype=np.float64)
    df = np.asarray(df_vec, dtype=np.float64)
    G = len(beta)
    valid = np.isfinite(beta) & np.isfinite(se) & (se > 1e-12) & np.isfinite(df) & (df >= 0.5)
    if int(np.sum(valid)) < 10:
        return beta.copy(), se.copy(), np.full(G, 0.5)

    bv, sv, dv = beta[valid], se[valid], df[valid]
    t_abs = np.abs(bv) / sv
    log_p_one = stats.t.logsf(t_abs, dv)
    z_eq = np.empty_like(t_abs)
    normal_range = log_p_one > -50.0
    if np.any(normal_range):
        z_eq[normal_range] = stats.norm.isf(np.exp(log_p_one[normal_range]))
    extreme = ~normal_range
    if np.any(extreme):
        lp = np.maximum(log_p_one[extreme], -1e6)
        z_eq[extreme] = np.sqrt(np.maximum(-2.0 * lp - np.log(np.maximum(-4.0 * np.pi * lp, 1.0)), 1.0))

    df_scale = np.sqrt(np.maximum(dv / np.maximum(dv - 2.0, 0.5), 1.0))
    ratio_z = np.zeros_like(bv)
    nz = z_eq > 1e-6
    np.divide(np.abs(bv), z_eq, out=ratio_z, where=nz)
    se_eff = np.where(nz, np.maximum(sv, ratio_z), sv * df_scale)
    se_eff = np.minimum(se_eff, sv * 10.0)

    w_min = max(float(np.quantile(se_eff, 0.05)) / 2.0, 1e-4)
    w_max = max(2.0 * float(np.sqrt(max(np.max(bv ** 2 - se_eff ** 2), w_min ** 2))), 4.0 * w_min)
    n_grid = int(np.clip(np.ceil(np.log(w_max / w_min) / np.log(np.sqrt(2.0))) + 1, 6, 32))
    w_grid = np.geomspace(w_min, w_max, n_grid)
    w2 = w_grid ** 2
    K = len(w_grid)

    s2 = se_eff ** 2
    L0 = stats.norm.pdf(bv, 0.0, se_eff)
    v_tot = s2[:, None] + w2[None, :]
    sd_tot = np.sqrt(v_tot)
    base_pdf = np.exp(-0.5 * np.minimum((bv[:, None] ** 2) / v_tot, 700.0)) / (np.sqrt(2.0 * np.pi) * sd_tot)
    arg = (bv[:, None] * w_grid[None, :]) / (se_eff[:, None] * sd_tot)
    L_mat = np.maximum(
        np.concatenate([L0[:, None], 2.0 * base_pdf * special.ndtr(arg), 2.0 * base_pdf * special.ndtr(-arg)], axis=1),
        1e-300,
    )

    pi = np.full(1 + 2 * K, 0.5 / (2 * K))
    pi[0] = 0.5
    n_v = float(len(bv))
    for _ in range(400):
        W = L_mat * pi[None, :]
        W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-300)
        pi_new = W.mean(axis=0)
        pi_new[0] = (W[:, 0].sum() + 1.0) / (n_v + 1.0)
        pi_new /= pi_new.sum()
        if np.max(np.abs(pi_new - pi)) < 1e-7:
            pi = pi_new
            break
        pi = pi_new

    W = L_mat * pi[None, :]
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-300)

    mu_k = bv[:, None] * (w2[None, :] / v_tot)
    tau_k = se_eff[:, None] * w_grid[None, :] / sd_tot
    alpha_pos = mu_k / np.maximum(tau_k, 1e-12)
    im_pos = _inv_mills(alpha_pos)
    im_neg = _inv_mills(-alpha_pos)
    m_pos = np.maximum(0.0, mu_k + tau_k * im_pos)
    m_neg = -np.maximum(0.0, -mu_k + tau_k * im_neg)
    e2_pos = mu_k ** 2 + tau_k ** 2 + mu_k * tau_k * im_pos
    e2_neg = mu_k ** 2 + tau_k ** 2 - mu_k * tau_k * im_neg

    W0, W_pos, W_neg = W[:, 0], W[:, 1:1 + K], W[:, 1 + K:]
    post_mean = np.sum(W_pos * m_pos, axis=1) + np.sum(W_neg * m_neg, axis=1)
    post_e2 = np.sum(W_pos * e2_pos, axis=1) + np.sum(W_neg * e2_neg, axis=1)
    post_sd = np.sqrt(np.maximum(post_e2 - post_mean ** 2, 1e-12))
    lfsr_v = np.clip(np.minimum(W0 + W_neg.sum(axis=1), W0 + W_pos.sum(axis=1)), 0.0, 1.0)

    out_mean = np.zeros(G, dtype=np.float64)
    out_sd = se.copy()
    out_lfsr = np.ones(G, dtype=np.float64)
    out_mean[valid] = post_mean
    out_sd[valid] = post_sd
    out_lfsr[valid] = lfsr_v
    return out_mean, out_sd, out_lfsr


def _half_sample_mode_1d(x: np.ndarray) -> float:
    x = np.sort(x[np.isfinite(x)])
    n = len(x)
    if n == 0:
        return 0.0
    while n > 3:
        h = (n + 1) // 2
        j = int(np.argmin(x[h - 1:] - x[:n - h + 1]))
        x = x[j:j + h]
        n = len(x)
    if n == 1:
        return float(x[0])
    if n == 2:
        return float(0.5 * (x[0] + x[1]))
    if (x[1] - x[0]) < (x[2] - x[1]):
        return float(0.5 * (x[0] + x[1]))
    if (x[2] - x[1]) < (x[1] - x[0]):
        return float(0.5 * (x[1] + x[2]))
    return float(x[1])


def _contrast_mode_refinement(beta_c: np.ndarray, se_c: np.ndarray, geff_ratio: float):
    """Stage B Compositional Alignment: Contrast-Space Asymmetric Spike-and-Slab Zero-Mode Estimator (unified 8-slab grid)."""
    valid = np.isfinite(beta_c) & np.isfinite(se_c) & (se_c > 1e-12)
    if int(np.sum(valid)) < 30:
        return 0.0, 0.0
    bv = beta_c[valid]
    sv = se_c[valid]
    se_cut = float(np.quantile(sv, 0.75))
    core_init = sv <= se_cut
    delta = -_half_sample_mode_1d(bv[core_init]) if int(np.sum(core_init)) >= 20 else -_half_sample_mode_1d(bv)

    # Unified 8-point slab grid matching pairwise_shifts_c (4^0 .. 4^7)
    slab_vars = np.array([1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0], dtype=np.float64)
    K = len(slab_vars)
    pi0 = 0.65
    pi_pos = np.full(K, 0.35 / (2 * K))
    pi_neg = np.full(K, 0.35 / (2 * K))
    inv_s2 = 1.0 / (sv ** 2)
    curv = 0.0

    for _ in range(40):
        z = (bv + delta) / sv
        z2 = z * z
        f0 = np.exp(-0.5 * np.minimum(z2, 700.0)) / np.sqrt(2.0 * np.pi)
        vt = 1.0 + slab_vars[None, :]
        sdt = np.sqrt(vt)
        sphi = np.sqrt(slab_vars[None, :] / vt)
        base = 2.0 * np.exp(-0.5 * np.minimum(z2[:, None] / vt, 700.0)) / (np.sqrt(2.0 * np.pi) * sdt)
        num0 = pi0 * f0
        npv = base * special.ndtr(z[:, None] * sphi) * pi_pos[None, :]
        nnv = base * special.ndtr(-z[:, None] * sphi) * pi_neg[None, :]
        denom = np.maximum(num0 + npv.sum(axis=1) + nnv.sum(axis=1), 1e-300)
        r0 = num0 / denom

        pi0 = float(np.clip(r0.mean(), 0.05, 0.999))
        pi_pos = np.maximum((npv / denom[:, None]).mean(axis=0), 1e-5)
        pi_neg = np.maximum((nnv / denom[:, None]).mean(axis=0), 1e-5)
        tot_p = pi0 + pi_pos.sum() + pi_neg.sum()
        pi0 /= tot_p; pi_pos /= tot_p; pi_neg /= tot_p

        w_g = r0 * inv_s2
        curv = float(np.sum(w_g))
        if curv <= 1e-12:
            break
        step = float(np.clip(-np.sum(w_g * (bv + delta)) / curv, -1.0, 1.0))
        delta += step
        if abs(step) < 1e-10:
            break

    var_delta = 1.0 / max(curv * max(geff_ratio, 1e-4), 1e-12)
    return float(delta), float(var_delta)


def _invariant_gauge_inflation(s2_post: np.ndarray, Finv_cc: np.ndarray, V_gauge: np.ndarray) -> np.ndarray:
    """Unit-scale-invariant gauge variance inflation factor 1 + tr(Finv_cc^{-1} V_gauge) / (q * s2_post)."""
    Ge, q, _ = Finv_cc.shape
    if not np.any(V_gauge > 0):
        return np.ones(Ge, dtype=np.float64)
    if q == 1:
        return 1.0 + np.maximum(V_gauge[:, 0, 0], 0.0) / np.maximum(s2_post * Finv_cc[:, 0, 0], 1e-30)
    infl = np.ones(Ge, dtype=np.float64)
    eye_q = 1e-12 * np.eye(q)
    for g in range(Ge):
        M_g = Finv_cc[g] + eye_q
        tr_rel = float(np.trace(np.linalg.solve(M_g, V_gauge[g])))
        infl[g] = 1.0 + max(tr_rel, 0.0) / max(q * float(s2_post[g]), 1e-12)
    return infl


def _estimate_block_random_intercept_var_infl(
    res_std: np.ndarray, w_full: np.ndarray, Xa: np.ndarray, Finv_full: np.ndarray,
    block_id: np.ndarray, p0: int,
):
    """Exchangeable random-intercept correlation estimation (limma::duplicateCorrelation / dream equivalent).

    Computes exact between-block and within-block design ranks for unbiased ANOVA ICC estimation,
    exact WLS sandwich variance inflation Var_exch(beta_c) / Var_ind(beta_c), exact residual
    expectation correction tr((I - H) R(rho)) / (Da - p), and donor-bounded effective residual df.
    """
    Da, Ge = res_std.shape
    p = Xa.shape[1]
    q = p - p0
    uniq_b, inv_b = np.unique(block_id, return_inverse=True)
    B = len(uniq_b)
    if B <= 1 or B >= Da:
        return np.ones(Ge, dtype=np.float64), np.ones(Ge, dtype=np.float64), np.ones(Ge, dtype=np.float64), 0.0, float(Da - p)

    m_b = np.bincount(inv_b, minlength=B).astype(np.float64)
    B_ind = sp.csr_matrix((np.ones(Da, dtype=np.float64), (inv_b, np.arange(Da))), shape=(B, Da))
    # Exact trace decomposition of H = Q_X Q_X^T onto block-mean subspace P_B = B^T diag(1/m_b) B:
    # p_between = tr(H P_B) in [1, min(p, B)], p_within = p - p_between -> df_between + df_within == Da - p identically!
    Q_X, _ = np.linalg.qr(Xa, mode="reduced")
    BQ = B_ind @ Q_X  # (B, p)
    p_between = float(np.clip(np.sum((BQ ** 2) / np.maximum(m_b[:, None], 1.0)), 1.0, float(min(p, B))))
    p_within = max(0.0, float(p) - p_between)
    df_between = max(float(B) - p_between, 1.0)
    df_within = max(float(Da - B) - p_within, 1.0)

    # Exact one-way ANOVA on standardized working residuals using unbiased residual df denominators!
    sum_b = np.zeros((B, Ge), dtype=np.float64)
    np.add.at(sum_b, inv_b, res_std)
    mean_b = sum_b / np.maximum(m_b[:, None], 1.0)
    grand_m = np.mean(res_std, axis=0, keepdims=True)
    ss_between = np.sum(m_b[:, None] * ((mean_b - grand_m) ** 2), axis=0)
    ss_within = np.sum((res_std - mean_b[inv_b]) ** 2, axis=0)
    ms_between = ss_between / float(df_between)
    ms_within = ss_within / float(df_within)
    m0 = float((Da - np.sum(m_b ** 2) / Da) / max(B - 1, 1))
    # Unbiased pooled-ANOVA consensus ICC (avoids negative small-df median bias of F(df_between, df_within)!)
    # Normalize each gene's MS by its total variance scale so all genes contribute equally to the pooled consensus
    # res_std is already Pearson-standardized (unit scale); use 5%-trimmed mean directly (zero denominator self-shrinkage!)
    lo_b, hi_b = np.quantile(ms_between, [0.05, 0.95])
    lo_w, hi_w = np.quantile(ms_within, [0.05, 0.95])
    msb_pool = float(np.mean(np.clip(ms_between, lo_b, hi_b)))
    msw_pool = float(np.mean(np.clip(ms_within, lo_w, hi_w)))
    sig2_b_pool = max(0.0, (msb_pool - msw_pool) / max(m0, 1e-6))
    rho_med = float(np.clip(sig2_b_pool / max(sig2_b_pool + msw_pool, 1e-12), 0.0, 0.95))

    sig2_b = np.maximum(0.0, (ms_between - ms_within) / max(m0, 1e-6))
    rho_raw = np.clip(sig2_b / np.maximum(sig2_b + ms_within, 1e-12), 0.0, 0.95)
    # Fisher-z EB moderation toward unbiased pooled consensus rho_med (shrinking strongly when df_between is small!)
    z_rho = np.arctanh(np.clip(rho_raw, 0.0, 0.95))
    z_med = float(np.arctanh(rho_med))
    w_eb = float(df_between) / (float(df_between) + 20.0)
    rho_g = np.clip(np.tanh(w_eb * z_rho + (1.0 - w_eb) * z_med), 0.0, 0.95)

    # Exact WLS sandwich variance inflation using true influence A[g, i, d] = (Finv_c[g] @ X^T)[i, d] * sqrt(w[d, g]):
    # Under Cov(z_g) = R(rho_g) = (1 - rho_g) I + rho_g B B^T:
    #   Var_exch(beta_c) = (1 - rho_g) Finv_cc + rho_g * sum_b a_b a_b^T
    # where a_b[g, i] = sum_{d in b} A[g, i, d]!
    Finv_c = Finv_full[:, p0:, :]        # (Ge, q, p)
    Finv_cc = Finv_full[:, p0:, p0:]     # (Ge, q, q)
    B_T = B_ind.T
    A_wls = (Finv_c @ Xa.T) * np.sqrt(np.maximum(w_full.T, 0.0))[:, None, :]  # (Ge, q, Da)
    if q == 1:
        a_blk = A_wls[:, 0, :] @ B_T  # (Ge, B)
        var_b = np.sum(a_blk ** 2, axis=1)
        var_ind = np.maximum(Finv_cc[:, 0, 0], 1e-30)
        var_infl = np.maximum((1.0 - rho_g) + rho_g * (var_b / var_ind), 1.0)
    else:
        # Exact trace-normalized sandwich ratio tr(Finv_cc^{-1} V_exch) / q
        V_blk = np.zeros((Ge, q, q), dtype=np.float64)
        a_blk_all = np.empty((Ge, q, B), dtype=np.float64)
        for i in range(q):
            a_blk_all[:, i, :] = A_wls[:, i, :] @ B_T
        V_blk = np.einsum("gib,gjb->gij", a_blk_all, a_blk_all, optimize=True)
        var_infl = np.ones(Ge, dtype=np.float64)
        eye_q = 1e-12 * np.eye(q)
        for g in range(Ge):
            tr_blk = float(np.trace(np.linalg.solve(Finv_cc[g] + eye_q, V_blk[g]))) / float(q)
            var_infl[g] = max((1.0 - rho_g[g]) + rho_g[g] * tr_blk, 1.0)

    # Exact downward-bias correction for residual variance s2_raw under positive block correlation R(rho):
    # E[sum_d (1 - h_d) z_d^2] = tr((I - H) R(rho)) = (Da - p) - rho * (tr(H B B^T) - p)
    # Compute average projection H_bar using median weights across genes:
    w_bar = np.maximum(np.median(w_full, axis=1), 1e-12)
    Q_w, _ = np.linalg.qr(Xa * np.sqrt(w_bar)[:, None], mode="reduced")  # (Da, p)
    Q_blk = B_ind @ Q_w  # (B, p)
    tr_HB = float(np.sum(Q_blk * Q_blk))
    nu_ind = max(float(Da - p), 1.0)
    # Exact expectation ratio E[s2_raw(rho)] / sigma^2 = 1 - rho * (tr_HB - p) / (Da - p)
    s2_bias_corr = 1.0 / np.clip(1.0 - rho_g * max(tr_HB - float(p), 0.0) / nu_ind, 0.2, 1.0)

    # Smooth donor-bounded effective residual df (conservative lower bound) for block-exchangeable contrast variance:
    # At rho = 0 -> (Da - p); for any positive intra-block correlation rho > 0, donor-level mean squares dominate
    # with effective df smoothly transitioning as (1 - rho)^2 / (1 + (m0 - 1) * rho)^2 toward (B - p_between)!
    m_scale = 1.0 + (max(m0, 1.0) - 1.0) * rho_g
    w_within_df = ((1.0 - rho_g) / m_scale) ** 2
    nu_re = float(df_between) + w_within_df * float(df_within)
    df_ratio = np.clip(nu_re / nu_ind, float(df_between) / nu_ind, 1.0)
    return var_infl, s2_bias_corr, df_ratio, rho_med, float(df_between)


def fit_isocline_atom(
    C_dg: np.ndarray,
    L_d: np.ndarray,
    kappa_d: np.ndarray,
    rho_d: np.ndarray,
    psi_g: np.ndarray,
    X: np.ndarray,
    X0: np.ndarray,
    X1: np.ndarray,
    gamma_override: np.ndarray | None = None,
    v_donor_override: np.ndarray | None = None,
    phi_cell_override: np.ndarray | None = None,
    block_id: np.ndarray | None = None,
    offset_dg: np.ndarray | None = None,
    weights_dg: np.ndarray | None = None,
    lfc_threshold: float = 0.0,
    run_shrink: bool = True,
    warn_low_df: bool = False,
    backend: str = "auto",
):
    """Unified donor-level Full-p Heinze-Schemper Firth QLF + Block-Schur/Random-Intercept + Log-Expander Pairwise-Hodge + Continuous EB."""
    D, G = C_dg.shape
    p, p0, q = X.shape[1], X0.shape[1], X1.shape[1]
    active = L_d > 0
    Da = int(np.sum(active))

    def _empty(gamma=None, v_d=None):
        return {
            "log2fc": np.zeros(G), "log2fc_shrunk": np.full(G, np.nan), "se": np.full(G, np.nan),
            "stat": np.zeros(G), "pval": np.ones(G), "df_total": np.ones(G), "lfsr": np.full(G, np.nan),
            "tested": np.zeros(G, dtype=bool), "converged": np.ones(G, dtype=bool),
            "gamma": np.zeros(D) if gamma is None else gamma,
            "v_donor": np.zeros(D) if v_d is None else v_d,
            "d0_global": np.nan, "kappa4_donor": 0.0, "geff_ratio": 1.0,
            "block_mode": "none", "block_icc": 0.0,
        }

    if Da <= p:
        if warn_low_df:
            warnings.warn(
                f"Insufficient residual degrees of freedom ({Da} active donors <= {p} design parameters); "
                "cannot estimate biological dispersion (returning pval=1.0).",
                UserWarning,
                stacklevel=3,
            )
        return _empty()

    Xa = X[active]
    X0a = X0[active]
    if np.linalg.matrix_rank(Xa) < p:
        if warn_low_df:
            warnings.warn("Active donors are rank-deficient for the design matrix (returning pval=1.0).", UserWarning, stacklevel=3)
        return _empty()

    if lfc_threshold < 0.0:
        raise ValueError(f"lfc_threshold must be >= 0, got {lfc_threshold}.")
    if lfc_threshold > 0.0 and q > 1:
        raise ValueError("lfc_threshold (TREAT) is only defined for 1-df scalar contrasts (q == 1).")

    # Determine block handling: (a) within-block contrast -> exact O(G*D*p^2) fixed-effect Block-Schur;
    # (b) between-block contrast -> exchangeable random-intercept mixed model
    block_mode = "none"
    bid_a = None
    B_act = 0
    X_blk_full, X0_blk = None, None
    p_eff_resid = p
    if block_id is not None:
        _, bid_a = np.unique(block_id[active], return_inverse=True)
        bid_a = bid_a.astype(np.int32)
        B_act = int(np.max(bid_a)) + 1
        if 1 < B_act < Da:
            X1_bc = Xa[:, p0:].copy()
            X0_bc = X0a.copy()
            for bi in range(B_act):
                mb = (bid_a == bi)
                X1_bc[mb] -= X1_bc[mb].mean(axis=0, keepdims=True)
                X0_bc[mb] -= X0_bc[mb].mean(axis=0, keepdims=True)
            # Extract exact orthonormal basis of within-block nuisance space X0_bc (works for ANY rotated linear contrast!)
            u0, s0, _ = np.linalg.svd(X0_bc, full_matrices=False)
            r0_blk = int(np.sum(s0 > 1e-8 * max(float(s0[0]) if len(s0) else 0.0, 1e-12)))
            X0_blk_cand = u0[:, :r0_blk] * np.sqrt(float(Da)) if r0_blk > 0 else np.empty((Da, 0), dtype=np.float64)
            # Check that X1_bc has full column rank q orthogonal to X0_blk_cand!
            X1_orth_blk = X1_bc - (u0[:, :r0_blk] @ (u0[:, :r0_blk].T @ X1_bc) if r0_blk > 0 else 0.0)
            s1_orth = np.linalg.svd(X1_orth_blk, compute_uv=False)
            r1_orth = int(np.sum(s1_orth > 1e-8 * max(float(np.linalg.norm(X1_bc)), 1e-12)))
            if r1_orth == q and (Da - B_act - r0_blk - q) >= 1:
                X0_blk = X0_blk_cand
                X_blk_full = np.hstack([X0_blk, X1_bc]) if r0_blk > 0 else X1_bc.copy()
                block_mode = "fixed_schur"
                p_eff_resid = B_act + X_blk_full.shape[1]
            else:
                block_mode = "random_intercept"

    off_full = None if offset_dg is None else np.asarray(offset_dg, dtype=np.float64)
    wt_full = None if weights_dg is None else np.asarray(weights_dg, dtype=np.float64)
    bid_for_fixed = block_id if block_mode == "fixed_schur" else None

    phi_cell = (
        np.asarray(phi_cell_override, dtype=np.float64)
        if phi_cell_override is not None
        else rho_d[:, None] * psi_g[None, :]
    )
    if gamma_override is None:
        tau2_0 = fit_smooth_dispersion_trend(
            C_dg, L_d, kappa_d, rho_d, psi_g, np.zeros(D), X,
            offset_dg=off_full, block_id=bid_for_fixed, phi_cell_override=phi_cell_override,
        )
        phi_0 = tau2_0[None, :] + phi_cell
        gamma_d, v_donor = pairwise_hodge_gauge(
            C_dg, L_d, kappa_d, phi_0, geff_ratio=1.0, offset_dg=off_full, block_id=block_id, backend=backend,
        )
    else:
        gamma_d = gamma_override.copy()
        v_donor = v_donor_override.copy() if v_donor_override is not None else np.zeros(D, dtype=np.float64)

    tau2_trend = fit_smooth_dispersion_trend(
        C_dg, L_d, kappa_d, rho_d, psi_g, gamma_d, X,
        offset_dg=off_full, block_id=bid_for_fixed, phi_cell_override=phi_cell_override,
    )
    phi_dg = tau2_trend[None, :] + phi_cell

    eff_L = np.maximum(L_d * np.exp(gamma_d), 1e-12)
    expr = C_dg[active].sum(axis=0) > 0
    expr_idx = np.where(expr)[0]
    Ge = len(expr_idx)
    if Ge == 0:
        return _empty(gamma_d, v_donor)

    La = eff_L[active]
    ka = kappa_d[active]
    Ca = C_dg[np.ix_(active, expr_idx)]
    phia = phi_dg[np.ix_(active, expr_idx)]
    off_a = None if off_full is None else off_full[np.ix_(active, expr_idx)]
    wt_a = None
    if wt_full is not None:
        # Strict weight-scale invariance: normalize positive weights per gene to mean 1.0 before IRLS!
        wt_raw = np.maximum(wt_full[np.ix_(active, expr_idx)], 0.0)
        pos_m = wt_raw > 0.0
        pos_cnt = np.maximum(np.sum(pos_m, axis=0), 1.0)
        w_mean = np.sum(wt_raw, axis=0) / pos_cnt
        wt_a = np.where(w_mean[None, :] > 1e-30, wt_raw / np.maximum(w_mean[None, :], 1e-30), 1.0)

    def _fit_qlf(La_in):
        if block_mode == "fixed_schur":
            return solve_block_firth_qlf(
                Ca, La_in, ka, phia, X_blk_full, X0_blk, bid_a,
                max_iter=25, offset_dg=off_a, weights_dg=wt_a, backend=backend,
            )
        return solve_firth_qlf(
            Ca, La_in, ka, phia, Xa, X0a,
            max_iter=25, offset_dg=off_a, weights_dg=wt_a, backend=backend,
        )

    firth = _fit_qlf(La)
    beta_full, mu_full, w_full, h_full = firth["beta"], firth["mu"], firth["w"], firth["h"]
    Finv_full, dev_full, delta_D, conv_e = firth["Finv"], firth["dev"], firth["delta_D"], firth["converged"]

    X_active_des = X_blk_full if block_mode == "fixed_schur" else Xa
    p0_eff = X0_blk.shape[1] if block_mode == "fixed_schur" else p0
    bid_active_fixed = bid_a if block_mode == "fixed_schur" else None

    res_work = (Ca - mu_full) / np.maximum(mu_full, 1e-12)
    kappa4_donor, geff_ratio = signal_free_kurtosis_and_geff(res_work, w_full, X_active_des, block_id=bid_active_fixed)
    v_donor_temp = v_donor / max(geff_ratio, 1e-4)

    # Stage B Compositional Refinement across all q >= 1 contrast columns
    # Scale Stage B sampling SE by the actual model contrast variance factor (exchangeable RE inflation when blocked)
    extra_var_contrast = np.zeros(q, dtype=np.float64)
    if gamma_override is None:
        if block_mode == "random_intercept":
            res_std_0 = (Ca - mu_full) / np.sqrt(np.maximum(mu_full * (ka[:, None] + phia * mu_full), 1e-12))
            re_var_infl_0, s2_bc_0, _, _, _ = _estimate_block_random_intercept_var_infl(
                res_std_0, w_full, Xa, Finv_full, bid_a, p0,
            )
            se_var_scale_0 = re_var_infl_0 * s2_bc_0
        else:
            se_var_scale_0 = np.ones(Ge, dtype=np.float64)

        gamma_adj_tot = np.zeros(Da, dtype=np.float64)
        any_shift = False
        for j in range(q):
            xj = X_active_des[:, p0_eff + j]
            xj_span = float(np.max(xj) - np.min(xj))
            if xj_span <= 1e-12:
                continue
            se_span = np.sqrt(np.maximum(Finv_full[:, p0_eff + j, p0_eff + j] * se_var_scale_0 * (xj_span ** 2), 1e-12))
            delta_c, var_dc = _contrast_mode_refinement(beta_full[p0_eff + j, :] * xj_span, se_span, geff_ratio)
            if abs(delta_c) > 1e-5:
                delta_nat = delta_c / xj_span
                gamma_adj_tot += -delta_nat * (xj - np.mean(xj))
                extra_var_contrast[j] = var_dc / (xj_span ** 2)
                any_shift = True
        if any_shift:
            gamma_d_new = gamma_d.copy()
            gamma_d_new[active] = gamma_d[active] + gamma_adj_tot
            gamma_d_new[active] -= np.mean(gamma_d_new[active])
            gamma_d = gamma_d_new
            eff_L = np.maximum(L_d * np.exp(gamma_d), 1e-12)
            La = eff_L[active]
            firth = _fit_qlf(La)
            beta_full, mu_full, w_full, h_full = firth["beta"], firth["mu"], firth["w"], firth["h"]
            Finv_full, dev_full, delta_D, conv_e = firth["Finv"], firth["dev"], firth["delta_D"], firth["converged"]
            res_work = (Ca - mu_full) / np.maximum(mu_full, 1e-12)
            kappa4_donor, geff_ratio = signal_free_kurtosis_and_geff(res_work, w_full, X_active_des, block_id=bid_active_fixed)
            v_donor_temp = v_donor / max(geff_ratio, 1e-4)

    e_d, v_d = expected_deviance_moments(mu_full, ka, phia, backend=backend)
    one_m_h = np.maximum(1.0 - h_full, 1e-4)
    if wt_a is not None:
        # Under precision weights Var(C) = (sigma^2 / w) V(mu), E[w * D] = sigma^2 * (1 - h) * e_d for w > 0!
        w_pres = (wt_a > 0.0).astype(np.float64)
        denom_e = np.sum(w_pres * one_m_h * e_d, axis=0)
        denom_v = np.sum(w_pres * (one_m_h ** 2) * v_d, axis=0)
    else:
        denom_e = np.sum(one_m_h * e_d, axis=0)
        denom_v = np.sum((one_m_h ** 2) * v_d, axis=0)

    nu_resid = max(float(Da - p_eff_resid), 1.0)
    s2_raw = np.sum(dev_full, axis=0) / np.maximum(denom_e, 1e-6)
    df_count = np.minimum(2.0 * (denom_e ** 2) / np.maximum(denom_v, 1e-6), nu_resid)
    df_eff = np.maximum(df_count / (1.0 + 0.5 * kappa4_donor), 0.5)

    # Random-intercept variance inflation, residual-bias correction, and donor-bounded effective df
    re_var_infl = np.ones(Ge, dtype=np.float64)
    block_icc = 0.0
    df_between_re = None
    if block_mode == "random_intercept":
        res_std = (Ca - mu_full) / np.sqrt(np.maximum(mu_full * (ka[:, None] + phia * mu_full), 1e-12))
        re_var_infl, s2_bias_corr, df_ratio_re, block_icc, df_between_re = _estimate_block_random_intercept_var_infl(
            res_std, w_full, Xa, Finv_full, bid_a, p0,
        )
        s2_raw = s2_raw * s2_bias_corr
        df_eff = np.maximum(df_eff * df_ratio_re, 0.5)

    log_mean = np.log1p(np.mean(Ca / La[:, None], axis=0) * np.median(La))
    mean_mu_eff = np.mean(mu_full / np.maximum(ka[:, None], 1e-12), axis=0)
    df_info_frac = np.clip(df_count / nu_resid, 0.0, 1.0)
    eb = smyth_phipson_eb(
        s2_raw, df_eff, log_mean=log_mean, mean_mu_eff=mean_mu_eff, df_info_frac=df_info_frac, robust=True,
    )
    s2_post = eb["s2_post"] * re_var_infl
    df_total = eb["df_total"]

    beta_c = beta_full[p0_eff:, :]
    Finv_cc = Finv_full[:, p0_eff:, p0_eff:]

    # Exact O(G * D * q^2) gauge variance contraction (zero D x D Sigma!)
    v_act = v_donor_temp[active]
    V_gauge = _contract_gauge_variance_od(Finv_full[:, p0_eff:, :], X_active_des, w_full, v_act, block_id=bid_active_fixed)
    if np.any(extra_var_contrast > 0.0):
        V_gauge = V_gauge.copy()
        for j in range(q):
            if extra_var_contrast[j] > 0.0:
                V_gauge[:, j, j] = np.maximum(V_gauge[:, j, j], extra_var_contrast[j])

    gauge_infl = _invariant_gauge_inflation(s2_post, Finv_cc, V_gauge)
    F_stat = (delta_D / q) / np.maximum(s2_post * gauge_infl, 1e-12)

    lfc_e = np.zeros(Ge)
    se_e = np.full(Ge, np.nan)
    lfc_s_e = np.full(Ge, np.nan)
    lfsr_e = np.full(Ge, np.nan)
    if q == 1:
        inv_ln2 = 1.0 / np.log(2.0)
        lfc_e = beta_c[0] * inv_ln2
        se_e = np.sqrt(np.maximum(s2_post * Finv_cc[:, 0, 0] + V_gauge[:, 0, 0], 1e-30)) * inv_ln2
        if lfc_threshold > 0.0:
            abs_lfc = np.abs(lfc_e)
            t_hi = (abs_lfc - lfc_threshold) / np.maximum(se_e, 1e-12)
            t_lo = (abs_lfc + lfc_threshold) / np.maximum(se_e, 1e-12)
            pvals_e = np.clip(stats.t.sf(t_hi, df_total) + stats.t.sf(t_lo, df_total), 0.0, 1.0)
            F_stat = (np.maximum(abs_lfc - lfc_threshold, 0.0) / np.maximum(se_e, 1e-12)) ** 2
        else:
            pvals_e = np.clip(np.nan_to_num(stats.f.sf(np.maximum(F_stat, 0.0), q, df_total), nan=1.0), 0.0, 1.0)
        if run_shrink:
            lfc_s_e, _, lfsr_e = asymmetric_ash_shrink(lfc_e, se_e, df_total)
        else:
            lfc_s_e = lfc_e.copy()
    else:
        lfc_e = np.full(Ge, np.nan)
        pvals_e = np.clip(np.nan_to_num(stats.f.sf(np.maximum(F_stat, 0.0), q, df_total), nan=1.0), 0.0, 1.0)

    out_lfc = np.zeros(G) if q == 1 else np.full(G, np.nan)
    out_lfc_s = np.zeros(G) if q == 1 else np.full(G, np.nan)
    out_se = np.full(G, np.nan)
    out_stat = np.zeros(G); out_p = np.ones(G); out_df = np.ones(G); out_lfsr = np.full(G, np.nan)
    out_tested = np.zeros(G, dtype=bool); out_conv = np.ones(G, dtype=bool)
    out_lfc[expr_idx] = lfc_e; out_lfc_s[expr_idx] = lfc_s_e; out_se[expr_idx] = se_e
    out_stat[expr_idx] = F_stat; out_p[expr_idx] = pvals_e; out_df[expr_idx] = df_total; out_lfsr[expr_idx] = lfsr_e
    out_tested[expr_idx] = True; out_conv[expr_idx] = conv_e

    return {
        "log2fc": out_lfc, "log2fc_shrunk": out_lfc_s, "se": out_se,
        "stat": out_stat, "pval": out_p, "df_total": out_df, "lfsr": out_lfsr,
        "tested": out_tested, "converged": out_conv,
        "gamma": gamma_d, "v_donor": v_donor_temp, "d0_global": eb["d0_global"],
        "kappa4_donor": kappa4_donor, "geff_ratio": geff_ratio,
        "block_mode": block_mode, "block_icc": block_icc,
    }


def fit_paired_isocline_atom(
    Cn: np.ndarray, Cp: np.ndarray,
    Ln: np.ndarray, Lp: np.ndarray,
    kn: np.ndarray, kp: np.ndarray,
    rn: np.ndarray, rp: np.ndarray,
    psin: np.ndarray, psip: np.ndarray,
    X: np.ndarray, X0: np.ndarray, X1: np.ndarray,
    phi_cell_n_override: np.ndarray | None = None,
    phi_cell_p_override: np.ndarray | None = None,
    lfc_threshold: float = 0.0,
    backend: str = "auto",
):
    """Exact Block-Schur Paired 2-Pole Firth QLF (O(G * D * p^2) + O(G * D) gauge variance!)."""
    D, G = Cn.shape
    p, p0, q = X.shape[1], X0.shape[1], X1.shape[1]
    both = (Ln > 0) & (Lp > 0)
    Db = int(np.sum(both))
    if Db <= p or np.linalg.matrix_rank(X[both]) < p:
        return {"pval": np.ones(G, dtype=np.float64), "stat": np.zeros(G, dtype=np.float64)}

    Xb = X[both]; X0b = X0[both]
    Cnb = Cn[both]; Cpb = Cp[both]
    Lnb = Ln[both]; Lpb = Lp[both]
    knb = kn[both]; kpb = kp[both]
    rnb = rn[both]; rpb = rp[both]
    phi_cell_nb = (
        np.asarray(phi_cell_n_override, dtype=np.float64)[both]
        if phi_cell_n_override is not None
        else rnb[:, None] * psin[None, :]
    )
    phi_cell_pb = (
        np.asarray(phi_cell_p_override, dtype=np.float64)[both]
        if phi_cell_p_override is not None
        else rpb[:, None] * psip[None, :]
    )

    expr = (Cnb.sum(axis=0) + Cpb.sum(axis=0)) > 0
    expr_idx = np.where(expr)[0]
    Ge = len(expr_idx)
    if Ge == 0:
        return {"pval": np.ones(G, dtype=np.float64), "stat": np.zeros(G, dtype=np.float64)}

    C_2d = np.vstack([Cnb, Cpb])
    L_2d = np.concatenate([Lnb, Lpb])
    k_2d = np.concatenate([knb, kpb])
    r_2d = np.concatenate([rnb, rpb])
    psi_2d = 0.5 * (psin + psip)

    y_diff = np.log((Cpb[:, expr_idx] + 0.5 * kpb[:, None]) / Lpb[:, None]) - np.log((Cnb[:, expr_idx] + 0.5 * knb[:, None]) / Lnb[:, None])
    Qb, _ = np.linalg.qr(Xb, mode="reduced")
    res0 = y_diff - Qb @ (Qb.T @ y_diff)
    s2_diff = np.sum(res0 ** 2, axis=0) / max(Db - p, 1)
    tau2_e = np.full(Ge, float(np.clip(np.median(s2_diff) * 0.25, 1e-3, 1.0)))
    if phi_cell_n_override is not None or phi_cell_p_override is not None:
        phi_cell_2d = np.vstack([phi_cell_nb, phi_cell_pb])
    else:
        phi_cell_2d = r_2d[:, None] * psi_2d[None, :]
    phi_2d_full = np.full((2 * Db, G), float(np.median(tau2_e))) + phi_cell_2d
    gamma_2d, v_donor_2d = pairwise_hodge_gauge(C_2d, L_2d, k_2d, phi_2d_full, geff_ratio=1.0, backend=backend)

    Lnb_eff = np.maximum(Lnb * np.exp(gamma_2d[:Db]), 1e-12)
    Lpb_eff = np.maximum(Lpb * np.exp(gamma_2d[Db:]), 1e-12)

    tot_e = (Cnb[:, expr_idx] + Cpb[:, expr_idx]).sum(axis=0)
    lm_e = np.log1p(tot_e / (2.0 * Db))
    m_avg = np.maximum(0.5 * (Cnb[:, expr_idx] + Cpb[:, expr_idx]), 0.5)
    shot_e = np.mean(knb[:, None] / m_avg + kpb[:, None] / m_avg + (phi_cell_nb[:, expr_idx] + phi_cell_pb[:, expr_idx]), axis=0)
    t_raw = np.clip(0.5 * np.maximum(s2_diff - shot_e, 0.0), 1e-3, 2.0)
    if Ge >= 40:
        tr_p, ok = _binned_median_trend(lm_e, t_raw, max_bins=8, min_per_bin=8, trim=(0.10, 0.90))
        if ok:
            tau2_e = np.clip(tr_p, 1e-3, 2.0)
        else:
            lo_t, hi_t = np.quantile(t_raw, [0.10, 0.90])
            tau2_e = np.full(Ge, float(np.clip(np.mean(np.clip(t_raw, lo_t, hi_t)), 1e-3, 2.0)))

    phin_e = tau2_e[None, :] + phi_cell_nb[:, expr_idx]
    phip_e = tau2_e[None, :] + phi_cell_pb[:, expr_idx]

    pf = solve_paired_firth_qlf(
        Cnb[:, expr_idx], Cpb[:, expr_idx], Lnb_eff, Lpb_eff, knb, kpb, phin_e, phip_e, Xb, X0b,
        max_iter=25, backend=backend,
    )
    en, vn = expected_deviance_moments(pf["mu_n"], knb, phin_e, backend=backend)
    ep, vp = expected_deviance_moments(pf["mu_p"], kpb, phip_e, backend=backend)
    omhn = np.maximum(1.0 - pf["h_n"], 1e-4)
    omhp = np.maximum(1.0 - pf["h_p"], 1e-4)
    denom_e = np.sum(omhn * en + omhp * ep, axis=0)
    denom_v = np.sum((omhn ** 2) * vn + (omhp ** 2) * vp, axis=0)
    nu_p = max(float(Db - p), 1.0)
    s2_raw = np.sum(pf["dev_n"] + pf["dev_p"], axis=0) / np.maximum(denom_e, 1e-6)
    df_count = np.minimum(2.0 * (denom_e ** 2) / np.maximum(denom_v, 1e-6), nu_p)

    res_pair = (Cpb[:, expr_idx] - pf["mu_p"]) / np.maximum(pf["mu_p"], 1e-12) - (Cnb[:, expr_idx] - pf["mu_n"]) / np.maximum(pf["mu_n"], 1e-12)
    kappa4_p, geff_p = signal_free_kurtosis_and_geff(res_pair, pf["w_pair"], Xb)
    df_eff = np.maximum(df_count / (1.0 + 0.5 * kappa4_p), 0.5)

    mean_mu_p = 0.5 * (np.mean(pf["mu_n"] / np.maximum(knb[:, None], 1e-12), axis=0) + np.mean(pf["mu_p"] / np.maximum(kpb[:, None], 1e-12), axis=0))
    eb = smyth_phipson_eb(
        s2_raw, df_eff, log_mean=lm_e, mean_mu_eff=mean_mu_p, df_info_frac=np.clip(df_count / nu_p, 0.0, 1.0), robust=True,
    )
    s2_post = eb["s2_post"]

    # Exact O(G * D * q^2) paired-pole gauge variance contraction!
    # For delta_gamma[d] = gamma_2d[Db+d] - gamma_2d[d], Cov(delta_gamma) = diag(v_n + v_p) since P_orth(e_{Db+d} - e_d) == e_{Db+d} - e_d!
    v_diff = (v_donor_2d[:Db] + v_donor_2d[Db:]) / max(geff_p, 1e-4)
    A_p = (pf["Sinv"][:, p0:, :] @ Xb.T) * pf["w_pair"].T[:, None, :]  # (Ge, q, Db)
    if q == 1:
        V_gauge_p = np.sum((A_p[:, 0, :] ** 2) * v_diff[None, :], axis=1)[:, None, None]
    else:
        V_gauge_p = np.einsum("gid,gjd->gij", A_p * v_diff[None, None, :], A_p, optimize=True)
    gauge_infl_p = _invariant_gauge_inflation(s2_post, pf["Sinv"][:, p0:, p0:], V_gauge_p)
    if lfc_threshold > 0.0 and q == 1:
        inv_ln2 = 1.0 / np.log(2.0)
        # Paired 2-pole contrast delta_beta is the difference between poles (scaled by 1/2 per pole, total diff = beta)
        # Under H0: |log2FC(x)| <= tau everywhere, the between-pole difference |beta_+ - beta_-| <= 2*tau!
        tau_diff = 2.0 * lfc_threshold
        lfc_p = np.abs(pf["beta"][p0, :]) * inv_ln2
        se_p = np.sqrt(np.maximum(s2_post * pf["Sinv"][:, p0, p0] + V_gauge_p[:, 0, 0], 1e-30)) * inv_ln2
        t_hi = (lfc_p - tau_diff) / np.maximum(se_p, 1e-12)
        t_lo = (lfc_p + tau_diff) / np.maximum(se_p, 1e-12)
        pvals_e = np.clip(stats.t.sf(t_hi, eb["df_total"]) + stats.t.sf(t_lo, eb["df_total"]), 0.0, 1.0)
        F_stat = (np.maximum(lfc_p - tau_diff, 0.0) / np.maximum(se_p, 1e-12)) ** 2
    else:
        F_stat = (pf["delta_D"] / q) / np.maximum(s2_post * gauge_infl_p, 1e-12)
        pvals_e = np.clip(np.nan_to_num(stats.f.sf(np.maximum(F_stat, 0.0), q, eb["df_total"]), nan=1.0), 0.0, 1.0)

    out_p = np.ones(G, dtype=np.float64)
    out_s = np.zeros(G, dtype=np.float64)
    out_p[expr_idx] = pvals_e
    out_s[expr_idx] = F_stat
    return {"pval": out_p, "stat": out_s}
