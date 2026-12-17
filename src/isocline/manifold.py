"""Unified continuous manifold operator, data-driven identifiability-preserving partitioning,
continuous donor-overlap direct standardization, and cell-level isocline synthesis (v0.2.0)."""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp


def _is_identifiable_donor_counts(d_counts: np.ndarray, X: np.ndarray) -> bool:
    """Return True iff the active donors (count > 0) have strictly full design rank + >= 1 residual df."""
    pres = d_counts > 0
    p = X.shape[1]
    if int(np.sum(pres)) <= p:
        return False
    return int(np.linalg.matrix_rank(X[pres])) == p


def _split_stratum_deterministic(Z_sub: np.ndarray, max_iter: int = 15) -> np.ndarray:
    """Deterministic, rotation- and cell-order-invariant 2-means split seeded by farthest pair from centroid."""
    n = Z_sub.shape[0]
    if n < 2:
        return np.zeros(n, dtype=np.int8)
    mean_z = Z_sub.mean(axis=0)
    # Seed 1: farthest point from mean (strictly rotation- & order-invariant up to exact floating ties)
    d2_0 = np.sum((Z_sub - mean_z[None, :]) ** 2, axis=1)
    i1 = int(np.argmax(d2_0))
    if float(d2_0[i1]) <= 1e-12:
        return np.zeros(n, dtype=np.int8)
    # Seed 2: farthest point from Seed 1
    d2_1 = np.sum((Z_sub - Z_sub[i1][None, :]) ** 2, axis=1)
    i2 = int(np.argmax(d2_1))
    if float(d2_1[i2]) <= 1e-12:
        return np.zeros(n, dtype=np.int8)
    c0, c1 = Z_sub[i1].copy(), Z_sub[i2].copy()

    labels = np.zeros(n, dtype=np.int8)
    for _ in range(max_iter):
        # Compare squared distance via dot product: ||z-c1||^2 < ||z-c0||^2
        diff = c1 - c0
        thresh = 0.5 * (float(np.dot(c1, c1)) - float(np.dot(c0, c0)))
        new_lab = (Z_sub @ diff > thresh).astype(np.int8)
        n1 = int(np.sum(new_lab))
        if n1 == 0 or n1 == n:
            return labels
        n_changed = int(np.sum(new_lab != labels))
        labels = new_lab
        c0 = Z_sub[labels == 0].mean(axis=0)
        c1 = Z_sub[labels == 1].mean(axis=0)
        if n_changed <= max(1, int(0.001 * n)):
            break
    return labels


def build_pure_graph_manifold(Z: np.ndarray, donor_idx: np.ndarray, D: int, X: np.ndarray, max_strata: int = 128):
    """Data-driven top-down identifiability-preserving Voronoi manifold partitioning!

    Splits strata recursively along principal local variance ONLY when BOTH children retain full
    donor design identifiability (rank(X[present]) == p and >= p+1 active donors with >= 2 cells
    per active donor on average), stopping automatically from design identifiability rather than
    an arbitrary hard K <= 36 ceiling or fixed 5-step Lloyd budget!
    """
    Z = np.asarray(Z, dtype=np.float64)
    N, r = Z.shape
    p = X.shape[1]

    if N < max(4, 2 * (p + 1)) or r == 0:
        return {
            "strata": np.zeros(N, dtype=np.int64),
            "K_strata": 1,
            "K_coarse_full": None,
            "n_comp": 1,
            "comp_labels": np.zeros(N, dtype=np.int64),
            "k_eff": 1,
        }

    # Streaming centering in float64 without extra full copies for huge N
    mean_z = np.zeros(r, dtype=np.float64)
    blk = 200_000
    for s in range(0, N, blk):
        mean_z += Z[s:min(N, s + blk)].sum(axis=0)
    mean_z /= float(N)

    # Top-down recursive identifiability-preserving splitting:
    # For N > 500k, run exact streaming chunked inertia/2-means on each active stratum (O(N * r * log K)!)
    # For N <= 500k, operate directly on index arrays (zero-copy views).
    # Separate minimum accepted leaf size from further-splitting eligibility so small identifiable
    # rare populations (e.g. ~1% niches with >= 2 cells/donor) are preserved as intact leaves
    # instead of being rejected on the first split and collapsing the manifold to K = 1.
    min_leaf_cells = max(2 * (p + 1), D * 2)
    min_split_cells = max(2 * (p + 1), D * 10, N // 200)

    # Maintain stratum assignments and a priority list of splittable strata sorted by total within-stratum variance
    strata = np.zeros(N, dtype=np.int64)
    K_cur = 1
    splittable = [True]
    # Compute initial inertia of stratum 0
    in0 = 0.0
    for s in range(0, N, blk):
        e = min(N, s + blk)
        dz = Z[s:e] - mean_z[None, :]
        in0 += float(np.sum(dz * dz))
    inertias = [in0]
    centroids = [mean_z.copy()]

    # Build streaming index slices cleanly (for large N <= 50M, argsort or direct mask on chunk)
    while K_cur < max_strata:
        # Pick splittable stratum with highest within-stratum variance
        best_k = -1
        best_in = -1.0
        for k_i in range(K_cur):
            if splittable[k_i] and inertias[k_i] > best_in:
                best_in = inertias[k_i]
                best_k = k_i
        if best_k < 0 or best_in <= 1e-10:
            break

        idx_k = np.where(strata == best_k)[0]
        n_k = len(idx_k)
        if n_k < 2 * min_leaf_cells:
            splittable[best_k] = False
            continue

        # For huge strata (> 400k cells), fit the 2 centroids on deterministic stride-thinned cells then assign ALL n_k cells!
        if n_k > 400_000:
            step_t = max(1, n_k // 200_000)
            Z_fit = Z[idx_k[::step_t]] - mean_z[None, :]
            lab_fit = _split_stratum_deterministic(Z_fit, max_iter=15)
            if int(np.sum(lab_fit)) == 0 or int(np.sum(lab_fit)) == len(lab_fit):
                splittable[best_k] = False
                continue
            c0 = Z_fit[lab_fit == 0].mean(axis=0)
            c1 = Z_fit[lab_fit == 1].mean(axis=0)
            # Converge 2 centroids across ALL n_k cells in streaming blocks (100% cell-order & rotation invariant!)
            lab_k = np.empty(n_k, dtype=np.int8)
            for _ in range(5):
                diff = c1 - c0
                thresh = 0.5 * (float(np.dot(c1, c1)) - float(np.dot(c0, c0)))
                s0 = np.zeros(r, dtype=np.float64); s1 = np.zeros(r, dtype=np.float64)
                n0 = 0; n1 = 0
                for st in range(0, n_k, blk):
                    en = min(n_k, st + blk)
                    zb = Z[idx_k[st:en]] - mean_z[None, :]
                    lb = (zb @ diff > thresh).astype(np.int8)
                    lab_k[st:en] = lb
                    m1 = (lb == 1)
                    c1_n = int(np.sum(m1))
                    n1 += c1_n; n0 += (en - st) - c1_n
                    if c1_n > 0:
                        s1 += zb[m1].sum(axis=0)
                    if c1_n < (en - st):
                        s0 += zb[~m1].sum(axis=0)
                if n0 == 0 or n1 == 0:
                    break
                c0 = s0 / n0; c1 = s1 / n1
        else:
            Z_k = Z[idx_k] - mean_z[None, :]
            lab_k = _split_stratum_deterministic(Z_k, max_iter=15)
            n1 = int(np.sum(lab_k))
            n0 = n_k - n1
            if n0 == 0 or n1 == 0:
                splittable[best_k] = False
                continue
            c0 = Z_k[lab_k == 0].mean(axis=0)
            c1 = Z_k[lab_k == 1].mean(axis=0)

        # Verify BOTH children preserve design identifiability & minimum leaf support!
        if n0 < min_leaf_cells or n1 < min_leaf_cells:
            splittable[best_k] = False
            continue
        # Only accept a sub-min_split_cells leaf when the split isolates a clearly disjoint mode
        # (Ashman's D >= 6.0 along the split axis, i.e. 3x the textbook bimodality threshold of 2.0
        # / >4 sigma separation), preventing noisy fringe peeling on continuous manifolds while
        # preserving isolated rare niches.
        if min(n0, n1) < min_split_cells:
            u_vec = c1 - c0
            u_norm = float(np.linalg.norm(u_vec))
            if u_norm <= 1e-12:
                splittable[best_k] = False
                continue
            u_dir = u_vec / u_norm
            m0 = float(np.dot(c0, u_dir))
            m1 = float(np.dot(c1, u_dir))
            if n_k > 400_000:
                ss0, ss1 = 0.0, 0.0
                for st in range(0, n_k, blk):
                    en = min(n_k, st + blk)
                    proj_b = (Z[idx_k[st:en]] - mean_z[None, :]) @ u_dir
                    lb = lab_k[st:en]
                    m_b1 = (lb == 1)
                    if np.any(~m_b1):
                        ss0 += float(np.sum((proj_b[~m_b1] - m0) ** 2))
                    if np.any(m_b1):
                        ss1 += float(np.sum((proj_b[m_b1] - m1) ** 2))
                v0, v1 = ss0 / float(n0), ss1 / float(n1)
            else:
                proj = Z_k @ u_dir
                v0 = float(np.var(proj[lab_k == 0]))
                v1 = float(np.var(proj[lab_k == 1]))
            ashman_d = float(np.sqrt(2.0) * abs(m1 - m0) / max(np.sqrt(v0 + v1), 1e-12))
            if ashman_d < 6.0:
                splittable[best_k] = False
                continue
        d_k = donor_idx[idx_k]
        dc0 = np.bincount(d_k[lab_k == 0], minlength=D)
        dc1 = np.bincount(d_k[lab_k == 1], minlength=D)
        if not (_is_identifiable_donor_counts(dc0, X) and _is_identifiable_donor_counts(dc1, X)):
            splittable[best_k] = False
            continue

        # Accept split: child 0 keeps best_k, child 1 gets new id K_cur!
        new_id = K_cur
        strata[idx_k[lab_k == 1]] = new_id
        K_cur += 1
        centroids[best_k] = c0
        centroids.append(c1)

        # Exact child inertias
        in_c0, in_c1 = 0.0, 0.0
        for st in range(0, n_k, blk):
            en = min(n_k, st + blk)
            zb = Z[idx_k[st:en]] - mean_z[None, :]
            lb = lab_k[st:en]
            m1 = (lb == 1)
            if np.any(~m1):
                d0 = zb[~m1] - c0[None, :]
                in_c0 += float(np.sum(d0 * d0))
            if np.any(m1):
                d1 = zb[m1] - c1[None, :]
                in_c1 += float(np.sum(d1 * d1))
        inertias[best_k] = in_c0
        inertias.append(in_c1)
        splittable[best_k] = (n0 >= 2 * min_leaf_cells)
        splittable.append(n1 >= 2 * min_leaf_cells)

    K_tot = K_cur
    if K_tot <= 1:
        return {
            "strata": np.zeros(N, dtype=np.int64),
            "K_strata": 1,
            "K_coarse_full": None,
            "n_comp": 1,
            "comp_labels": np.zeros(N, dtype=np.int64),
            "k_eff": 1,
        }

    # Global Voronoi polish until convergence (<0.1% flips, max 8 passes) keeping centroids clean & rotation-invariant
    L_pts = np.vstack(centroids)  # (K_tot, r) in centered coords
    for _ in range(8):
        L_norm2 = np.sum(L_pts ** 2, axis=1)
        sums = np.zeros((K_tot, r), dtype=np.float64)
        cnts = np.zeros(K_tot, dtype=np.int64)
        n_changed = 0
        for s in range(0, N, blk):
            e = min(N, s + blk)
            zb = Z[s:e] - mean_z[None, :]
            st_b = np.argmin(L_norm2[None, :] - 2.0 * (zb @ L_pts.T), axis=1)
            n_changed += int(np.sum(st_b != strata[s:e]))
            strata[s:e] = st_b
            np.add.at(sums, st_b, zb)
            cnts += np.bincount(st_b, minlength=K_tot)
        non_empty = cnts > 0
        L_pts[non_empty] = sums[non_empty] / cnts[non_empty, None]
        if n_changed <= max(1, int(0.001 * N)):
            break

    # Compact out any empty strata cleanly
    non_empty_ids = np.where(np.bincount(strata, minlength=K_tot) > 0)[0]
    if len(non_empty_ids) < K_tot:
        remap = np.full(K_tot, -1, dtype=np.int64)
        remap[non_empty_ids] = np.arange(len(non_empty_ids), dtype=np.int64)
        strata = remap[strata]
        L_pts = L_pts[non_empty_ids]
        K_tot = len(non_empty_ids)

    # Rejoin small leaves (< min_split_cells) that were peeled off from different parent branches
    # of the same rare island and land as mutual nearest neighbors after Voronoi polish,
    # keeping genuinely disjoint rare populations separated (Ashman's D >= 6.0).
    cnt_final = np.bincount(strata, minlength=K_tot)
    while K_tot > 2:
        small = cnt_final < min_split_cells
        if int(np.sum(small)) < 2:
            break
        L_n2 = np.sum(L_pts ** 2, axis=1)
        d2_m = np.maximum(L_n2[:, None] + L_n2[None, :] - 2.0 * (L_pts @ L_pts.T), 0.0)
        np.fill_diagonal(d2_m, np.inf)
        nn = np.argmin(d2_m, axis=1)
        best_pair = None
        best_d2 = np.inf
        for i_s in np.where(small)[0]:
            j_s = int(nn[i_s])
            if j_s > i_s and small[j_s] and int(nn[j_s]) == i_s:
                _u = L_pts[j_s] - L_pts[i_s]
                _u = _u / max(float(np.linalg.norm(_u)), 1e-300)
                _pi = (Z[strata == i_s] - mean_z[None, :]) @ _u
                _pj = (Z[strata == j_s] - mean_z[None, :]) @ _u
                if float(np.sqrt(2.0) * abs(_pj.mean() - _pi.mean()) / max(np.sqrt(float(np.var(_pi)) + float(np.var(_pj))), 1e-12)) >= 6.0:
                    continue
                if float(d2_m[i_s, j_s]) < best_d2:
                    best_d2 = float(d2_m[i_s, j_s])
                    best_pair = (int(i_s), j_s)
        if best_pair is None:
            break
        i_m, j_m = best_pair
        c_tot = cnt_final[i_m] + cnt_final[j_m]
        L_pts[i_m] = (cnt_final[i_m] * L_pts[i_m] + cnt_final[j_m] * L_pts[j_m]) / float(c_tot)
        strata[strata == j_m] = i_m
        keep_m = np.ones(K_tot, dtype=bool)
        keep_m[j_m] = False
        remap_m = np.full(K_tot, -1, dtype=np.int64)
        remap_m[keep_m] = np.arange(K_tot - 1, dtype=np.int64)
        strata = remap_m[strata]
        L_pts = L_pts[keep_m]
        cnt_final = np.bincount(strata, minlength=K_tot - 1)
        K_tot -= 1

    if K_tot <= 1:
        return {
            "strata": np.zeros(N, dtype=np.int64),
            "K_strata": 1,
            "K_coarse_full": None,
            "n_comp": 1,
            "comp_labels": np.zeros(N, dtype=np.int64),
            "k_eff": 1,
        }

    # Sparse symmetric k_lm-NN alpha=1 Laplace-Beltrami operator on the K_tot Voronoi centroids
    L_norm2 = np.sum(L_pts ** 2, axis=1)
    k_lm = min(max(4, int(np.ceil(np.log2(max(K_tot, 4))))), K_tot - 1)
    d2_lm = np.maximum(L_norm2[:, None] + L_norm2[None, :] - 2.0 * (L_pts @ L_pts.T), 0.0)
    d_lm = np.sqrt(d2_lm)
    idx_sort = np.argsort(d_lm, axis=1)
    sig_lm = np.maximum(d_lm[np.arange(K_tot), idx_sort[:, max(k_lm // 2, 1)]], 1e-8)
    K_raw = np.zeros((K_tot, K_tot), dtype=np.float64)
    for ii in range(K_tot):
        nbrs = idx_sort[ii, 1:k_lm + 1]
        K_raw[ii, nbrs] = np.exp(-0.5 * d2_lm[ii, nbrs] / (sig_lm[ii] * sig_lm[nbrs]))
    Kc = 0.5 * (K_raw + K_raw.T)
    Kc[Kc < 1e-3] = 0.0
    np.fill_diagonal(Kc, 1.0)
    q_lm = np.maximum(Kc.sum(axis=1), 1e-12)
    Kc = Kc / np.outer(q_lm, q_lm)

    n_comp, comp_lm = sp.csgraph.connected_components(sp.csr_matrix(Kc), directed=False)
    return {
        "strata": strata,
        "K_strata": K_tot,
        "K_coarse_full": Kc,
        "n_comp": int(n_comp),
        "comp_labels": comp_lm[strata],
        "k_eff": int(k_lm),
    }


def classify_identifiable_strata(L_kd: np.ndarray, X: np.ndarray):
    """Identify micro-strata with full-rank donor design support vs DA-only strata (zero count mutation)."""
    K = L_kd.shape[0]
    p = X.shape[1]
    valid_strata = np.zeros(K, dtype=bool)
    da_only_strata = np.zeros(K, dtype=bool)
    for k in range(K):
        present = L_kd[k] > 0
        n_pres = int(np.sum(present))
        if n_pres == 0:
            continue
        if n_pres <= p or np.linalg.matrix_rank(X[present]) < p:
            da_only_strata[k] = True
        else:
            valid_strata[k] = True
    return valid_strata, da_only_strata


def compute_overlap_reference_measure(L_kd: np.ndarray, valid_strata: np.ndarray) -> np.ndarray:
    """Single continuous harmonic-mean donor-overlap reference measure pi_k across identifiable strata:
      pi_k proportional to 1 / mean_d (1 / (f_{k,d} + eps)), smoothly vanishing when any donor lacks the stratum.
    """
    K, D = L_kd.shape
    L_tot_d = np.maximum(L_kd.sum(axis=0), 1e-12)
    frac_kd = L_kd / L_tot_d[None, :]
    pi_k = np.zeros(K, dtype=np.float64)
    val_idx = np.where(valid_strata)[0]
    if len(val_idx) == 0:
        return pi_k
    # Exact harmonic mean of donor fractions: smoothly vanishes whenever any donor lacks the stratum,
    # keeping full weight on shared-support strata with zero 75%/50% hard cutoffs or 3-tier fallbacks!
    eps = 1e-4 / max(K, 1)
    pi_k[val_idx] = 1.0 / np.mean(1.0 / (np.maximum(frac_kd[val_idx], 0.0) + eps), axis=1)
    s = float(pi_k.sum())
    if s > 1e-12:
        pi_k /= s
    return pi_k


def build_standardized_atom(
    w_k: np.ndarray,
    C_kdg: np.ndarray,
    L_kd: np.ndarray,
    kappa_kd: np.ndarray,
    rho_kd: np.ndarray,
    psi_kg: np.ndarray,
    X: np.ndarray,
    return_phi_cell: bool = False,
):
    """Continuous direct-standardization to reference measure w_k (zero hard 50% donor drop!).
    Donors with partial overlap cov_d in (0, 1] are smoothly reweighted and automatically downweighted
    in Fisher information via exact propagated variance kappa_out / rho_out.

    When ``return_phi_cell=True``, also returns a design-blind plug-in per-donor, per-gene cell-level
    dispersion matrix ``phi_cell_dg`` for stratum-restricted genes whose counts concentrate in a subset
    of strata. Under ``Var(C_kdg) = kappa_kd * mu_kdg + rho_kd * psi_kg * mu_kdg^2`` with pooled stratum
    rates ``lambda_kg``, the quadratic term is ``sum_k (w_eff_k^2 * rho_kd * psi_kg * lambda_kg^2) / lambda_bar^2``
    and any excess linear shot-noise factor ``max(kappa_dg - kappa_out_d, 0)`` is folded in as a bounded
    plug-in term ``min(k_excess / max(mu_est, 1.0), 20.0)`` (exact at ``mu = mu_est``, conservative one-sided
    clamp for low-alpha strata, understated when ``mu_out < 1``; reduces identically to ``rho_out * psi_out``
    in the K=1 / bulk limit).
    """
    K, D, G = C_kdg.shape
    p = X.shape[1]
    supp = np.where(w_k > 1e-12)[0]
    if len(supp) == 0:
        return None
    wk = w_k[supp] / w_k[supp].sum()

    C_out = np.zeros((D, G), dtype=np.float64)
    L_out = np.zeros(D, dtype=np.float64)
    k_num = np.zeros(D, dtype=np.float64)
    r_num = np.zeros(D, dtype=np.float64)
    for d in range(D):
        pres = L_kd[supp, d] > 0
        cov_d = float(np.sum(wk[pres]))
        if cov_d <= 1e-12:
            continue
        L_ref = float(L_kd[supp[pres], d].sum())
        for ii in np.where(pres)[0]:
            k_id = supp[ii]
            # Exact direct-standardization weight; partial coverage cov_d < 1 inflates kappa_out cleanly as 1/cov_d^2
            alpha = (wk[ii] / cov_d) * L_ref / L_kd[k_id, d]
            C_out[d] += alpha * C_kdg[k_id, d]
            L_out[d] += alpha * L_kd[k_id, d]
            k_num[d] += (alpha ** 2) * kappa_kd[k_id, d] * L_kd[k_id, d]
            r_num[d] += (alpha ** 2) * rho_kd[k_id, d] * (L_kd[k_id, d] ** 2)

    active = L_out > 0
    if int(np.sum(active)) <= p or np.linalg.matrix_rank(X[active]) < p:
        return None

    kappa_out = np.where(active, k_num / np.maximum(L_out, 1e-12), 1.0)
    rho_out = np.where(active, r_num / np.maximum(L_out ** 2, 1e-12), 1.0)
    psi_out = np.sum(wk[:, None] * psi_kg[supp], axis=0)
    if not return_phi_cell:
        return C_out, L_out, kappa_out, rho_out, psi_out

    L_supp_tot = np.maximum(L_kd[supp].sum(axis=1), 1e-12)
    lam_sg = C_kdg[supp].sum(axis=1) / L_supp_tot[:, None]
    phi_cell_dg = rho_out[:, None] * psi_out[None, :]
    for d in range(D):
        if not active[d]:
            continue
        pres = L_kd[supp, d] > 0
        cov_d = float(np.sum(wk[pres]))
        if cov_d <= 1e-12:
            continue
        ii_p = np.where(pres)[0]
        k_ids = supp[ii_p]
        w_eff = wk[ii_p] / cov_d
        alpha_p = w_eff * L_out[d] / L_kd[k_ids, d]
        lam_p = lam_sg[ii_p]
        lam_bar = w_eff @ lam_p
        pos_g = lam_bar > 1e-18
        if not np.any(pos_g):
            continue
        lam_pos = lam_p[:, pos_g]
        lb_pos = lam_bar[pos_g]
        w2_r_psi = (w_eff ** 2 * rho_kd[k_ids, d])[:, None] * psi_kg[k_ids][:, pos_g]
        quad_dg = np.sum(w2_r_psi * (lam_pos ** 2), axis=0) / (lb_pos ** 2)
        k_eff_g = np.sum((alpha_p * w_eff * kappa_kd[k_ids, d])[:, None] * lam_pos, axis=0) / lb_pos
        k_excess = np.maximum(k_eff_g - kappa_out[d], 0.0)
        mu_est = np.maximum(L_out[d] * lb_pos, 1.0)
        phi_cell_dg[d, pos_g] = quad_dg + np.minimum(k_excess / mu_est, 20.0)
    return C_out, L_out, kappa_out, rho_out, psi_out, phi_cell_dg


def combine_weighted_simes(p_mg: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Exact PRDS-guaranteed Weighted Simes combination across M tests."""
    M, G = p_mg.shape
    if M == 1:
        return np.clip(p_mg[0].copy(), 0.0, 1.0)
    if weights is None:
        w = np.full(M, 1.0 / M, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.maximum(w.sum(), 1e-12)
    order = np.argsort(p_mg, axis=0)
    p_srt = np.take_along_axis(p_mg, order, axis=0)
    w_cum = np.cumsum(w[order], axis=0)
    return np.clip(np.min(p_srt / np.maximum(w_cum, 1e-12), axis=0), 0.0, 1.0)


def interpolate_cell_isoclines(
    stratum_vals: np.ndarray,
    strata: np.ndarray,
    valid_strata: np.ndarray | None,
    K_coarse: np.ndarray | None = None,
    n_smooth: int = 2,
) -> np.ndarray:
    """Laplace-Beltrami stratum-graph diffusion of per-stratum log2FC fields mapped to cells."""
    vals = np.asarray(stratum_vals, dtype=np.float64)
    K = vals.shape[0]
    val_mask_k = np.ones(K, dtype=np.float64) if valid_strata is None else valid_strata.astype(np.float64)

    if K_coarse is not None:
        Kc_v = K_coarse * val_mask_k[None, :]
        dc = Kc_v.sum(axis=1)
        inv_dc = np.where(dc > 1e-12, 1.0 / np.maximum(dc, 1e-12), 0.0)
        Pc = inv_dc[:, None] * Kc_v
        v = vals * val_mask_k[:, None]
        for _ in range(n_smooth):
            v = Pc @ v
        return v[strata]
    return vals[strata]
