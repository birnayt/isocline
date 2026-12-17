# Isocline

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/isocline/blob/main/paper/ISOCLINE.pdf)


https://github.com/user-attachments/assets/77d42478-b831-4df8-a472-26b8a0edb83d

**Donor-aware continuous single-cell, mixed/blocked, and bulk RNA-seq differential expression with zero tuning knobs.**

https://github.com/user-attachments/assets/f66d1737-4989-424c-a6bb-e3b7a6f87992

Single-cell differential expression typically breaks in two opposite directions: cell-level tests (`Wilcoxon`, `t-test`, `MAST`) treat cells from the same donor as independent observations and produce 20–82% false-positive rates on real donor-shuffled nulls, whereas discrete cluster pseudobulk (`DESeq2`, `edgeR`, `limma-voom`) destroys continuous developmental or activation gradients, misses rare sub-populations, and leaks donor-level cell-composition shifts into gene-level false discoveries.

**Isocline** unifies **bulk RNA-seq**, **paired and repeated-measures mixed-effects cohorts**, **discrete cell-type DE**, and **cluster-free continuous manifold DE** under one donor-level count-physics engine—supporting general multi-covariate design formulas (`~ condition + batch + sex + age`), arbitrary linear contrasts (`L @ beta = 0` and pairwise level tuples), fold-change threshold (`TREAT`) tests, per-gene normalization offsets (`tximport`) and observation quality weights, two-stage compositional-closure alignment, monotone Empirical-Bayes variance and effect-size shrinkage, and out-of-core streaming execution (including disk-backed `.h5ad`, Zarr, and Dask inputs).

---

## Key Capabilities (`v0.2.0`)

- **One unified count-physics equation** across bulk RNA-seq (`N = D`, `kappa = rho = 1`, `psi_cell = 0`), discrete cell-type strata (`strata_key="cell_type"`), and cluster-free continuous manifolds (`basis="auto"` / supplied embeddings).
- **Out-of-core streaming to tens of millions of cells:** Row-chunked native C++17/OpenMP accumulator templated on stored dtypes (`float32`/`float64`/`int32`/`int64` counts, `int32`/`int64` indices) with 2-pass `(K, G)` cell-level dispersion accumulation (never allocating `(K, D, G)` second-moment tensors) and 3-pass streaming exact within-donor Gram PCA (`32 MB` Gram matrix). Supports disk-backed `AnnData(..., backed="r")`, Zarr, and Dask natively.
- **Generalized `block=` paired & repeated-measures modeling:**
  - *Within-block contrasts* (paired, multi-timepoint, or multi-condition per patient) use an exact $O(G \cdot D \cdot p^2)$ block-diagonal Schur-complement Firth QLF solver—matching explicit `+ patient` fixed effects to `< 1e-8` on the complete pair graph (`D <= 32`) while adding direct within-block links above `D = 32` and scaling to **500+ paired patients (`1,000` samples)** in `1.0 GB` RAM instead of putting `D/2` fixed-effect columns into `X`.
  - *Between-block contrasts* with repeated samples per donor (e.g., `~ disease + tissue` with `block="donor"`) automatically run an exchangeable random-intercept mixed model with pooled-ANOVA Empirical-Bayes intra-block correlation moderation, exact WLS sandwich variance inflation, residual-expectation bias correction, and donor-bounded effective degrees of freedom.
- **Full bulk & clinical modeling ergonomics:** Arbitrary linear contrasts (`L @ beta = 0`, DESeq2-style `("group", "C", "B")` tuples, multi-df `q >= 1` F-tests), McCarthy–Smyth `lfc_threshold` (`TREAT`) testing (`q = 1`), per-gene `offset` matrices (e.g., `tximport` length/GC offsets, integrated into both IRLS and the compositional gauge), and scale-invariant observation `weights`.
- **Canonical zero-tuning count physics:**
  - Exact continuous NB expected-deviance moments for all $(\mu, \phi)$ via mode-centered discrete summation (`sd <= 45`) and discrete atom (`k = 0..32`) + split log/linear 32-point Gauss–Legendre tail quadrature (`sd > 45`), bicubic-interpolated in `3.7 ns`/entry (`< 0.1%` error across `mu in [1e-4, 1e6], phi in [1e-6, 10]`, zero discontinuity across `mu = 25`).
  - Complete donor pair graph up to `D <= 32` and logarithmic doubling-stride expander (`spectral gap = 4.0`) above `D = 32` (with explicit within-block links for blocked designs), sparse $O(D)$ Laplacian solve, SQUAREM-accelerated Pairwise-Hodge + multi-df Stage B compositional alignment, and exact $O(G \cdot D)$ gauge-variance contraction.
  - Top-down identifiability-preserving Voronoi manifold partitioning (converged to `<= 0.1%` cell reassignments, `max_strata = 128`) with Gavish–Donoho signal rank (`<= 50` PCs) and a single continuous harmonic-mean donor-overlap reference measure.
  - Continuous chi-square-weighted `Q_90 - Q_50` Empirical-Bayes variance moderation with tie-invariant, strictly monotone log-survival outlier protection, plus tested-gene Benjamini–Hochberg FDR (`padj = NaN` for never-expressed genes) and explicit convergence flags.

---

## Installation

```bash
pip install isocline
```

Prebuilt native C++17/OpenMP wheels are built via `cibuildwheel` (Linux `manylinux_2_28`, macOS `arm64`, Windows). Source installs automatically compile the bundled C++17 engine once into `~/.cache/isocline/` (with a clear `RuntimeWarning` if falling back to the chunked pure-NumPy backend). For optional CUDA acceleration:

```bash
pip install "isocline[gpu]"
```

---

## Quick Start

### 1. Continuous Single-Cell DE (In-Memory or Backed `.h5ad`)

```python
import anndata as ad
import isocline

adata = ad.read_h5ad("atlas.h5ad", backed="r")  # raw UMI counts (backed or in-memory)
res = isocline.de(
    adata,
    donor_key="donor_id",
    formula="~ condition + batch + sex",
    contrast="condition[T.Disease]",
    basis="auto",           # streaming condition-orthogonal within-donor PCA
)

print(res.table.sort_values("pval").head(10))
# Columns: gene, log2fc, log2fc_shrunk, peak_log2fc, se, stat, pval, padj, lfsr,
#          pval_global, pval_smooth, pval_rare, converged

# Memory-safe compact stratum-diffused log2FC fields: (K x genes DataFrame, strata codes)
stratum_fields, strata_codes = res.cell_isoclines(["ISG15", "CXCL10"], compact=True)
```

### 2. Paired, Multi-Timepoint, or Repeated-Measures Designs (`block=`)

```python
# Paired / multi-timepoint within-patient contrast (exact O(G * D * p^2) block-Schur)
res_paired = isocline.bulk(
    counts_df, meta_df,
    formula="~ treatment",
    contrast="treatment[T.treated]",
    block="patient_id",
)

# Between-donor contrast with multiple tissues/replicates per donor (random-intercept mixed model)
res_mixed = isocline.bulk(
    counts_df, meta_df,
    formula="~ disease + tissue",
    contrast=("disease", "Case", "Control"),
    block="donor_id",
)
```

### 3. General Contrasts, `tximport` Offsets, Quality Weights, and `TREAT`

```python
res = isocline.bulk(
    counts_df, meta_df,
    formula="~ group + batch",
    contrast=("group", "C", "B"),  # or numeric contrast vector/matrix L (L @ beta = 0)
    offset=log_length_offset_dg,   # optional (D, G) per-gene offset matrix
    weights=sample_weights_dg,     # optional (D, G) scale-invariant observation weights
    lfc_threshold=0.5,             # optional McCarthy-Smyth TREAT |log2FC| > 0.5 test (q == 1)
)
```

---

## Verified Benchmarks & Flagship Scale (`v0.2.0`)

### A. Flagship Production Scale Proofs (Measured Peak RSS `VmHWM` & Wall Time)

| Benchmark | Scale | `Isocline v0.1.1` | **`Isocline v0.2.0`** | Speedup / RAM Reduction |
|---|---|---:|---:|---:|
| **50M-cell streaming kernels** (repeated 100k CSR template, `40` nnz/cell: accumulator + 3-pass PCA at `K=36`; `~15.8 GB` at `K=128`) | `50M × 30k × 500d` | `8,400 GB` (OOM) | **`5.43 GB` Peak RSS** (`16.1 s` accum) | **`1,548×` lower RAM** |
| **10M cells end-to-end `de()`, default `basis="auto"`** (`400M` nnz, `12` donors) | `10M × 2k × 12d` | `480+ GB` (OOM) | **`5.02 GB` Peak RSS** (`3.00%` null FPR) | **`96×` lower RAM** |
| **500 paired patients (`D=1,000`)** via `block="patient"` | `1,000 × 5,000` | `60 GB` `Finv` (OOM) | **`1.00 GB` Peak RSS, `59.2 s`** (`5.36%` null FPR, `0` FDR) | **Unrunnable → `1.0 GB`** |
| **Covariate back-transform** (`p=50` / `p=101` × `30k` genes) | `30k × p²` | `4.3 min` / `91 min` | **`0.67 s` / `8.30 s`** | **`388×` / `658×` faster** |
| **Gauge-variance contraction** (`D=500` / `D=5,000` × `30k` genes) | `30k × D` | `14 s` / `20 min` | **`0.25 s` / `2.41 s`** | **`57×` / `500×` faster** |
| **Donor pair graph spectral gap** (`D=500` / `D=5,000`) | Expander graph | `0.171` / `0.0017` | **`4.000` / `4.000`** | **`2,350×` stronger** |

### B. Real Clinical Donor-Shuffled Nulls, Adversarial Stress & Ground-Truth Recovery (`v0.2.0`)

| Cohort / Benchmark | Scale | `Isocline v0.1.1` | **`Isocline v0.2.0`** | Incumbents (`edgeR` / `MAST`) |
|---|---|---:|---:|---:|
| **Myocarditis Heart** (42 donors, unintegrated) | `205,596 × 23,573` | `8.37%` (`142` FDR) | **`3.43%` (`47` FDR)** | `27.06%` (`1,081`) / `81.56%` (`19,049`) |
| **Smillie 2019 UC** (30 donors, unintegrated) | `235,229 × 17,388` | `5.35%` (`44` FDR) | **`3.88%` (`76` FDR)** | `3.20%` (`0`) / `80.26%` (`13,749`) |
| **Kang 2018 PBMC `ctrl`** (`4 vs 4` null) | `12,315 × 11,077` | `3.07%` | **`2.71%`** | `5.84%` / `23.53%` |
| **Composition-only gradient null** (21 seeds, `basis="auto"`) | `3,600 × 600` (`6v6`) | med `2/60` (`[0,53]`) | **med `0.0/60` (`[0,60]`)** | — |
| **Pure-DA + Zero-DE trajectory** (`basis="auto"`, 6 seeds) | `18,000 × 1,500` (`6v6`) | `0–2` FDR | **`[0,1,0,0,0,0]` FDR** (`5.5–13.3%` grad FPR) | `385` FDR (`71.7%`) |
| **Opposing Gradient / Rare 1% Niche** (default **`basis="auto"`**) | `10,000 × 1,500` | `83.3% / 0.0%` | **`98.3% / 85.0%`** | `0.0% / 0.0%` (`edgeR`/`limma`) |
| **Opposing Gradient / Rare 1% Niche** (supplied `basis="X_pca"`) | `10,000 × 1,500` | `98.3% / 98.3%` | **`98.3% / 95.0%`** | `0.0% / 0.0%` |
| **Compositional 10× Storm** (`3 vs 3`, co-expressed) | Bulk `6 × 2,000` | `+0.029` / `0.934` | **`+0.028` / `0.935` AUPRC** | `-0.209` / `0.833` (`edgeR`) |
| **Heavy-Tailed `$t_3$` ZINB Null** (`3 vs 3`) | `3,000 × 2,000` | `1.85%` (`0` FDR) | **`2.00%` (`0` FDR)** | — |
| **GSE52778 Paired `airway`** (`block="donor"` == `~ donor + dex`, `max\|dp\|=7.3e-9`) | `8 × 22,000` | all `8/8` top `223` | **all `8/8` top `251` (`4,766` sig, `ZBTB16 #1`)** | — |
| **Reyfman `GSE122960` IPF** (`basis="auto"`, 16 donors) | `79,242 × 20k` | `10/10` signs (`FABP4 -0.06`) | **`10/10` signs (`FABP4 -0.80`, `SPP1 +1.87`, `CHI3L1 +2.30`)** | — |
| **Kang 2018 IFN-β** (`block="replicate"`, `X_pca`) | `24,673 × 10k` | `12/12` ISGs | **`12/12` ISGs (`12.4 s`, `fixed_schur`)** | — |
| **Haber 2017 Intestinal** (`Salmonella` vs `Control`) | `5,010 × 11,907` | `531` (`66` local-only) | **`373` (`55` local-only)** | `325` (`edgeR` PB) |
| **GSE152075 SARS-CoV-2 Bulk** (484 donors) | `484 × 26,133` | `25.9 s`, `10/10` ISGs | **`32.7 s`, `10/10` ISGs** | `47.5 s` (`edgeR`) |

![Null Calibration and Compositional Closure](figures/fig1_calibration_and_closure.png)
![Continuous Isoclines and Real Biology](figures/fig2_continuous_isoclines_and_biology.png)
![Blind Held-Out Cohorts and Scaling](figures/fig3_blind_heldout_and_scaling.png)

---

## Constants Audit

Isocline exposes zero statistical tuning knobs in its public API. Key surviving internal numerical safeguards, discretization controls, and architectural constants are listed openly below:

- **Numerical & solver guards:** `eta in [-25, 25]`, leverage `h in [0, 0.999]`, `df_eff >= 0.5`, IRLS `max_iter = 25` (with explicit `converged` column), SQUAREM pairwise EM `max_cycles = 20` (`tol = 1e-10`, step damping `<= 1.0`, `alpha in [-10, -1]`), `121 × 81` Catmull–Rom table (`log10(mu) in [-6, 6]`, `log10(phi) in [-6, 2]`) over exact NB discrete summation (`sd <= 45`) and discrete atom (`k = 0..32`) + split log/linear 32-point Gauss–Legendre tail quadrature (`y_left = max(32.5, y_mid - 8*sd)`), non-integer forensic check stride `64` (`> 5%` warning threshold).
- **Graph, manifold & embedding:** Complete donor pair graph for `Da <= 32`, logarithmic doubling-stride expander above `Da = 32` (plus same-block links for blocks of size `2..16`); streaming top-`2,000` raw `log1p(CP10K)` variable genes (`chunk_size = 100,000` / `25,000`); Gavish–Donoho (2014) unknown-noise median singular-value truncation capped at `max_comps = 50`; top-down identifiability-preserving Voronoi splitting (`min_leaf_cells = max(2*(p+1), 2*D)` accepted when Ashman's `D >= 6.0` with Ashman's `D < 6.0`-gated mutual-nearest-neighbor rejoin of split small leaves, `min_split_cells = max(2*(p+1), 10*D, N//200)`, compute cap `max_strata = 128`, converged at `<= 0.1%` cell reassignments, max `15` / `8` passes); continuous harmonic-mean donor-overlap reference measure (`eps = 1e-4 / K`); up to `6` smooth eigenmodes with `lambda < 0.95`.
- **Empirical Bayes, random-intercept & shrinkage:** `psi_cell` clip `500.0`; plug-in `phi_cell_dg` linear shot-noise excess cap `20.0` (floor `mu_est >= 1.0`); `[0.10, 0.90]` Winsorized bin means in dispersion trends (shared by paired `tau2_e`); continuous chi-square-weighted `Q_90 - Q_50` prior-df estimation (`w_inf = df_info_frac * mu^2 / (mu^2 + 25)`, `d0_global in [0.5, 100]`, lower tail bisection bound `0.1 -> 0.0`); random-intercept ANOVA ICC (`5%`-trimmed pooled mean, `rho in [0, 0.95]`, EB shrinkage weight `df_between / (df_between + 20)`, `s2_bias_corr` floor `0.2`, exact trace df decomposition `p_between = tr(H P_B)` with smooth donor-bounded lower-bound weight `w_within_df = ((1-rho)/(1+(m0-1)*rho))^2`); `98%` upper Winsorization on donor kurtosis (`kappa4 in [0, 20]`, `geff_ratio >= 1e-4`); asymmetric unimodal Student-`t` ASH grid (`sqrt(2)` spacing, `6..32` components, `+1` null pseudo-count); `8`-component asymmetric spike-and-slab variances `4^0..4^7` (`pi0 in [0.05, 0.999]`, `se_cut = q75` Stage B init).

---

## Honest Limitations

1. **Random-intercept mixed model scope:** The exchangeable random-intercept model assumes equal within-block correlation across replicates of the same donor (`block="donor"`), matching `limma::duplicateCorrelation`, rather than arbitrary nested random slopes `(1 + time | donor)`. Across balanced, unbalanced, and continuous-covariate multi-replicate nulls (`3v3 × 10` through `10v10` unbalanced, 20 seeds each), null FPR averages `4.4%–6.5%` (BH false discoveries at the nominal 5% rate, matching donor-summed pseudobulk) with unbiased null fold changes (`mean |median log2FC| <= 0.011`); power matches donor-summed pseudobulk at moderate correlation (`ICC <= 0.4`) and trades modest power at very high `ICC = 0.8` while retaining within-donor covariate adjustment. In `isocline.de()`, smooth spectral modes are skipped when `block=` is active and do not use sample `weights=`.
2. **Tail behavior on steep composition-only trajectories:** Across 21 seeds of the steep composition-only gradient null (`N(-0.8, 0.5)` vs `N(+0.8, 0.5)`), median false discoveries dropped to `0.0 / 60`, though extreme outlier seeds (2 of 21) where auto-PCA aligns poorly with the gradient can leak up to `60/60` calls (providing an integrated embedding removes this).
3. **Unintegrated clinical biopsy false calls:** While `v0.2.0` reduced unintegrated clinical biopsy null FPR strictly below nominal 5% (`Smillie 3.88%`, `Myocarditis 3.43%`), 47–76 genes still reach `padj < 0.05` on unintegrated biopsy cohorts due to patient-specific tissue sampling heterogeneity (vs 1,081 for `edgeR` on Myocarditis and 13,749–19,049 for `MAST`).
4. **50M-cell streaming scope:** The `5.43 GB` (`K=36`) and `15.8 GB` (`K=128`) 50M-cell measurements profile the streaming accumulator and 3-pass PCA kernels on a repeating 100k CSR template; end-to-end `isocline.de()` was run live up to `10M` cells (`5.02 GB` peak RSS). 3-pass Python/SciPy streaming PCA takes ~12 min at 50M cells on CPU (passing a precomputed embedding skips PCA completely).
5. **CUDA backend scope:** The optional `backend="cuda"` path currently accelerates only the standard Firth IRLS kernel (`solve_firth_qlf`); on CPU machines with OpenMP, `backend="cpp"` (the default) is typically faster end-to-end.
6. **Extreme single-sample bulk bursts:** Extreme 1-donor 100× spike-burst nulls reach `~9%` raw `p < 0.05` (`0` BH discoveries).
7. **Figures:** Figures 1–3 show the v0.1.1 provenance plots (`v0.2.0` upgrades are tabulated directly above; relative figure links render on GitHub and may not render inline on PyPI).

---

## Citation

If you use Isocline in published work, please cite `CITATION.cff` or:

> Tarashansky, A. (2026). *Isocline: Donor-aware continuous single-cell and bulk differential expression with zero tuning knobs.* MIT License. `https://github.com/openevidence/isocline`

---

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
