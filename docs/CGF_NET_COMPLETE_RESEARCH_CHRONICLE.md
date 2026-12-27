# Face Studio — Complete Counterfactual Geometric Fusion Research Chronicle (`B0` → `E1–E9` → `CGF-Net v1–v9`)

**Last updated:** 2026-12-26  
**Repository:** `d:\chom\face-studio` (branch `research` → pushed to `origin/research/accuracy-noncommercial`, latest commit `a555a7f`)  
**Hardware:** NVIDIA GeForce RTX 5050 Laptop GPU (`8 GB` VRAM; peak training VRAM across all CGF generations: `145–462 MB`), `PyTorch 2.11.0+cu128`, browser runtime zero-dependency TypeScript (`src/research/cgfNet.ts`).

> This document is the single complete, chronological, and factual record of every hypothesis, dataset, equation, architectural iteration, positive result, **negative/rejected attempt**, benchmark comparison, and code artifact in the Face Studio Counterfactual Geometric Fusion research program. Every number below is copied directly from verified evaluation outputs on disk.

---

## Table of Contents

1. [Project Mission, Problem Formulation & Hard Engineering Invariants](#1-project-mission-problem-formulation--hard-engineering-invariants)
2. [Datasets, Splits & Evaluation Metrics](#2-datasets-splits--evaluation-metrics)
3. [Origin: Original `B0` Face Studio Baseline](#3-origin-original-b0-face-studio-baseline)
4. [Phase 0 — Counterfactual Hypothesis & 8-Region Oracle Gate](#4-phase-0--counterfactual-hypothesis--8-region-oracle-gate)
5. [First Neural Attempt: `E1–E9` Coordinate-Blind Residual GNN & Root-Cause Failure](#5-first-neural-attempt-e1e9-coordinate-blind-residual-gnn--root-cause-failure)
6. [Architectural Breakthrough: `CGF-Net v1` & `CGF-Net v2`](#6-architectural-breakthrough-cgf-net-v1--cgf-net-v2)
7. [Domain Decoupling & Differential Geometry: `CGF-Net v3`, `v4`, `v5` & `v5.1`](#7-domain-decoupling--differential-geometry-cgf-net-v3-v4-v5--v51)
8. [External SOTA Leaderboard & Test-Time Ray-Nullspace Safety: `CGF-Net v6`](#8-external-sota-leaderboard--test-time-ray-nullspace-safety-cgf-net-v6)
9. [RGB Pixel-to-Geometry Exploration & Appearance Overfitting: `CGF-Net v7`](#9-rgb-pixel-to-geometry-exploration--appearance-overfitting-cgf-net-v7)
10. [Anti-Overfit Blind Vault & Out-of-the-Box Physics: `CGF-Net v8` & `CGF-Net v9`](#10-anti-overfit-blind-vault--out-of-the-box-physics-cgf-net-v8--cgf-net-v9)
11. [Complete Catalog of Rejected & Falsified Ideas (Negative Results)](#11-complete-catalog-of-rejected--falsified-ideas-negative-results)
12. [Master Comparison Tables & Codebase Artifact Index](#12-master-comparison-tables--codebase-artifact-index)

---

## 1. Project Mission, Problem Formulation & Hard Engineering Invariants

**Goal:** Reconstruct an anatomically accurate, topology-valid, metric 468-vertex 3D facial mesh and clinical morphometric measurements (especially **alar width / inner canthal distance ratio**, **alar width**, and **nasal tip projection**) from **exactly 5 uncalibrated RGB photographs** of a person—with zero camera extrinsics, zero camera IDs, zero depth sensors, and real-time browser deployment.

**Core Scientific Hypothesis:**
> *A photograph can improve the reconstruction of one facial region while simultaneously making another region less accurate.*  
> Instead of weighting views solely by landmark detector confidence, visibility, or unconstrained attention, we supervise view importance using the **actual change in 3D reconstruction error caused by adding or omitting an individual photograph**, defined region-by-region:
> $$U(v_i, r \mid C_{-i}) = E_r\big(F(C_{-i}), G\big) - E_r\big(F(C_{-i} \cup \{v_i\}), G\big)$$
> Positive utility means view $v_i$ **improves** region $r$; negative utility means view $v_i$ **corrupts** region $r$.

**Hard Invariants Enforced Across Every Experiment:**
1. **5 uncalibrated views at inference:** No extrinsics, no camera IDs, no depth sensor, no extra candidate pool.
2. **Strict subject-disjoint splits:** 5-fold `GroupKFold` (`3×5` nested `GroupKFold` in `v8`) on `RDF-232`; locked `RDF-11` validation; **zero** leakage of validation or external cohorts into training, PCA bases, scalers, `b_reg`, conformal quantiles, or barycentric readouts.
3. **Excluded dataset:** Texas 3DFRD is permanently excluded and never used or referenced.
4. **Exact `0` triangle orientation flips:** Asserted across every mesh in every split, seed, cohort, and corruption stress test (`v3–v9`).
5. **Strict metric separation:** Always report **direct-scan `refRatio` MAPE**, **detached `baryRef` / `pnCurvedRef` MAPE** (`0.000 mm` 468-vertex surface penalty), and **mapped-468 `tgtRatio` MAPE** separately—never mix them in a single column.
6. **Hardware & browser deployment budgets:** Peak CUDA VRAM `< 2.5 GB` (actual `145–462 MB`); zero-dependency browser TypeScript export `< 10 MB` (actual `7.41–7.48 MB` for `v5–v9`) and `< 90 ms` inference runtime.
7. **Default production isolation:** `src/reconstruct/reconstruct.ts` remains untouched; all research engines live inside `src/research/cgfNet.ts`.

---

## 2. Datasets, Splits & Evaluation Metrics

| Dataset / Cohort | Independent Identities / Scans | Views at Inference | Ground Truth Target | Role |
|---|---:|---:|---|---|
| **RealDenseFace-Ava256 (`RDF-232`)** | `232` subjects (`14,580` config pool) | `5` (yaw spread `83.8°`, `N_eff=4.93`) | Mapped-468 FLAME mesh + **5,023-vertex (`9,976`-face) continuous registered FLAME scan** | Primary train / 5-fold CV |
| **RealDenseFace-Ava256 (`RDF-11`)** | `11` subjects | `5` | Mapped-468 + 5,023-vertex scan + direct `refRatio` | Locked validation + corruption stress |
| **AST-Face** | `96` subjects (`97` for MICA audit) | `5` (yaw spread `111.6°`, `N_eff=4.95`) | Canonical `registered.f32` (468-vtx, same frame as `fused_arc.f32`) | Frozen zero-shot external (LM-only) |
| **iBUG 3dMDLab** | `4` people (**`8` physical LSFM 3D scans**) | `2` (yaw spread `2.2°`, `N_eff=2.00`) | Direct physical 3D scan (`8,000`-pt nasal Chamfer `%IWD`) + `ratio` | Frozen zero-shot external (rank-deficient 2-view!) |
| **Multiface** | `8` subjects (`holdout`, `expansion`, `fresh-v1`, `fresh-v2`) | `5` (yaw spread `103.3°`, `N_eff=4.93`) | Input-exclusive triangulated landmark `refRatio` | Frozen zero-shot external |
| **Pan Shot** | `15` casual handheld phone captures | `5` (mixed focal / close-range) | Direct `referenceRatio` | Frozen zero-shot external (real phone domain shift) |

**8-Region Anatomical Partition of the 468-Vertex MediaPipe Mesh:**  
`forehead` (`50`), `left_eye` (`43`), `right_eye` (`43`), `nose` (`87`), `left_cheek` (`49`), `right_cheek` (`49`), `mouth` (`104`), `jaw_chin` (`43`).

**Key Discovery — The Direct-Scan vs. Mapped-468 Secant Ratio Gap:**  
On `RDF-232`, `B0` scores `12.121%` direct-scan `refRatio` MAPE vs. `5.457%` mapped-468 `tgtRatio` MAPE (and `14.950%` vs. `7.176%` on `RDF-11`). Flat planar triangles cut *secant chords inside* the convex curved alar flare and medial canthus, creating an intrinsic geometric target gap before any model error.

---

## 3. Origin: Original `B0` Face Studio Baseline

The original **Face Studio (`B0`)** pipeline runs isotropic similarity Procrustes alignment on multi-view MediaPipe 468 landmarks followed by fixed scalar depth damping (`λ ≈ 0.25`).

- **`RDF-232` 5-fold CV Whole-Face RMSE:** `10.546 mm` (Nose: `4.413 mm`, Jaw/Chin: **`19.951 mm`**, Mouth: `13.493 mm`, Forehead: `10.987 mm`, Right Cheek: `8.598 mm`, Left Cheek: `7.680 mm`, Left Eye: `3.352 mm`, Right Eye: `2.196 mm`)
- **`RDF-232` Ratios & Slopes:** `refRatio 12.121%`, `tgtRatio 5.457%`, `tipProjSlope 0.497`, `alarSlope 0.694`
- **`RDF-11` Locked Val:** `10.937 mm` whole, `4.701 mm` nose, `refRatio 14.950%`, `tgtRatio 7.176%`
- **External Zero-Shot:** `AST-Face 3.326 / 1.949 mm`, `3dMDLab 6.824% / 6.906 %IWD`, `Multiface 12.516% / 11.931% bary`, `Pan Shot 14.503%`
- **31-View Smooth `B0` Studio Oracle Ceiling:** Even given 31 synchronized views, `B0` stalled at **`9.987 mm`**.

---

## 4. Phase 0 — Counterfactual Hypothesis & 8-Region Oracle Gate

Source: [COUNTERFACTUAL_E1_E9_EXPERIMENT_RESULTS.md](file:///d:/chom/face-studio/docs/COUNTERFACTUAL_E1_E9_EXPERIMENT_RESULTS.md) (`research-data/counterfactual-8region-oracle.json`).

Before building any neural network, we tested whether the hypothesis was even true using a ground-truth-informed regional oracle (choosing the best available 5-photo / 4-photo reconstruction per region):

| Split | `differentRegionPick` | `B0` Whole (`mm`) | Unconstrained 8-Reg Oracle (`mm`) | Topology-Valid Blended Oracle (`mm`) | `B0` Nose → Unconst. Nose (`mm`) |
|---|---:|---:|---:|---:|---:|
| **Train (`n=232`)** | **`100.0%`** | `10.546` | **`8.895`** (`−1.651`) | **`9.987`** (`−0.559`, `0` flips) | `4.413 → 3.779` |
| **Val (`n=11`)** | **`100.0%`** | `10.937` | **`8.895`** (`−2.042`) | **`10.388`** (`−0.550`, `0` flips) | `4.701 → 3.817` |

**Result:** **DECISIVELY PASSED.** In **100%** of both train and validation identities, different facial regions preferred different photographs.

---

## 5. First Neural Attempt: `E1–E9` Coordinate-Blind Residual GNN & Root-Cause Failure

Source: [COUNTERFACTUAL_E1_E9_EXPERIMENT_RESULTS.md](file:///d:/chom/face-studio/docs/COUNTERFACTUAL_E1_E9_EXPERIMENT_RESULTS.md).

We built `CounterfactualViewFusionNet` (`embed_dim=32`, `graph_hidden=48`, 18 detector-only features, `AdamW`, 28 epochs) and ran 9 controlled ablations on `RDF-232` 5-fold CV (all `0` flips):

| ID | Variant | Whole RMSE (`mm`) | Nose RMSE (`mm`) | Mean 8-Reg (`mm`) | `refRatio` MAPE | `tgtRatio` MAPE | Utility Spearman | Utility PairAcc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **B0** | Baseline Face Studio | `10.546` | `4.413` | `8.834` | `12.121%` | `5.457%` | — | — |
| **E1** | Uniform fusion (`1/5`) | `9.720` | `4.098` | `8.184` | `11.066%` | `5.129%` | `0.002` | `51.4%` |
| **E2** | Visibility-based fusion | `9.682` | `4.086` | `8.154` | **`11.017%`** | `5.087%` | `0.002` | `51.1%` |
| **E3** | Standard learned attention | `9.636` | `4.065` | `8.120` | `11.073%` | `5.157%` | `0.023` | `51.2%` |
| **E4** | View-omission instability | `9.736` | `4.094` | `8.198` | `11.074%` | **`5.061%`** | `−0.008` | `49.7%` |
| **E5** | Whole-face utility sup. | `9.778` | `4.134` | `8.231` | `11.191%` | `5.108%` | `0.200` | `59.5%` |
| **E6** | Regional utility sup. | `9.696` | `4.097` | `8.166` | `11.115%` | `5.111%` | `0.441` | `69.0%` |
| **E7** | Regional utility + ranking | `9.706` | `4.096` | `8.172` | `11.119%` | `5.130%` | **`0.448`** | **`69.3%`** |
| **E8** | Complete (`E7` + anat. loss) | **`9.513`** | **`4.033`** | **`8.034`** | `11.547%` | `5.179%` | `0.430` | `68.9%` |
| **E9** | Shuffled utility labels | `9.747` | `4.114` | `8.207` | `11.081%` | `5.062%` | `−0.037` | `47.1%` |

**Per-region utility predictability (`E7`, OOF `n=232`):** `mouth 0.740 / 82.7%`, `jaw_chin 0.681 / 78.6%`, `nose 0.486 / 70.1%`, `left_cheek 0.464 / 69.3%`, `left_eye 0.442 / 67.0%`, `right_cheek 0.281 / 64.4%`, `forehead 0.252 / 62.1%`, `right_eye 0.240 / 60.5%`.

**Critical Paradox Discovered:** `E7` learned signed regional utility strongly (`r_s = 0.448` vs. `0.023` for `E3` and `−0.037` for shuffled `E9`), **yet `E7 − E3 = +0.070 mm` (`95% CI [−0.018, +0.160]`)!** Every model `E1–E9` collapsed into a narrow `0.11 mm` band (`9.636–9.747 mm`).

**Four-Mechanism Root-Cause Diagnosis:**
1. **Coordinate-Blind Latent Pooling:** Utility weights were applied to 32-D scalar metadata embeddings *after* `B0` had already averaged away per-view 3D coordinates—so the GNN only learned a view-agnostic bias offset (`~0.83 mm` in `E1` and `E9` alike).
2. **Softmax Positivity vs. Signed Rejection:** $\sum_i w_{i,r}=1, w_{i,r}>0$ cannot zero out destructive views ($U < 0$) or revert to the 4-view leave-one-out mesh $M_{-i}$.
3. **Anisotropic Subspace Collapse in `B0`:** Oblique views encode canonical face depth (`Z`) inside their high-precision 2D image plane, but isotropic Procrustes + scalar depth damping lets frontal views crush depth relief.
4. **Global Flip-Guard Censorship:** A single sub-millimeter sliver triangle (eyelid/lip/nostril slit) triggered global scaling down to **`6.7%–11.0%`** displacement retention across all 468 vertices!

---

## 6. Architectural Breakthrough: `CGF-Net v1` & `CGF-Net v2`

Sources: [CGF_NET_EXPERIMENTAL_RESULTS.md](file:///d:/chom/face-studio/docs/CGF_NET_EXPERIMENTAL_RESULTS.md), [CGF_NET_V2_RESULTS.md](file:///d:/chom/face-studio/docs/CGF_NET_V2_RESULTS.md).

```mermaid
flowchart TD
    V[5 Uncalibrated RGB Views] --> U[CounterfactualUtilityEncoder<br/>Context-conditioned 4-view pooling]
    V --> LTS[LtsBest3of5GateV9<br/>Exact C(5,3)=10 core, 40% breakdown]
    U --> S1A[Stage 1A: Exact LOO Coalition Bank<br/>M_full + 5 M_-i meshes]
    LTS --> S1A
    S1A --> S1B[Stage 1B: 3-Axis Anisotropic Ray-WLS<br/>Binormal b + grazing t + ray d + Poisson]
    S1B --> S2[Stage 2: Domain-Decoupled Zero-Mean Refiner<br/>K=40 PCA + Harmonic H_sr + 3-Head Ensemble]
    S2 --> G[TestTimeRayNullspaceGateV8<br/>Observed 2D subspace vs Nullspace conformal]
    G --> TG[Iterative Local 1-Ring Jacobian Guard<br/>Exact 0 triangle flips, >96% retention]
    TG --> M[468-vtx Mesh + PI90 Uncertainty]
    TG --> PN[PN-Curved / Barycentric Readout<br/>0.000 mm surface cost]
    TG --> CAL[GCV Ridge Clinical Calibrator<br/>0.728 tip / 0.943 alar slopes]
```

### 6.1 `CGF-Net v1` (First Geometric Utility Injection)
Moved predicted utility $\hat{u}_{i,r}$ **directly into 3D multi-view geometry**:
- **Stage 1A — Exact Leave-One-Out Coalition Mesh Bank:** Monotonic 2-parameter gate per region shifting weight from $M_{\text{full}}$ onto $M_{-i}$ whenever $\hat{u}_{i,r} < -\theta_r$.
- **Stage 1B — Differentiable Anisotropic $3\times 3$ Ray-WLS:** Weights $(I_3 - \hat{d}_i\hat{d}_i^T)$ with full tangent precision $w_{i,k}^{\text{tan}}$ and $(\hat{d}_i\hat{d}_i^T)$ with learned ray trust $\lambda_r \in [0.02, 0.25]$, followed by screened-Poisson smoothing $(I + \eta L_{\text{cot}})^{-1}$.
- **Stage 2 — Topology-Safe PCA + Biharmonic Residual + Local Guard:** Fold-fitted $K=40$ PCA basis + Jacobian log-barrier + localized 1-ring `local_jacobian_topology_guard` (**`98.1%` retention, `0` flips!**).

| `v1` Milestone (`RDF-232` CV) | Whole (`mm`) | Nose (`mm`) | `refRatio` | `baryRef` | `tgtRatio` | Retention | Flips |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S1_E9_Shuffled` (Stage 1 only) | `10.406` | `4.238` | `11.999%` | — | `5.383%` | `0.998` | `0` |
| `S1_E7_CGF` (Stage 1 only) | **`9.829`** | **`4.130`** | **`11.346%`** | `11.219%` | **`5.115%`** | `0.995` | `0` |
| `CGF-Full-GlobalGuard` (old guard) | `9.297` | `3.950` | `11.279%` | `11.068%` | `4.991%` | `0.210` | `0` |
| `CGF-E3-Control` (no utility sup.) | `5.957` | `2.571` | `8.977%` | `8.586%` | `4.996%` | `0.974` | `0` |
| **`CGF-v1-Full`** | **`5.590`** | **`2.525`** | `9.029%` | **`8.500%`** | **`4.647%`** | **`0.981`** | **`0`** |

- **`CGF-v1-Full − B0`:** **`−4.956 mm`** (`232/232` improved!). **`CGF-v1-Full − E3`:** **`−0.367 mm`** (`[−0.462, −0.273]`).
- **Externals:** `Multiface 11.610% (10.442% bary)`, `3dMDLab 5.819% / 6.793 %IWD`, `RDF-11 k=2: 5.908 mm` (`4.4×` more robust than `E3`).

### 6.2 `CGF-Net v2` (Joint Stage-1 Unfreeze, CCC Loss & First TS Port)
- **Win — Jointly unfreezing `enc` in Stage 1 (`CGF-v2-Stage1`):** Dropped Stage-1 RMSE **`9.829 → 9.197 mm` (`−0.632 mm` CV)** while preserving utility `r_s = 0.442` and beating `B0` zero-shot on **`AST-Face (3.132 / 1.879 mm)`** and **`Pan Shot (14.497%)`**!
- **Regression — `0.06 × CCC` Slope Loss + Trained `log_gamma_ood`:** Cut clean `c_conf` down to `0.515`, caused `4` CV flips, and blew up external surfaces (`AST-Face 8.615 mm`, `3dMDLab 9.443 %IWD`, `Pan Shot 16.754%`), despite hitting `9.610%` barycentric on `Multiface`.
- **Browser TypeScript Milestone:** First zero-dependency `runCgfNetV2` port in `src/research/cgfNet.ts`.

---

## 7. Domain Decoupling & Differential Geometry: `CGF-Net v3`, `v4`, `v5` & `v5.1`

Sources: [CGF_NET_V3_RESULTS.md](file:///d:/chom/face-studio/docs/CGF_NET_V3_RESULTS.md), [V4_RESEARCH_JOURNAL.md](file:///d:/chom/face-studio/research/V4_RESEARCH_JOURNAL.md), [V5_TOURNAMENT_JOURNAL.md](file:///d:/chom/face-studio/research/V5_TOURNAMENT_JOURNAL.md), [cgf_v5_1_paper_lock.md](file:///d:/chom/face-studio/artifacts/cgf_v5_1_paper_lock.md).

### 7.1 `CGF-Net v3` (Stereo-Conditioned Stage 1B + Zero-Mean `b_reg` Split + PCGrad)
- Replaced static $\mu_r$ with $\mu_k = \mu_{r,0}\exp(-\tau_r\lambda_{\min,k})$ using Viète's closed-form 3×3 min eigenvalue; decomposed training-only mean registration offset $\mathbf{b}_{\text{reg}} = \mathbf{b}_\perp + \mathbf{b}_\parallel$; removed unstable CCC loss; fixed iterative `while`-loop topology guard (**exact `0` flips everywhere**); fixed post-hoc conformal OOD gate (`c_conf = 0.994` clean, `0.232` at `k=2`).
- **Results:** `RDF-232` CV **`5.913 / 2.281 mm`** (nose `−0.152 mm` vs `E3`, CI `[−0.232, −0.072]`); cured `v2`'s `AST-Face` blow-up (**`8.615 → 3.523 mm` whole, `1.839 mm` nose all-time best!**); `3dMDLab` nasal surface **`6.747 %IWD`** (all-time best!).

### 7.2 `CGF-Net v4` (Empirical Theorems + Rayleigh-Wiener Stereo + Fiber-Bundle Split)
**Phase 0 Empirical Verification of `v3` Bottlenecks:**
- **T1 (Isotropic Attenuation):** Trace-normalizing $P_k^{\text{tan}}$ raised nasal-tip observability **`8.65×`** (`0.027 → 0.233`), raising implied Wiener depth weight from **`4.77% → 66.70%` (`14×`)**.
- **T2 (Sheet-Sliding):** **`32.63%`** of `v3`'s 40 PCA modes (and `34.65%` `RDF` / `35.65%` `AST-Face` residual energy) was pure unphysical interior-sheet FLAME tangent sliding.
- **T3 (PCGrad):** PCGrad only fired `0.65%` of the time on full 1404-D gradients because the 5-D measurement gradient (`cos = +0.597`) was drowned by 1399 orthogonal DOFs.

**Key `v4` Results (`peak VRAM 242.3 MB`, `0` flips):**
- Trace-normalized Rayleigh-Wiener spectral/rational Stage 1 hit **`13.645%` on `Pan Shot`** (all-time best `CGF` Stage-1 phone score!).
- Fiber-Bundle `B_phys` (`V_ridge` 3D + `V_sheet` normal-only) achieved near-perfect zero-shot invariance on `AST-Face` (`Stage1 4.986 mm → Full 4.989 mm`, **`Δ = +0.003 mm`**).
- `CGF-v4-Full − E3-Control`: whole **`−0.214 mm`** (`[−0.292, −0.137]`), nose **`−0.281 mm`** (`[−0.382, −0.180]`).

### 7.3 `CGF-Net v5` & `v5.1` (3-Axis Rim Precision + `H_sr` Elasticity + Dual Conformal)
- **Track 0 Forensics:** Found `17.52%` sign-flip rate (`21.64%` on nose) between legacy `U_B0` and anisotropic `U_aniso` utility targets; top-15 worst subjects had `0.666 mm` (max `1.107 mm`) pure global IPD scale error.
- **Promoted in `v5`:** Per-vertex perspective ray fans, 3-axis silhouette-march suppression (binormal $\hat{b}$ full vs. grazing contour-normal $\hat{t}$ damped), `N_eff` + ray-skew gate (**first Stage-1 `< 9.0 mm`: `8.934 mm` CV!**), bilevel $U_{\text{B0}} \to U_{\text{aniso}}$ curriculum, parameter-free Dirichlet harmonic ridge-to-sheet coupling $H_{sr} = -L_{ss}^{-1}L_{sr}$, 3-head diversity sub-ensemble + global scale corrector $\Delta s$.
- **`CGF-v5-Full` Results:** **`5.557 mm` whole / `2.158 mm` nose** (`−0.172 / −0.122 mm` vs `E3`, 95% CIs strictly `< 0`), **`RDF-11` val nose `2.023 mm`**, `3dMDLab 6.775 %IWD`, `Multiface 11.650% / 10.961% bary`.
- **`CGF-v5.1` Paper-Lock Patch:** Added 25-D Dual-Space Conformal OOD (`target_corrupt=0.12`), quadratic `c_conf^2` scale gating, and localized 2-ring geodesic Newton polish (`alpha_deatt`), bringing `k=2` to `6.995 mm` (`c_conf=0.062`), `AST-Face` `4.012 → 3.775 mm` (`1.931 mm` nose), `Multiface` `11.487% / 10.831% bary`, `detAlarSlope = 0.881`, `0` flips.

---

## 8. External SOTA Leaderboard & Test-Time Ray-Nullspace Safety: `CGF-Net v6`

Source: [V6_APEX_LOG.md](file:///d:/chom/face-studio/research/V6_APEX_LOG.md), [track1_external_sota.json](file:///d:/chom/face-studio/artifacts/v6_campaign/track1_external_sota.json).

We implemented and benchmarked **four literature competitor paradigms** on identical 5-view splits:
- **`VGGTFace-LapBA`:** Multi-view bundle adjustment (joint camera pose/focal + 468 vertices under Huber 2D reprojection + cotangent Laplacian).
- **`Wood-Prob3DMM-MV`:** Probabilistic 2D Gaussian landmark uncertainty + multi-view perspective 3DMM Gauss-Newton fitting.
- **`UV-GeoMLP-Fusion`:** Canonical UV/vertex-space multi-view coordinate + visibility neural fusion.
- **`Pixel3DMM-Normal3DMM`:** 40-mode 3DMM PCA + SH9 photometric normal consistency (added in `v7`).

**Core `v6` Innovation — `TestTimeRayNullspaceGate`:**  
Decomposes Stage 2's displacement into **observed 2D camera subspace** ($\Pi_{\text{ray},k}\Delta\hat{X}_k$) vs. **unobserved ray-cone nullspace** ($(I_3 - \Pi_{\text{ray},k})\Delta\hat{X}_k$). Gating the nullspace via a two-tailed conformal Mahalanobis + dispersion score trained strictly on synthetic `RDF` shifts cured Stage-2 external spillover completely:
- **`CGF-v6-Full` (`7.41 MB`, `< 75 ms`, `0` flips):** `RDF-232` CV **`5.426 / 2.250 mm`** (`−0.146 / −0.096 mm` vs `E3`, CIs strictly `< 0`), `RDF-11` 5-seed **`5.435 ± 0.028 / 2.122 ± 0.061 mm`**, **`AST-Face 3.268 / 1.909 mm`** (beats `B0`!), **`3dMDLab 6.813% / 6.829 %IWD`** (beats `B0` on both!), `Multiface 12.078% / 11.431% bary`, `Pan Shot 14.636%`, plus zero-weight conformalized 3-head `PI90` uncertainty.

---

## 9. RGB Pixel-to-Geometry Exploration & Appearance Overfitting: `CGF-Net v7`

Source: [V7_BREAKTHROUGH_LOG.md](file:///d:/chom/face-studio/research/V7_BREAKTHROUGH_LOG.md).

- Extracted 100% raw RGB patches (`artifacts/v7_campaign/rgb_patches_cache.npz`, `24.26 MB`) across `RDF-232`, `RDF-11`, `Pan Shot`, `3dMDLab`, and `Multiface` (`AST-Face` is landmark-only).
- **Win — Sub-Pixel Oblique Nasal Visual-Hull Overhang:** Marching outward perpendicular to the nasal bridge in `48×48` crops boosted detached `tip_proj` Pearson correlation **`r = 0.596 → 0.630`** (`+0.034`!).
- **Win — `DecoupledDualGate` (`alpha_phys` vs `alpha_gauge`):** First model under `5.40 mm` CV whole RMSE (**`CGF-v7-Full-LMOnly: 5.392 mm`**), **`CGF-v7-Full-RGB: 4.472% tgtRatio`**, **`4.921%` 3dMDLab ratio**, **`2.065 mm` RDF-11 5-seed nose**, detached slopes **`0.593 / 0.962`**.
- **Failure / Crucial Lesson:** Keeping `alpha_phys = 0.97` un-gated leaked studio FLAME geometry correlations onto external sets (`AST-Face 3.268 → 4.294 mm`, `3dMDLab` 3D surface `6.829 → 7.051/7.808 %IWD`). And `RgbMicroNet` (`5,580` params on `232` subjects) slightly degraded clean 3D mesh RMSE (`5.392 → 5.427 mm`) by memorizing studio skin lighting.

---

## 10. Anti-Overfit Blind Vault & Out-of-the-Box Physics: `CGF-Net v8` & `CGF-Net v9`

Sources: [V8_ZERO_OVERFIT_LOG.md](file:///d:/chom/face-studio/research/V8_ZERO_OVERFIT_LOG.md), [V9_OUT_OF_BOX_LOG.md](file:///d:/chom/face-studio/research/V9_OUT_OF_BOX_LOG.md).

### 10.1 `CGF-Net v8` (Strict Blind External Vault + `3×5` Nested `GroupKFold` + 4-Env Synthetic OOD)
External cohorts were sealed away and evaluated **ONCE and ONLY ONCE** in Track 5 after freezing all hyperparameters (`k_modes=40, drop_p=0.28, shrink_tau=0.05, lam_vrex=1.0, eiv_strength=1.15, polish_alpha=0.50`).
- **Track 1 — `noIRLS` + V-REx Stage 1 (`PROMOTED`):** Removing the 1-step IRLS loop + V-REx (`lambda=1.0`) crushed synthetic OOD errors: **`Env-Selfie 9.720 → 9.036 mm`**, **`Env-Narrow2V 10.291 → 10.122 mm`**, clean nose `−0.002 mm`.
- **Track 2 — RGB Falsification:** Deleted `RgbMicroNetV8` (`1,124` params) from the 3D mesh head (95% CI crossed 0 on clean & `Env-HarshLight`). Retained zero-param **Epipolar ZNCC + Sub-Pixel Visual-Hull** strictly inside the detached GCV Ridge calibrator (`has_rgb=0` fallback diff = `0.000 mm`).
- **Tracks 3 & 4:** Spectral-shrinkage Stage 2 + coupled `TestTimeRayNullspaceGateV8` hit a **`−0.023 mm` train–OOF gap** (`99.6%` clean unchanged), clean `a_null = 0.987` → `Env-Selfie 0.070`, `Env-Narrow2V 0.040`, `Env-Canonical 0.020`. Detached GCV Ridge hit **`tipSlope = 0.728` (`r=0.585`), `alarSlope = 0.943` (`r=0.877`) even under `Env-HarshLight`!**
- **Track 5 Blind Vault (`7.48 MB`, `0` flips):** Restored safe canonical zero-shot transfer (`AST-Face 3.300 / 1.900 mm` blind vs `v7`'s `4.294 mm`, `Pan Shot 14.560%` beats `v6`'s `14.636%`, `3dMDLab 6.815% / 6.867 %IWD`, `a_null=0.020`), at the cost of `~0.49 mm` underfitting on clean studio (`5.921 mm` 3×5 CV).

### 10.2 `CGF-Net v9` (Continuous 5,023-Scan Evaluation, Curved PN-Triangles & Best-3-of-5 LTS)
- **Track 1 — Continuous 5,023-Scan Cache & De-Underfitting (`artifacts/v9_campaign/rdf_5023_scan_cache.npz`, `tr=(232, 5023, 3)`):**
  - `v8_baseline` (+ `LtsBest3of5GateV9` + direct `AdamW lr=2.5e-3, wd=1e-2, 220ep` trainer): **`5.314 mm` whole** *(ALL-TIME BEST!)*, `2.201 mm` nose, **`4.258 mm` continuous 5,023-scan RMS** *(BEST!)*, textbook **`+0.179 mm` train–OOF gap**.
  - `v9_deunderfit` (`drop_p=0.06`): `5.363 mm` whole, **`2.130 mm` nose**, `4.380 mm` scan5023, gap `+0.405 mm`.
  - `v9_5023_surf` (Point-to-5,023-Scan normal loss): `5.488 mm` whole, **`2.129 mm` nose**, **`4.438%` `tgtRatio`**, **`9.216%` `baryRef`**, `4.384 mm` scan5023, mesh slopes `0.446 / 0.753` (lost `−0.174 mm` whole vs `v8_baseline`, 95% CI `[+0.110, +0.241]`).
- **Track 2 — Curved Cubic Bezier PN-Triangles (`Vlachos et al.`, `0.000 mm` cost):** Closed **`4.656 pp`** of `B0`'s direct-scan secant gap on `RDF-232` (`12.121%` direct / `12.119%` flat `baryRef` → **`7.465%`** calibrated PN-curved, `0.249 mm` mean outward bulge). *Caveat:* RDF-calibrated `pnCurved` scalar bias does not transfer to Multiface's different ratio definition (`21.732%` blind MF vs `10.658%` flat `baryRef`).
- **Track 3 — Biological `11.7 mm` HVID Iris Dual-Ruler Scale:** Honestly **rejected** (`0.86%` valid frontal detections on `RDF-232`, `alpha_hvid=0.0`, `delta=0.000 mm`).
- **Track 4 — Exact 40%-Breakdown Best-3-of-5 LTS (`LtsBest3of5GateV9`):** Enumerates all $\binom{5}{3}=10$ three-view cores and tests remaining views against the uncontaminated core scale — beat `OutlierMaskGateV8` at every corruption level (`k=0: −0.013 mm`, `k=1: −0.011 mm`, `k=2: −0.020 mm`, `k=3: −0.164 mm`, `100%` detection on `k ≥ 1`).
- **Track 5 Blind Vault (`7.48 MB`, `0` flips, commit `a555a7f`):**
  - `RDF-11` 5-seed locked val: **`5.566 ± 0.079 mm` whole** (`−0.402 mm` vs `v8`), **`2.161 ± 0.035 mm` nose** (`−0.210 mm` vs `v8`), **`scan5023 = 4.727 ± 0.057 mm`**.
  - `RDF-11` corruption stress: `k=0: 5.610 mm`, `k=1: 8.168 mm`, **`k=2: 7.990 mm`** (beats `v6` `8.097` & `v8` `8.664`), **`k=3: 10.543 mm`** (`−1.752 mm` vs `v8`).
  - Blind zero-shot: `CGF-v9-Stage1` (`AST 3.183/1.916 mm`, `3dMDLab 6.824%/6.869%`, `MF 12.756%`, `PS 14.537%`); `CGF-v9-Full` (**`MF 11.402% / 10.658% bary` — all-time best!**, **`PS 14.546%`**, `AST 3.735/1.909 mm`, `3dMDLab 6.866%/6.869 %IWD`).

---

## 11. Complete Catalog of Rejected & Falsified Ideas (Negative Results)

Every rejected component is preserved here so future work never repeats dead ends:

| Attempt | Version | Quantitative Evidence | Mathematical Root Cause / Lesson |
|---|---|---|---|
| Coordinate-blind residual GNN | `E1–E9` | All collapsed `9.636–9.747 mm`; `E7−E3 = +0.070 mm` | Scalar pooling after `B0` destroys per-view 3D geometry; global guard clips ~90% of edits |
| Batch CCC slope loss | `v2` | `4` CV flips; `3dMDLab 9.443 %IWD`; `AST 8.615 mm` | Variance-inflating loss over-amplifies noisy PCA residuals |
| Trained `log_gamma_ood` on phone proxy | `v2` | Clean studio `c_conf` dropped to `0.515` | End-to-end coupling confuses natural variance with domain shift |
| Cross-view axial attention + $2\times 2$ 2D NLL cov | `v6 T2` | `+0.043` to `+0.055 mm` CV; `+0.084` to `+0.165 mm` val | Overfits extra attention/NLL parameters on `n=232` subjects |
| 3-step Schur projective Bundle Adjustment | `v6 T3` | `+0.125 mm` whole / `+0.240 mm` nose (`[+0.200, +0.280]`) | Unconstrained camera drift absorbs true nasal depth relief |
| Raw differential cotangent-Laplacian PCA | `v6 T6` | `+0.059 mm` 1-head whole RMSE | Unregularized Laplacian inversion amplifies low-freq drift |
| Cauchy IRLS ray WLS | `v7 T2` | `+0.143 mm` whole / `+0.292 mm` nose (`[+0.233, +0.353]`) | Downweights valid high-yaw oblique nose relief as if it were an outlier |
| Local nasal/periocular MLP expert | `v7 T3` | `+0.044 mm` whole (`[+0.021, +0.072]`) | Regional over-parameterization breaks global boundary smoothness |
| Raw SH9 Poisson normal mesh displacement | `v7 T4` | `+0.005` to `+0.099 mm` nose RMSE | Uncalibrated shading residuals add shadow-induced bias |
| Un-gated `alpha_phys` on externals | `v7 T6` | `AST 3.268 → 4.294 mm`; `3dMDLab 6.829 → 7.808 %IWD` | Even zero-mean `d_phys` PCA modes encode studio FLAME correlations |
| Learned CNN `RgbMicroNet` on `n=232` | `v7/v8` | `5.392 → 5.427 mm`; CI crossed `0` on `Env-HarshLight` | Small-N studio skin lighting memorization |
| Low-dropout + 5,023-scan loss swap | `v9 T1` | `5.314 → 5.488 mm` whole (`[+0.110, +0.241]`); `scan5023 4.258 → 4.384` | Helps nose/ratios (`2.129 mm`, `4.438%`), hurts whole-face variance |
| Biological `11.7 mm` HVID iris scale | `v9 T3` | Only `0.86%` (`2/232`) valid frontal iris detections | Cropped/angled RDF views break MediaPipe iris circularity |
| Bilateral mirror symmetry penalty | `v5 T5` | `+0.107 mm` whole RMSE | Penalizes real natural facial asymmetry |
| Multi-scale 50-mode PCA | `v5 T3` | `+0.023 mm` whole vs 40-mode + `H_sr` | Tail modes memorize noise |

---

## 12. Master Comparison Tables & Codebase Artifact Index

### 12.1 Clean 3-Way Comparison (`1. Original Baseline` vs. `2. Current CGF-Net v9` vs. `3. External Models`)

| Metric / Dataset | **1. Baseline (`B0`)** | **2. Current (`CGF-Net v9`)** | **`VGGTFace-LapBA`** | **`Wood-Prob3DMM-MV`** | **`UV-GeoMLP-Fusion`** | **`Pixel3DMM-Normal`** |
|---|---:|---:|---:|---:|---:|---:|
| **`RDF-232` Whole RMSE** | `10.546 mm` | **`5.314 mm`** (`−49.6%`) | `11.243 mm` | `7.094 mm` | `6.404 mm` | `8.159 mm` |
| **`RDF-232` Nose RMSE** | `4.413 mm` | **`2.201 mm`** (`−50.1%`) | `5.146 mm` | `2.730 mm` | `2.206 mm` | `4.029 mm` |
| **`RDF-232` 5,023-Scan RMS** | — | **`4.258 mm`** | — | — | — | — |
| **`RDF-232` Mapped `tgtRatio`** | `5.457%` | **`4.587%`** | `5.499%` | `6.250%` | `4.639%` | `7.182%` |
| **`RDF-232` Direct `refRatio`** | `12.121%` | **`7.465%`** *(PN)* / `9.541%` *(bary)* | `12.338%` | `11.079%` | `9.273%` | `13.110%` |
| **`RDF-11` Val (W / N)** | `10.937 mm` | **`5.566 / 2.161 mm`** | — | — | — | — |
| **`RDF-11` `k=2` Corrupt** | `10.957 mm` | **`7.990 mm`** | — | — | — | — |
| **`AST-Face` (`n=96`, W / N)** | `3.326 / 1.949 mm` | `3.735 /` **`1.909 mm`** *(`3.183` S1)* | `6.861 / 6.530 mm` | `6.972 / 4.028 mm` | `8.654 / 3.347 mm` | *(MICA: `12.94%`)* |
| **`3dMDLab` 3D Nasal Surf** | `6.906 %IWD` | **`6.869 %IWD`** | `19.338 %IWD` | `11.039 %IWD` | `11.034 %IWD` | — |
| **`3dMDLab` Alar/IWD Ratio** | `6.824%` | `6.866%` *(`6.824%` S1)* | `6.674%` | `7.759%` | **`5.089%`** | — |
| **`Multiface` (`n=8`) Ratio** | `12.516%` | **`11.402%` (`10.658%` bary)** | `12.563%` | `11.088%` | `11.043%` | — |
| **`Pan Shot` (`n=15`)** | `14.503%` | `14.546%` *(`14.537%` S1)* | **`14.323%`** | `14.548%` | `16.754%` | — |
| **Clinical Tip / Alar Slope** | `0.497 / 0.694` | **`0.728 / 0.943`** *(cal.)* | `0.541 / 0.690` | `0.135 / 0.537` | `0.406 / 0.680` | `-0.019 / 0.084` |

### 12.2 Anatomical 8-Region Breakdown (`RDF-232` 5-Fold CV)

| Region | `B0` (`mm`) | `CGF-v6-Full` (`mm`) | **`CGF-v9-Full` (`mm`)** | Gain vs. `B0` |
|---|---:|---:|---:|---:|
| **Jaw & Chin** | `19.951` | `8.288` | **`7.995`** | **`−59.9%`** |
| **Right Cheek** | `8.598` | `4.300` | **`4.134`** | **`−51.9%`** |
| **Nose** | `4.413` | `2.250` | **`2.201`** | **`−50.1%`** |
| **Left Cheek** | `7.680` | `4.065` | **`3.926`** | **`−48.9%`** |
| **Mouth** | `13.493` | `7.033` | **`6.964`** | **`−48.4%`** |
| **Forehead** | `10.987` | `7.184` | **`7.033`** | **`−36.0%`** |
| **Left Eye** | `3.352` | `2.299` | **`2.280`** | **`−32.0%`** |
| **Right Eye** | `2.196` | `1.941` | **`1.930`** | **`−12.1%`** |
| **Whole Face** | **`10.546`** | **`5.426`** | **`5.314`** | **`−49.6%`** |

### 12.3 Complete Codebase & Artifact Index

- **Core PyTorch Library:** [research/cgf_net.py](file:///d:/chom/face-studio/research/cgf_net.py) (`v1–v9` modules, `4,900+` lines)
- **Browser Zero-Dependency TypeScript Engine:** [src/research/cgfNet.ts](file:///d:/chom/face-studio/src/research/cgfNet.ts) (`runCgfNetV2` through `runCgfNetV9`)
- **Parity & Unit Tests (ALL PASSING):**
  - `research/test_cgf_net.py` → `ALL CGF-NET UNIT TESTS PASSED`
  - [src/research/cgfNet.test.ts](file:///d:/chom/face-studio/src/research/cgfNet.test.ts) → **`8 passed (8)`** (`< 60–90 ms`, `0` flips)
  - `npm run typecheck` → `exit 0`
- **Primary Research Logs & Journals:**
  - [COUNTERFACTUAL_E1_E9_EXPERIMENT_RESULTS.md](file:///d:/chom/face-studio/docs/COUNTERFACTUAL_E1_E9_EXPERIMENT_RESULTS.md)
  - [CGF_NET_EXPERIMENTAL_RESULTS.md](file:///d:/chom/face-studio/docs/CGF_NET_EXPERIMENTAL_RESULTS.md) (`v1`)
  - [CGF_NET_V2_RESULTS.md](file:///d:/chom/face-studio/docs/CGF_NET_V2_RESULTS.md) (`v2`)
  - [CGF_NET_V3_RESULTS.md](file:///d:/chom/face-studio/docs/CGF_NET_V3_RESULTS.md) (`v3`)
  - [V4_RESEARCH_JOURNAL.md](file:///d:/chom/face-studio/research/V4_RESEARCH_JOURNAL.md) (`v4`)
  - [V5_TOURNAMENT_JOURNAL.md](file:///d:/chom/face-studio/research/V5_TOURNAMENT_JOURNAL.md) (`v5`) & [cgf_v5_1_paper_lock.md](file:///d:/chom/face-studio/artifacts/cgf_v5_1_paper_lock.md) (`v5.1`)
  - [V6_APEX_LOG.md](file:///d:/chom/face-studio/research/V6_APEX_LOG.md) (`v6`)
  - [V7_BREAKTHROUGH_LOG.md](file:///d:/chom/face-studio/research/V7_BREAKTHROUGH_LOG.md) (`v7`)
  - [V8_ZERO_OVERFIT_LOG.md](file:///d:/chom/face-studio/research/V8_ZERO_OVERFIT_LOG.md) (`v8`)
  - [V9_OUT_OF_BOX_LOG.md](file:///d:/chom/face-studio/research/V9_OUT_OF_BOX_LOG.md) (`v9`)
- **JSON Summaries & Model Exports:**
  - `artifacts/cgf_v3_summary.json` → `artifacts/cgf_v9_summary.json`
  - `artifacts/cgf_v{3..9}_checkpoints/*.pt` (local weights)
  - `artifacts/cgf_v{3..9}_model_export.json` (`7.41–7.48 MB` for `v5–v9`)
  - `artifacts/v6_campaign/track1_external_sota.json` (external SOTA baselines)
  - `artifacts/v9_campaign/rdf_5023_scan_cache.npz` (local 5,023-vertex FLAME scan cache)
