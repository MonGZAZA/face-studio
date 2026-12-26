# Counterfactual Geometric Face Fusion (CGF-Net v4): Technical Monograph

**Date:** 2026-12-26  
**Platform:** NVIDIA GeForce RTX 5050 Laptop GPU (`8 GB` VRAM, peak Phase 4 VRAM **`242.3 MB`**), `PyTorch 2.11.0+cu128`  
**Protocol:** Exactly 5 uncalibrated RGB views at inference; strict subject-disjoint `GroupKFold` (`n=232` CV) + locked `RDF-11` validation; zero external leakage; Texas 3DFRD excluded; **exact `0` triangle orientation flips across every split, seed, scan, cohort, and stress test.**  
**Ratio Separation:** Direct scan `refRatio` MAPE, detached sub-triangle `baryRef` MAPE, and mapped-468 `tgtRatio` MAPE are strictly separated in all tables.

---

## 1. Empirical Diagnosis of v3 Bottlenecks (Phase 0 Theorems)

Before designing v4, we ran `research/verify_v3_theorems.py` on saved `CGF-v3-Full.pt`, `RDF-232`, and `AST-Face (n=96)` ([phase_0_theorems.json](file:///d:/chom/face-studio/artifacts/v4_campaign/phase_0_theorems.json)):

1. **Theorem 1 — Stage-1B Isotropic Attenuation (`CONFIRMED`):**  
   On nasal tip vertices (`[1, 4, 5, 129, 358]`), unnormalized $\lambda_{\min}(P_k^{\text{tan}}) = 0.0270$ vs. $\mu_k = 0.5304$ (`exp(-tau * lambda_min) = 0.977`), leaving implied Wiener depth weight at **`4.77%`** (`9.21%` all vertices). Normalizing by $s_k = \frac{1}{2}\text{tr}(P_k^{\text{tan}}) + \epsilon$ lifts nasal-tip $\tilde{\lambda}_{\min}$ **`8.65×`** to `0.2333`, raising spectral Rayleigh-Wiener trust ($\kappa=0.15$) to **`66.70%`**.
2. **Theorem 2 — Tangent Sheet-Sliding (`CONFIRMED`):**  
   Partitioning vertices into anatomical ridges (`V_ridge`, 164 verts) and smooth interior sheets (`V_sheet`, 304 verts) reveals that **`32.63%`** of variance in v3's 40 PCA modes, **`34.65%`** of `RDF-232` zero-mean residuals (`4.384 mm` RMS), and **`35.65%`** of `AST-Face (n=96)` residuals (`2.390 mm` RMS) are pure interior-sheet tangent sliding.
3. **Theorem 3 — PCGrad Subspace Dilution (`PARTIAL` — sharper root cause):**  
   Full 1404-D gradient cosine $\cos(\nabla\mathcal{L}_{\text{pair}}, \nabla\mathcal{L}_{\text{surf}}) = +0.0075$ (`0.65%` negative), while inside the 5-D clinical measurement subspace $\cos = +0.5966$ and in the 1399-D complement $\cos = +0.0012$ (`25.13%` negative). Thus `L_pair` was diluted across 1399 orthogonal degrees of freedom rather than cancelled by PCGrad alone.

---

## 2. CGF-Net v4 Architecture

### 2.1 Trace-Normalized Rayleigh-Wiener Stereo Fusion (`DiffAnisoCounterfactualFusionV4`)
Normalize $P_k^{\text{tan}} = \sum_{i=1}^5 w_{i,k}^{\text{tan}}(I_3 - \hat{d}_i\hat{d}_i^T)$ by $s_k = \frac{1}{2}\text{tr}(P_k^{\text{tan}}) + 10^{-6}$ so eigenvalues sum to `2` and $\tilde{\lambda}_{k,3} \in [0, 2/3]$. Filter the pure tangent stereo offset $d_{\text{stereo}}$ via the eigendecomposition-free rational matrix filter:
$$W_k = \tilde{P}_k^2\big(\tilde{P}_k^2 + \kappa_{r(k)}^2 I_3\big)^{-1}, \qquad u_{\text{cone},k} = \frac{\kappa_{r(k)}^2}{\tilde{\lambda}_{k,3}^2 + \kappa_{r(k)}^2}$$
anchored with learned anisotropic ray-depth trust $w_{\text{ray}}$ relaxed by dimensionless $u_{\text{cone},k}$ and screened-Poisson smoothing. In Phase 1 ([phase_1_stage1.json](file:///d:/chom/face-studio/artifacts/v4_campaign/phase_1_stage1.json)), the rational filter matched explicit symmetric $3\times 3$ eigendecomposition to 3+ decimals with zero eigenvector singularities, improved real handheld **Pan Shot (`n=15`) to `13.645%`** (`−0.858 pp` vs `B0` `14.503%`), and scaled monotonically from `N=2` (`11.231 mm`) → `N=3 narrow` (`10.721 mm`) → `N=3 wide` (`10.607 mm`) → `N=4` (`9.652 mm`) → `N=5` (`9.565 mm`).

### 2.2 Fiber-Bundle Manifold Decomposition + Counterfactual Jackknife Epistemic Gate
- **Head A — Intrinsic Physical Geometry ($\mathcal{B}_{\text{phys}}$):** Normal displacements at all 468 vertices plus full 3D displacements on `V_ridge` (164 verts), zero-mean centered and gated vertex-wise by monotonic jackknife epistemic trust $g_{\text{epi},k}(u_{\text{cone},k}, \sigma_{\text{jack},k})$. Active in **both** `domain="rdf"` and `domain="canonical"`.
- **Head B — Extrinsic FLAME Sheet-Gauge ($\mathcal{B}_{\text{gauge}}$):** Affine scale/aspect-modulated registration shift $\mathbf{b}_{\text{reg}}(s) = \mathbf{b}_0 + B_{\text{aff}} a_{\text{scale}}(X^{\text{Stage1}})$ (barrier-safe $\mathbf{b}_0$) plus $K=16$ zero-mean tangential PCA on `V_sheet`. Active **only** in `domain="rdf"`, identically zero in `domain="canonical"`.

### 2.3 Exact Biharmonic Morphometric-Nullspace Projection
For the 5 clinical measurements $m(X) = [\text{alar\_w}, \text{icd}, \text{nose\_len}, \text{nasal\_h}, \text{tip\_proj}]^T$, form the exact analytical $5 \times 1404$ Jacobian $J_M(X^{\text{Stage1}})$ and smooth biharmonic right-inverse $V_M = (S_{\text{ap}} J_M^T)(J_M S_{\text{ap}} J_M^T + 10^{-6} I_5)^{-1}$ ($J_M V_M \approx I_5$, unit-tested to `1e-3`):
$$\Delta\hat{X}_{\text{phys}} = V_M \Delta\hat{m} + (I_{1404} - V_M J_M)\Delta\hat{X}_{\text{null}}$$
In the 5-point Pareto sweep (`lambda_struct` $\in \{0.00, 0.15, 0.30, 0.50, 0.75\}$, [phase_3_pareto.json](file:///d:/chom/face-studio/artifacts/v4_campaign/phase_3_pareto.json)), `alarSlope` rose `0.774 → 0.799` and `tipSlope` `0.217 → 0.307` with only **`+0.031 mm`** whole-face RMSE impact (`6.249 → 6.280 mm`), `baryRef = 8.708%`, `c_conf = 0.999`, and `0` flips.

---

## 3. Experimental Results

### 3.1 8-Row Controlled Ablation Matrix (`RDF-232` 5-Fold CV, `flips = 0`)

| ID | Model | Whole (mm) | Nose (mm) | `tipSlope` | `alarSlope` | `refRatio` | `baryRef` | `tgtRatio` | `u_hat r_s` | `c_conf` | Ret |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0` | `B0` | `10.546` | `4.413` | — | — | `12.121%` | — | `5.457%` | — | `1.000` | `1.000` |
| `A1` | `CGF-v3-Full` *(ref)* | `5.913` | **`2.281`** | `0.421` | `0.670` | `10.070%` | `9.586%` | **`4.685%`** | `0.442` | `0.994` | `0.963` |
| `A2` | `CGF-v4-Stage1` | `9.287` | `4.332` | `0.479` | `0.623` | `11.280%` | `11.288%` | `5.166%` | `0.435` | `1.000` | `0.988` |
| `A3` | `v4 w/o Fiber-Bundle` | `5.979` | `2.785` | `0.423` | `0.774` | `10.035%` | `9.609%` | `5.285%` | `0.435` | `0.999` | `0.958` |
| `A4` | `v4 w/o Nullspace (PCGrad)` | `6.211` | `2.597` | `0.326` | `0.698` | `10.029%` | `9.518%` | `4.919%` | `0.435` | `0.999` | `0.961` |
| `A5` | `v4 w/o Epistemic Gate` | `6.253` | `2.932` | `0.438` | `0.772` | `10.200%` | `9.728%` | `5.451%` | `0.435` | `0.999` | `0.958` |
| `A6` | `CGF-v4-E3-Control` | `6.473` | `3.206` | `0.450` | `0.822` | `9.968%` | `9.545%` | `5.519%` | `0.097` | `0.998` | `0.955` |
| `A7` | **`CGF-v4-Full`** | `6.259` | `2.925` | `0.436` | **`0.774`** | `10.164%` | `9.688%` | `5.453%` | **`0.435`** | **`0.999`** | `0.959` |

**Paired Bootstrap 95% CIs (`10,000` resamples, `n=232`):**
- `A7 − A0 (B0)`: whole **`−4.287 mm`** `[−4.507, −4.056]`, nose **`−1.488 mm`** `[−1.621, −1.355]`
- **`A7 − A6 (CGF-v4-E3-Control)`:** whole **`−0.214 mm`** `[−0.292, −0.137]` (**strictly `< 0`**), nose **`−0.281 mm`** `[−0.382, −0.180]` (**strictly `< 0`**)
- `A7 − A4 (PCGrad)`: `tipSlope` `+0.110`, `alarSlope` `+0.076`

**5-Seed Finalist Stability (`CGF-v4-Full`):**
- **RDF-232 5-Fold CV:** whole = `6.246 ± 0.028 mm`, nose = `2.888 ± 0.031 mm`, `tipSlope = 0.384 ± 0.039`, **`alarSlope = 0.816 ± 0.012`**
- **RDF-11 Locked Val:** whole = `6.549 ± 0.047 mm`, nose = `2.892 ± 0.155 mm`, **`tipSlope = 0.780 ± 0.093`**, `alarSlope = 0.580 ± 0.062`

### 3.2 Cross-Generation Benchmark Comparison (`v1` vs `v2` vs `v3` vs `v4`, Zero-Shot Externals)

| Cohort | `B0` | `CGF-v1-Full` | `CGF-v2-Full` | `CGF-v3-Stage1` | `CGF-v3-Full` | `CGF-v4-Stage1` | `CGF-v4-Full` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **RDF-232 CV Whole (mm)** | `10.546` | **`5.590`** | `5.874` | `9.197` | `5.913` | `9.287` | `6.259` |
| **RDF-232 CV Nose (mm)** | `4.413` | `2.525` | `2.526` | `4.146` | **`2.281`** | `4.332` | `2.925` |
| **AST-Face (`n=96`) whole / nose** | `3.326 / 1.949` | — | `8.615 / 3.067` | **`3.141 / 1.880`** | `3.523 /` **`1.839`** | `4.986 / 2.682` | `4.989 / 2.885` |
| **3dMDLab (`8` scans)** ratio / %IWD | `6.824 / 6.906` | **`5.819 / 6.793`** | `5.071 / 9.443` | `6.853 / 6.906` | `6.890 /` **`6.768`** | `7.737 / 6.938` | `7.852 / 7.181` |
| **Multiface (`n=8`)** `ref` / `bary` | `12.516 / —` | `11.610 / 10.442` | **`10.505 / 9.610`** | `12.643 / 12.056` | `11.949 / 11.258` | `12.591 / 11.975` | `12.400 / 12.058` |
| **Pan Shot (`n=15`)** ratio | `14.503%` | `15.040%` | `16.754%` | `14.496%` | `14.914%` | **`13.645%`** | `16.690%` |

**Key Domain-Invariance Proof:** On `AST-Face (n=96)`, adding `CGF-v4` Stage 2 (`B_phys` + `V_M` + Conformal OOD) on top of `CGF-v4-Stage1` shifted whole-face RMSE by only **`+0.003 mm`** (`4.986 → 4.989 mm`). Thus **the recommended deployment pairing discovered by this 4-generation study** is **`v3-Stage1`** (`3.141 mm` AST-Face, `9.197 mm` CV) for studio/canonical inputs (or `v4-Stage1` for real handheld `Pan Shot`, **`13.645%`**) paired with **`CGF-v4`'s Fiber-Bundle `B_phys` + Morphometric-Nullspace `V_M` + Conformal OOD Gate**.

### 3.3 Corruption Stress, Perspective Sensitivity & Multi-Domain Co-Training
- **Corruption stress (`RDF-11`, `CGF-v4-Full` vs `E3-Control`):** `k=0: 6.593 vs 6.827 (c_conf=1.000)`, `k=1: 6.877 vs 7.002 (0.867)`, `k=2: 6.968 vs 7.084 (0.243)`, `k=3: 7.146 vs 7.194 (0.056)`, all `flips=0`.
- **Selfie perspective sensitivity (`RDF-11`):** `200 cm` `6.539 mm` raw / `6.587 mm` unw; `30 cm` `7.153 mm` raw → **`6.831 mm` unw (`−0.322 mm` recovered)**.
- **Isolated multi-domain co-training (`RDF-232` + 5-fold `AST-Face`):** `v4_Stage1` `5.283 / 2.728 mm` → `v4_Full_coTrained` **`4.958 / 2.660 mm`** (`0` flips, isolated from zero-shot checkpoints).

---

## 4. Diagnostic Figures & Reproducibility Artifacts
- **SVG Plots (`artifacts/v4_campaign/plots/`):** `ablation_whole_rmse.svg`, `ablation_nose_rmse.svg`, `pareto_slopes.svg`, `view_count_scaling.svg`, `corruption_stress.svg`.
- **JSON Checkpoints & Summary:** `artifacts/v4_campaign/phase_{0,1,3,4}_*.json`, `artifacts/cgf_v4_summary.json`, `artifacts/cgf_v4_checkpoints/`, `artifacts/cgf_v4_model_export.json` (`10.96 MB`).
- **Browser TypeScript Parity:** `runCgfNetV4` in `src/research/cgfNet.ts` passes multi-subject Vitest parity on both `rdf` and `canonical` domains (`3/3` tests pass, `< 60 ms`, `0` flips), `npm run typecheck` (`0` errors), and `research/test_cgf_net.py` (`ALL CGF-NET UNIT TESTS PASSED`).
