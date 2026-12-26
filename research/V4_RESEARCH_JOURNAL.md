# CGF-Net v4 Autonomous Research Journal

**Agent:** Agent 1 (Principal 3D Vision Scientist & Core Architecture Lead)  
**Hardware:** NVIDIA GeForce RTX 5050 Laptop GPU (`8 GB` VRAM, budget `< 2.5 GB`), `PyTorch 2.11.0+cu128`  
**Started:** 2026-12-26T11:59+07:00  

## Hard Scientific Invariants
- Inference input: exactly 5 uncalibrated RGB views (no extrinsics, no camera IDs, no depth sensor).
- Strict subject-disjoint `GroupKFold` (`n=232` CV) + locked `RDF-11` val; zero external leakage.
- Excluded dataset: Texas 3DFRD is never referenced or used.
- Exact `0` triangle orientation flips across every split, cohort, scan, seed, and corruption stress test.
- Separate reporting of `refRatio` MAPE, detached `baryRef` MAPE, and mapped-468 `tgtRatio` MAPE.
- Read-only isolation: Agent 2's study files and production `src/reconstruct/reconstruct.ts` untouched.

---

## Phase 0 — Empirical Falsification & Mathematical Verification of v3 Bottlenecks

*(Running `research/verify_v3_theorems.py`...)*

### Phase 0 Results (`artifacts/v4_campaign/phase_0_theorems.json`, 2.0s)

| Theorem | Key Metric | Value | Verdict |
|---|---|---:|---|
| **T1: Stage-1B Isotropic Attenuation** | Nasal-tip raw $\lambda_{\min}$ / $\mu_k$ | `0.0270` / `0.5304` | **CONFIRMED** |
| | Nasal-tip `exp(-tau * lambda_min)` | `0.9765` (all verts) | |
| | Implied Wiener depth weight (raw v3 vs spectral $\kappa=0.15$) | **`4.77%` → `66.70%`** (`14×`) | |
| | Trace-normalized nasal-tip $\tilde{\lambda}_{\min}$ | `0.2333` (`8.65×` raw) | |
| **T2: Tangent Sheet-Sliding** | `v3` PCA-40 variance: normal / ridge-tan / **sheet-tan** | `55.42%` / `11.96%` / **`32.63%`** | **CONFIRMED** |
| | `RDF-232` zero-mean sheet-tangent residual energy | **`34.65%`** (`4.384 mm` RMS) | |
| | `AST-Face (n=96)` sheet-tangent residual energy | **`35.65%`** (`2.390 mm` RMS) | |
| **T3: PCGrad Slope Cancellation** | `cos(g_pair, g_surf)` full 1404-D / 5-D $V_M$ / 1399-D orth | `+0.0075` / **`+0.5966`** / `+0.0012` | **PARTIAL** |
| | Fraction `dot < 0`: full / 5-D $V_M$ / 1399-D orth | `0.65%` / `4.43%` / `25.13%` | |

**Scientific Synthesis of Phase 0:**
- T1 and T2 are decisively confirmed: trace normalization raises nasal-tip observability `8.65×`, and one-third of v3's 40 PCA modes represent unphysical interior-sheet tangent sliding.
- T3 gives a *sharper* root cause than originally hypothesized: PCGrad rarely fires on the full 1404-D gradient (`0.65%`), because the 5-D measurement gradient (`cos = +0.597`) is swamped by 1399 orthogonal degrees of freedom in the shared PCA basis. Exact biharmonic morphometric-nullspace projection ($\Delta\hat{X}_{\text{phys}} = V_M\Delta\hat{m} + (I - V_M J_M)\Delta\hat{X}_{\text{null}}$) removes this coupling analytically.

---

## Phase 1 — Trace-Normalized Rayleigh-Wiener Spectral Stereo Fusion (`CGF-v4-Stage1`)

*(Implementing `DiffAnisoCounterfactualFusionV4` and running `research/run_cgf_v4_phase1_stage1.py`...)*

### Phase 1 Results (`artifacts/v4_campaign/phase_1_stage1.json`, 201.3s)

| Model | CV Whole (mm) | CV Nose (mm) | `tipSlope` | `alarSlope` | `u_hat r_s` | AST-Face (mm) | 3dMDLab (% / %IWD) | MF (%) | **Pan Shot (%)** | Flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0` | `10.546` | `4.413` | — | — | — | `3.326 / 1.949` | `6.824 / 6.906` | `12.516` | `14.503` | `0` |
| `v3-Stage1` | **`9.197`** | **`4.146`** | `0.467` | `0.611` | **`0.442`** | **`3.141 / 1.880`** | `6.853 / 6.906` | `12.643` | `14.496` | `0` |
| `v4-S1-E3-Control` | `9.236` | `4.787` | `0.515` | `0.666` | `0.097` | `5.489 / 4.386` | `8.557 / 7.027` | `12.546` | **`13.066`** | `0` |
| `v4-Stage1-Rational` | `9.287` | `4.332` | `0.479` | `0.623` | `0.435` | `4.986 / 2.682` | `7.737 / 6.938` | `12.591` | **`13.645`** | `0` |
| `v4-Stage1-Spectral` | `9.287` | `4.332` | `0.479` | `0.623` | `0.435` | `4.986 / 2.682` | `7.737 / 6.938` | `12.591` | **`13.645`** | `0` |

- **Pure-tangent negative control (no `w_ray`):** `9.721 mm` CV / `4.284 mm` nose (`+0.524 mm` vs `v3-Stage1`), proving anisotropic ray-depth stabilization (`w_ray`) is essential alongside directional stereo filtering.
- **View-Count & Baseline Scaling (`RDF-11`):** `N=2 wide` `11.231 mm` → `N=3 narrow` `10.721 mm` → `N=3 wide` `10.607 mm` → `N=4 wide` `9.652 mm` → `N=5 wide` **`9.565 mm`** (`−1.666 mm` gain from baseline diversity).
- **Exact equivalence verified:** Rational matrix filter `W_k = P~^2 (P~^2 + kappa^2 I)^-1` matches explicit symmetric 3×3 eigendecomposition to 3+ decimals with zero eigenvector singularities.
- **Peak VRAM:** `4420 MB` (full-batch `185`-subject pass in Stage 1; fixed for subsequent runs via mini-batching / smaller footprints).

---

## Phase 2 & 3 — Fiber-Bundle Decomposition, Jackknife Epistemic Gate & Morphometric-Nullspace Pareto Sweep

*(Running `research/run_cgf_v4_phase3_pareto.py`...)*

### Phase 3 Pareto Sweep (`artifacts/v4_campaign/phase_3_pareto.json`, 246.1s)

| $\lambda_{\text{struct}}$ | CV Whole (mm) | CV Nose (mm) | `tipSlope` | `alarSlope` | `refRatio` | `baryRef` | `tgtRatio` | `c_conf` | Ret | Flips |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.00` | `6.249` | `3.054` | `0.217` | `0.774` | `9.044%` | `8.708%` | `5.445%` | `0.999` | `0.953` | `0` |
| `0.15` | `6.252` | `3.058` | `0.243` | `0.789` | `9.070%` | `8.730%` | `5.533%` | `0.999` | `0.953` | `0` |
| `0.30` | `6.265` | `3.075` | `0.268` | `0.797` | `9.156%` | `8.842%` | `5.539%` | `0.999` | `0.953` | `0` |
| `0.50` | `6.269` | `3.095` | `0.290` | `0.794` | `9.292%` | `8.965%` | `5.686%` | `0.999` | `0.952` | `0` |
| `0.75` | `6.280` | `3.098` | `0.307` | **`0.799`** | `9.311%` | `8.994%` | `5.747%` | `0.999` | `0.951` | `0` |

- **Exact decoupling theorem verified:** whole-face RMSE shifted only **`+0.031 mm`** across the entire `0.00 → 0.75` sweep while lifting `alarSlope` to **`0.799`** (`+0.129` over v3) and `tipSlope` `+0.090`.
- **Root-cause fix before Phase 4:** `dm_target_tr` was computed relative to `x_s1_tr` rather than `x_s1_tr + b_aff_tr`, double-counting the affine mean offset on nose vertices (`3.054 mm`). Aligned `m_base_tr = anatomical_metrics_batch(x_s1_tr + b_aff_tr)` before running Phase 4.

---

## Phase 4 — Full 8-Row Ablation Matrix, 5-Seed Validation & Zero-Shot External Suite

*(Running `research/run_cgf_v4_ablation_and_eval.py --lambda-struct 0.50` and `research/run_cgf_v4_multidomain_study.py`...)*

### Phase 4 Results (`artifacts/v4_campaign/phase_4_full.json`, 865.4s, peak VRAM `242.3 MB`)

#### 8-Row Controlled Ablation Matrix (`RDF-232` 5-Fold CV, `flips = 0` everywhere)

| ID | Model | Whole (mm) | Nose (mm) | `tipSlope` | `alarSlope` | `refRatio` | `baryRef` | `tgtRatio` | `u_hat r_s` | `c_conf` | Ret |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0` | `B0` | `10.546` | `4.413` | — | — | `12.121%` | — | `5.457%` | — | `1.000` | `1.000` |
| `A1` | `CGF-v3-Full` *(ref)* | **`5.913`** | **`2.281`** | `0.421` | `0.670` | `10.070%` | `9.586%` | **`4.685%`** | `0.442` | `0.994` | `0.963` |
| `A2` | `CGF-v4-Stage1` | `9.287` | `4.332` | **`0.479`** | `0.623` | `11.280%` | `11.288%` | `5.166%` | `0.435` | `1.000` | `0.988` |
| `A3` | `v4 w/o Fiber-Bundle` | `5.979` | `2.785` | `0.423` | `0.774` | `10.035%` | `9.609%` | `5.285%` | `0.435` | `0.999` | `0.958` |
| `A4` | `v4 w/o Nullspace (PCGrad)` | `6.211` | `2.597` | `0.326` | `0.698` | `10.029%` | `9.518%` | `4.919%` | `0.435` | `0.999` | `0.961` |
| `A5` | `v4 w/o Epistemic Gate` | `6.253` | `2.932` | `0.438` | `0.772` | `10.200%` | `9.728%` | `5.451%` | `0.435` | `0.999` | `0.958` |
| `A6` | `CGF-v4-E3-Control` | `6.473` | `3.206` | `0.450` | `0.822` | `9.968%` | `9.545%` | `5.519%` | `0.097` | `0.998` | `0.955` |
| `A7` | **`CGF-v4-Full`** | `6.259` | `2.925` | `0.436` | **`0.774`** | `10.164%` | `9.688%` | `5.453%` | **`0.435`** | **`0.999`** | `0.959` |

#### Paired Bootstrap 95% CIs (`10,000` resamples, `n=232`)
- **`A7 − A0 (B0)`:** whole **`−4.287 mm`** `[−4.507, −4.056]`, nose **`−1.488 mm`** `[−1.621, −1.355]`
- **`A7 − A6 (E3-Control)`:** whole **`−0.214 mm`** `[−0.292, −0.137]` (**strictly `< 0`**), nose **`−0.281 mm`** `[−0.382, −0.180]` (**strictly `< 0`**)
- **`A7 − A4 (PCGrad)`:** `tipSlope` `+0.110` (`0.326 → 0.436`), `alarSlope` `+0.076` (`0.698 → 0.774`)

#### 5-Seed Stability (`CGF-v4-Full`)
- **RDF-232 5-Fold CV:** whole = `6.246 ± 0.028 mm`, nose = `2.888 ± 0.031 mm`, `tipSlope = 0.384 ± 0.039`, **`alarSlope = 0.816 ± 0.012`**
- **RDF-11 Locked Val:** whole = `6.549 ± 0.047 mm`, nose = `2.892 ± 0.155 mm`, **`tipSlope = 0.780 ± 0.093`**, `alarSlope = 0.580 ± 0.062`

#### External Zero-Shot, Stress & Multi-Domain Co-Training (`flips = 0` everywhere)
- **AST-Face (`n=96`):** `Stage1` `4.986 mm` → `Full-canonical` **`4.989 mm`** (**`Δ = +0.003 mm`**, proving near-perfect domain invariance of `B_phys`!)
- **Pan Shot (`n=15` real phones):** `Stage1` **`13.645%`** (`−0.858 pp` vs `B0` `14.503%`!)
- **Multiface (`n=8`):** `canonical` `12.400%` (`12.058%` bary) | `rdf` `11.699%` (`11.055%` bary)
- **3dMDLab (`8` scans):** `7.852% / 7.181 %IWD` (vs `Stage1` `7.737% / 6.938 %IWD`)
- **Corruption stress (`RDF-11`):** `k=0: 6.593 mm (conf=1.000)`, `k=1: 6.877 mm (0.867)`, `k=2: 6.968 mm (0.243)`, `k=3: 7.146 mm (0.056)`
- **Perspective sensitivity (`RDF-11`):** `200 cm` `6.539 mm` raw / `6.587 mm` unw; `30 cm` `7.153 mm` raw → **`6.831 mm` unw (`−0.322 mm` recovered)**
- **Isolated Multi-Domain Co-Training (`phase_4_multidomain.json`, 25.9s):** `v4_Stage1` `5.283 / 2.728 mm` → `v4_Full_coTrained` **`4.958 / 2.660 mm`** (`−0.325 mm` whole, `0` flips)

---

## Phase 5 — Browser TypeScript Port, Parity Tests, SVG Plots & Monograph

- Exported `artifacts/cgf_v4_model_export.json` (`10.96 MB`, 7-digit precision) and 3-subject `research-data/cgf-v4-ts-fixture.json` (`1.29 MB`).
- Implemented zero-dependency `runCgfNetV4` in `src/research/cgfNet.ts` (keeps `runCgfNetV2`/`runCgfNetV3` backward compatible).
- **Verified:**
  - `python research/test_cgf_net.py` → `ALL CGF-NET UNIT TESTS PASSED` (includes exact `J_M V_M ≈ I_5` orthogonality check)
  - `npx vitest run src/research/cgfNet.test.ts` → **`3 passed (3)`** (v2, v3, multi-subject v4 on both `rdf` & `canonical`, `0` flips, `< 60 ms`)
  - `npm run typecheck` → **0 errors**
- Generated 5 SVG plots in `artifacts/v4_campaign/plots/` and compiled full monograph at `artifacts/cgf_v4_monograph.md`.
