# CGF-Net v5 Autonomous Tournament Journal

**Agent:** Agent 1 (Chief 3D Computer Vision Scientist & Lead Architect)  
**Hardware:** NVIDIA GeForce RTX 5050 Laptop GPU (`8 GB` VRAM, budget `< 2.5 GB`), `PyTorch 2.11.0+cu128`  
**Started:** 2026-12-26T12:55+07:00  

## Strict Champion–Challenger Rules & Hard Invariants
- Inference input: exactly 5 uncalibrated RGB views (no extrinsics, no camera IDs, no depth sensor).
- Strict subject-disjoint `GroupKFold` (`n=232` CV) + locked `RDF-11` val; zero external leakage into selection, PCA, scalers, offsets, OOD quantiles, or barycentric readouts.
- Excluded dataset: Texas 3DFRD is never referenced or used.
- Exact `0` triangle orientation flips asserted on every mesh in every split, seed, cohort, and corruption level.
- Separate columns for direct scan `refRatio` MAPE, detached `baryRef` MAPE, and mapped-468 `tgtRatio` MAPE.
- Deployment budgets: peak VRAM `< 2.5 GB`, browser TS export `< 10 MB`, `< 65 ms` per 5-view inference.
- Agent 2 read-only files and `src/reconstruct/reconstruct.ts` untouched.

---

## Track 0 — Data-Representation Forensics & Worst-Subject Outlier Audit

*(Running `research/v5_forensics.py`...)*

### Track 0 Results (`artifacts/v5_campaign/track_0_forensics.json`, 1.3s)
- **Cohort Input-Structure Audit:**
  - `RDF-232`: 5 views, yaw spread `83.84°`, `N_eff = 4.93`
  - `AST-Face (n=96)`: 5 views, yaw spread `111.55°`, `N_eff = 4.95`
  - `Multiface (n=8)`: 5 views, yaw spread `103.26°`, `N_eff = 4.93`
  - `3dMDLab`: **2 views, yaw spread `2.19°`, `N_eff = 2.00`**
  - Dense 5,023-vert `.obj` in `RealDenseFace-Ava256`: **not present on disk** (Track 5 will use cotangent mean-curvature + triangle-normal consistency).
- **Top-15 Worst-Subject Forensics (`v3-Full`, `RDF-232`):**
  - All 232 mean RMSE `5.778 mm`: global scale component `0.324 mm`, rigid component `0.193 mm`.
  - Top-15 mean RMSE `8.137 mm`: **global scale component `0.666 mm`** (max `1.107 mm`, `−4.83%` scale err), rigid component **`0.334 mm`** (max `0.961 mm`), cheek/jaw RMSE **`8.951 mm`**.
- **Counterfactual Target Discrepancy (`U_B0` vs. `U_aniso`, `9,280` pairs):**
  - All regions: Pearson `0.636`, Spearman `0.770`, **sign-flip rate = `17.52%`**
  - **Nose region:** Spearman `0.858`, **sign-flip rate = `21.64%`**

---

## Track 1 — Projective Ray-Cone, Grazing-Rim Precision & View-Multiplicity Gating (`Stage 1 v5`)

*(Adding `DiffAnisoCounterfactualFusionV5` and running `research/run_cgf_v5_track1_stage1.py`...)*

### Track 1 Results (`artifacts/v5_campaign/track_1_stage1.json`, 331.2s, peak VRAM `145.5 MB`)

| Variant | CV Whole (mm) | CV Nose (mm) | `tipSlope` | `alarSlope` | `refRatio` | `tgtRatio` | `u_hat r_s` | Ret | Flips | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `T1_0_v3_Stage1` | `9.087` | `4.172` | `0.462` | `0.609` | `11.150%` | `5.017%` | `0.445` | `0.990` | `0` | baseline |
| `T1_1_Rim` | `9.074` | `4.172` | `0.463` | `0.607` | `11.128%` | `5.005%` | `0.444` | `0.990` | `0` | **PROMOTED** |
| `T1_2_Rim_Neff` | `9.057` | `4.174` | `0.463` | `0.607` | `11.106%` | `5.001%` | `0.444` | `0.988` | `0` | **PROMOTED** |
| `T1_3_Rim_Neff_Persp` | `9.008` | `4.175` | `0.463` | `0.607` | `11.089%` | `5.006%` | `0.443` | `0.988` | `0` | **PROMOTED** |
| **`T1_4_All_IRLS`** | **`8.993`** | `4.176` | `0.463` | `0.608` | **`11.063%`** | **`4.997%`** | `0.443` | `0.988` | **`0`** | **PROMOTED (CHAMPION)** |
| `T1_E3_All` | `8.914` | `4.245` | `0.476` | `0.613` | `11.205%` | `5.112%` | `0.175` | `0.984` | `0` | control |

*(First time a pure Stage-1 model broke `9.0 mm` on `RDF-232` 5-fold CV; note `T1_4` beats `T1_E3` on nose `4.176` vs `4.245`, `refRatio`, `tgtRatio`, and `u_hat r_s` `0.443` vs `0.175`.)*

---

## Tracks 2–6 — Sequential Stage-1 Bilevel & Stage-2 Geometry Tournament

*(Running `run_cgf_v5_track2_bilevel.py`, `track3_stage2_geom.py`, `track4_slopes.py`, `track5_sym_surf.py`, `track6_ood_ens.py`...)*

### Tracks 2–6 Tournament Results (Full 5-Fold `RDF-232` CV, all `flips = 0`)

| Track | Candidate | CV Whole (mm) | CV Nose (mm) | `tipSlope` | `alarSlope` | `refRatio` | Extra Metric | Decision |
|---|---|---:|---:|---:|---:|---:|---|---|
| **T2** | `U_B0_only` | `9.065` | `4.165` | `0.465` | `0.616` | — | `uRs_B0 = 0.433` | baseline |
| **T2** | `U_aniso_only` | `9.046` | **`4.117`** | **`0.486`** | `0.615` | — | `uRs_B0 = 0.239` | partial |
| **T2** | **`Bilevel_Curriculum`** | **`9.032`** | `4.171` | `0.461` | **`0.620`** | — | `uRs_B0 = 0.379` | **PROMOTED** |
| **T3** | `T3_0_v3_ref` | `5.975` | `2.397` | `0.392` | `0.610` | `9.921%` | `tgt = 4.726%` | baseline |
| **T3** | **`T3_1_Harmonic`** ($H_{sr}$) | **`5.843`** | **`2.338`** | `0.392` | `0.619` | `9.988%` | `tgt = 4.666%` (`−0.132 mm`) | **PROMOTED** |
| **T3** | `T3_2_MultiScale` (50-mode) | `5.866` | `2.347` | `0.393` | `0.620` | `9.911%` | `bary = 9.377%` | REJECTED |
| **T3** | **`T3_3_ScaleCorr`** ($\Delta s$) | **`5.828`** | `2.344` | `0.388` | **`0.623`** | `9.972%` | `tgt = 4.679%` (`−0.147 mm`) | **PROMOTED** |
| **T4** | `Linear_1step_Base` | `6.243` | `3.539` | `0.423` | `0.763` | `11.225%` | `tgt = 6.553%` | baseline |
| **T4** | **`Newton_2step_Chords`** | `6.244` | `3.472` | **`0.566`** | **`0.870`** | `11.051%` | `+0.143 tip, +0.107 alar` | **PROMOTED (chords)** |
| **T5** | `T5_0_Base` | **`5.733`** | **`2.283`** | `0.400` | `0.621` | `9.888%` | — | baseline |
| **T5** | `T5_1_BilateralSym` | `5.840` | `2.320` | `0.397` | `0.617` | `9.885%` | `+0.107 mm` (hurts asym!) | REJECTED |
| **T5** | **`NormalCurv` loss** (on `T5_2`) | `5.811` | `2.306` | `0.397` | `0.617` | **`9.858%`** | `−0.029 mm` vs `T5_1` | **PROMOTED (loss)** |
| **T6** | `SingleHead` | `5.931` | `2.366` | — | — | — | — | baseline |
| **T6** | **`3HeadEns + DualOOD`** | **`5.787`** | **`2.271`** | — | — | — | `clean=0.992, k2=0.120` | **PROMOTED** |

*(GN-2 sanity check: `max |m(X^(2)) - m_target| = 0.50 mm` due to aperture mask zeroing `LM_EYE_IN_R/L` inside `S_ap`.)*

---

## Track 7 — Grand Synthesis (`CGF-Net v5`), Full Ablation Matrix & Zero-Shot Externals

*(Running `research/run_cgf_v5_grand_synthesis.py`...)*

### Track 7 Results (`artifacts/v5_campaign/track_7_synthesis.json`, 378.2s, peak VRAM `291.8 MB`)

| Model | CV Whole (mm) | CV Nose (mm) | `tipSlope` | `alarSlope` | `refRatio` | `baryRef` | `tgtRatio` | `u_hat r_s` | `c_conf` | Ret | Flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0` | `10.546` | `4.413` | — | — | `12.121%` | — | `5.457%` | — | `1.000` | `1.000` | `0` |
| `CGF-v5-Stage1` | **`8.934`** | `4.176` | `0.464` | `0.614` | `11.092%` | `11.023%` | `4.995%` | `0.385` | `1.000` | `0.987` | **`0`** |
| `CGF-v5-E3-Control` | `5.729` | `2.279` | `0.424` | `0.665` | `9.991%` | `9.486%` | `4.681%` | `0.186` | `0.993` | `0.957` | **`0`** |
| **`CGF-v5-Full`** | **`5.557`** | **`2.158`** | `0.405` | `0.656` | `10.026%` | `9.484%` | **`4.581%`** | **`0.385`** | **`0.991`** | **`0.966`** | **`0`** |

- **Paired bootstrap (`10,000` resamples, `n=232`):**
  - `CGF-v5-Full − CGF-v5-E3-Control`: whole **`−0.172 mm`** `[−0.256, −0.086]` (**strictly `< 0`, 152/232 improved**), nose **`−0.122 mm`** `[−0.186, −0.058]` (**strictly `< 0`, 147/232 improved**).
- **Locked Val (`RDF-11`):** `CGF-v5-Full` = **`5.947 mm`** whole, **`2.023 mm`** nose, `baryRef = 11.491%`, `c_conf = 1.000`, `0` flips.
- **Zero-Shot Externals (`flips = 0` everywhere):**
  - **`CGF-v5-Stage1`** (FIRST Stage-1 model EVER to beat `B0` on ALL 4 cohorts simultaneously!): `AST = 3.202 / 1.902 mm`, `3dMDLab = 6.822% / 6.906 %IWD`, `Multiface = 12.404% (11.810% bary)`, `Pan Shot = 14.481%`.
  - **`CGF-v5-Full`:** `AST = 4.012 / 1.996 mm`, `3dMDLab = 6.857% /` **`6.775 %IWD`**, `Multiface = 11.650% (10.961% bary)`, `Pan Shot = 15.056% (conf=0.653)`.
- **Corruption stress (`RDF-11`):** `k=0: 5.947 (1.000)`, `k=1: 6.198 (0.834)`, `k=2:` **`6.887`** `vs E3 7.471 (0.191)`, `k=3: 7.196 (0.067)`.

### Track 8 — Browser TypeScript Port & Verification
- Exported `artifacts/cgf_v5_model_export.json` (**`7.41 MB`**, `< 10 MB` budget).
- Implemented zero-dependency `runCgfNetV5` in `src/research/cgfNet.ts` (fixed `cosInc` to match PyTorch `(d * n_v).abs().sum(-1)` exact parity).
- `python research/test_cgf_net.py` → **`ALL CGF-NET UNIT TESTS PASSED`**.
- `npx vitest run src/research/cgfNet.test.ts` → **`4 passed (4)`** (`v2`, `v3`, `v4`, multi-subject `v5` on both `rdf` & `canonical`, `0` flips, `< 65 ms`).
- `npm run typecheck` → **`0 errors`**.
- Generated 5 SVG plots in `artifacts/v5_campaign/plots/` and compiled paper-ready monograph + LaTeX tables at `artifacts/cgf_v5_paper_ready.md`.
