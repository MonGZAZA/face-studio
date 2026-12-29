# Stage I — 20-Frontier Deep Quantitative Diagnostic & Falsification Report (`v12_stage1_audit`)

- **Generated:** `2026-12-29T14:21:31.913394+00:00`
- **Compute:** Google Colab Pro `cuda` (`RDF-232`, 5-fold subject-disjoint `GroupKFold`, `seed=20261229`)
- **Triangle Flips Across Anchor + All 20 Frontiers:** **`0`** (PASS)
- **Leakage Self-Check:** **`PASS`** (hits: `0`)
- **Blind External Vault (`RDF-11`, `AST-Face`, `3dMDLab`, `Multiface`, `Pan Shot`):** **100% SEALED & UNTOUCHED**
- **Verdicts:** **`5` PROMOTE TO STAGE II** | **`15` PRUNE (FALSIFIED)**

---

## 1. Clean Reference Anchor (`Anchor-v11-Clean`)

| Metric | Value |
|---|---:|
| Stage-1 Whole / Nose RMSE (mm) | `8.928` / `4.168` |
| Full Whole RMSE (mm) | **`5.475`** |
| Full Nose RMSE (mm) | **`2.166`** |
| Continuous 5,023-Scan RMS (mm) | **`4.450`** |
| Ratios MAPE (`ref` / `bary` / `tgt`) | `9.79%` / `9.35%` / `4.50%` |
| Slopes (`tip` / `alar` / `perpTip`) | `0.334` / `0.772` / `0.137` |
| `perpTip` MAE (mm) | `1.77` |
| Nasofrontal Angle MAE (deg) | `6.23°` |
| Nasolabial Angle MAE (deg) | `30.76°` |
| Nasofacial Angle MAE (deg) | `3.22°` |
| Dorsal Linearity MAE (mm / deg) | `0.43 mm` / `0.76°` |
| Nasal Midline Asymmetry Slope / MAE | `0.751` / `0.77 mm` |
| Alar Asymmetry Slope / MAE | `0.269` / `1.60 mm` |
| `5! = 120` View-0 Permutation Std (mm) | **`0.1339 mm`** |
| Mean `alpha_null` / `alpha_gauge` / `g_wild` | `0.981` / `0.986` / `0.056` |

---

## 2. 20-Row Ranked Leaderboard (`F01`–`F20`)

| Rank | ID | Frontier | (1) Physical Signal / Residual Explained | (2) Clean `RDF-232` OOF `dW / dN / d5023` (10k 95% CI) | (3) Target Stress / Slope / Angle Gain | (4) Null Control | (5) Est. `ms` / `KB` | (6) Verdict |
|---:|---|---|---|---:|---|---|---:|---|
| 1 | **`F15`** | Two-Layer FSTT Prior & 3D Clinical Angles | NF=6.23->6.22° | NL=30.76->27.77° | NFa=3.22->3.20° | `-0.045` / `-0.028` / `-0.098` (W CI95 `[-0.053, -0.038]`) | perpTip MAE: 1.77->1.76 mm | NF -0.01° | NL -2.99° | **PASS** (Real dW=-0.045 vs shuffled-FSTT=-0.037 mm) | `0.3 ms` / `0.2 KB` | **`PROMOTE TO STAGE II`** |
| 2 | **`F06`** | Interior-Only Hinge Willmore Bending Energy | Apex Z MAE: Lap=1.79 mm vs Willmore=1.82 mm | `-0.003` / `-0.006` / `-0.001` (W CI95 `[-0.004, -0.003]`) | tipSlope delta=+0.003 | boundary verts masked=72 | **PASS** (Real d5023=-0.001 mm vs shuffled-mask=-0.000 mm) | `0.8 ms` / `0.0 KB` | **`PROMOTE TO STAGE II`** |
| 3 | **`F20`** | Differentiable Log-Det / Sym-Dirichlet Barrier | Exact 0 flips | mean shift=0.0000 mm | grad_finite=True | `-0.000` / `+0.000` / `+0.000` (W CI95 `[-0.000, +0.000]`) | Unbroken interior-point gradients=True vs post-hoc guard clipping | **PASS** (Finite nonzero gradient=True; exact 0 flips asserted) | `0.2 ms` / `0.0 KB` | **`PROMOTE TO STAGE II`** |
| 4 | **`F17`** | Intrinsic Curvature-Saddle & Geodesic Ratio | baryRef MAPE=9.35% -> geoCal=6.86% | `+0.000` / `+0.000` / `+0.000` (W CI95 `[+0.000, +0.000]`) | MAPE delta vs baryRef=-2.489 pp CI95 [-3.293, -1.683] (0.000 mm surface cost) | **PASS** (rawGeo=13.63% vs shuffled=14.96%) | `0.4 ms` / `0.0 KB` | **`PROMOTE TO STAGE II`** |
| 5 | **`F01`** | LTS Sim(3) Sync & S5 Karcher Mean | 120-perm std: 0.1337 -> 6.15e-14 mm | `+0.132` / `+0.214` / `+0.199` (W CI95 `[+0.114, +0.151]`) | k=1: -0.593 mm | k=2: -0.765 mm | permStd=6.15e-14 mm | **FAIL** (Karcher=7.267 vs random-weight null=7.259 mm; permStd=6.15e-14) | `1.8 ms` / `0.0 KB` | **`PROMOTE TO STAGE II`** |
| 6 | **`F04`** | Orthogonalized CMOS Rolling-Shutter Deshearing | RS recovery=-0.011 mm | Static drift=0.06457 mm | `-0.001` / `+0.002` / `-0.012` (W CI95 `[-0.003, +0.000]`) | Env-RS delta=-0.011 mm | static drift=0.06457 mm | noseAsymEat=0.01165 mm | **FAIL** (RS des=7.282 vs shuffled-row=7.303 mm; asymEat=0.01165 mm) | `0.5 ms` / `0.0 KB` | **`PRUNE (FALSIFIED)`** |
| 7 | **`F09`** | ISP LTM & Unsharp-Halo Weber De-Rendering | Nose n_z RMSE: ISP=0.0716 -> Weber=0.0765 | `+0.000` / `+0.000` / `+0.000` (W CI95 `[+0.000, +0.000]`) | Normal n_z RMSE delta=+0.0049 CI95 [0.0026, 0.0074] | has_rgb=0=0.00000 | **PASS** (Weber=0.0765 vs shuffled=0.0942) | `0.8 ms` / `0.0 KB` | **`PRUNE (FALSIFIED)`** |
| 8 | **`F10`** | Linearized Blue-vs-Red SSS Curvature/Normal | Nose H_k RMSE clean: gray=0.0799 -> SSS=0.0884 | `+0.000` / `+0.000` / `+0.000` (W CI95 `[+0.000, +0.000]`) | Clean dH=+0.0085 | Harsh dH=+0.0094 (detached 0.000 mm surface cost) | **PASS** (SSS=0.0884 vs shuffled-channel=0.1173) | `1.2 ms` / `24.0 KB` | **`PRUNE (FALSIFIED)`** |
| 9 | **`F11`** | Grazing 1/cos Vellus Asperity Rim Stripper | corr(1/cos, linear lum)=+0.1521 (shuf=-0.0019) | `+0.000` / `+0.000` / `+0.000` (W CI95 `[+0.000, +0.000]`) | Normal n_z RMSE delta=+0.0001 CI95 [-0.0002, 0.0004] | **FAIL** (corr real=+0.1521 vs shuf=-0.0019; dRMSE=+0.0001) | `0.3 ms` / `0.0 KB` | **`PRUNE (FALSIFIED)`** |
| 10 | **`F12`** | Nasal Cast-Shadow Sundial & Nostril AO | tip_proj MAE: base=1.89 -> clean=1.83 mm (harsh=1.85) | `+0.000` / `+0.000` / `+0.000` (W CI95 `[+0.000, +0.000]`) | Detached tipSlope: 0.237 -> 0.269 (harsh 0.285) | MAE -0.064 mm | **PASS** (Clean MAE=1.828 vs shuffled-shadow=1.903 mm) | `0.5 ms` / `0.1 KB` | **`PRUNE (FALSIFIED)`** |
| 11 | **`F13`** | Concave Two-Bounce R/B Interreflection | refRatio MAPE: base=7.07% -> RB=7.08% | `+0.000` / `+0.000` / `+0.000` (W CI95 `[+0.000, +0.000]`) | refRatio MAPE delta=+0.008 pp CI95 [-0.138, 0.158] | **PASS** (RB MAPE=7.082% vs shuffled=7.185%) | `0.3 ms` / `0.0 KB` | **`PRUNE (FALSIFIED)`** |
| 12 | **`F14`** | 3D Eyeball 12mm Rotation-Center Gaze Stabilizer | UNAVAILABLE_IN_CACHE (iris keys=['tr_hvid_px', 'tr_ipd_est_mm', 'tr_iris_conf', 'tr_pupil_ipd_px', 'tr_sids']; no 2D pupil-offset/gaze vector staged) | `+0.000` / `+0.000` / `+0.000` (W CI95 `[+0.000, +0.000]`) | Scalar HVID already pruned in v10; 2D gaze-offset vectors absent locally & on Drive | **FAIL** (Cannot falsify without staged per-view iris-center offsets (zero fabrication)) | `0.2 ms` / `0.0 KB` | **`PRUNE (FALSIFIED)`** |
| 13 | **`F16`** | Gravity-Pitch & Micro-Expr Nuisance Projector | Env-ExprPitch dW=+0.000 mm | Clean drift=+0.0000 mm | `+0.000` / `-0.000` / `+0.000` (W CI95 `[-0.000, +0.000]`) | Env-ExprPitch delta=+0.000 mm CI95 [-0.0, 0.0] | **FAIL** (ExprPitch proj=7.188 vs shuffled=7.275 mm) | `0.4 ms` / `0.0 KB` | **`PRUNE (FALSIFIED)`** |
| 14 | **`F03`** | Pre-Unwarp Barrel-Only k1 / Principal-Point Self-Calib | Wide k1_hat=0.000 (true -0.20) | Clean k1_hat=0.000 | `+0.000` / `-0.000` / `+0.000` (W CI95 `[-0.000, +0.000]`) | Wide-angle delta=+0.000 mm CI95 [-0.0, 0.0] | Clean FP=+0.000 mm | **FAIL** (k1 MAE=0.200 vs shuffled=0.200; clean FP drift=+0.000 mm) | `1.4 ms` / `0.0 KB` | **`PRUNE (FALSIFIED)`** |
| 15 | **`F18`** | Bilateral O(3) Even/Odd Basis Decomposition | Clean midline slope: 0.751 -> 0.751 | `+0.001` / `+0.001` / `+0.002` (W CI95 `[+0.000, +0.001]`) | DeviatedNose asym slope: 0.606 -> 0.941 | **FAIL** (Real dW=+0.001 vs shuffled-parity=+0.000 mm) | `0.3 ms` / `0.0 KB` | **`PRUNE (FALSIFIED)`** |
| 16 | **`F07`** | Weak-Perspective Trifocal Rim Curve Transfer | Mean nose edge mag=0.168 | has_rgb=0 diff=0.00000 mm | `+0.001` / `+0.012` / `+0.001` (W CI95 `[+0.000, +0.001]`) | Real dNose=+0.012 mm | has_rgb=0 fallback exact 0.00000 mm | **PASS** (Real dNose=+0.012 vs shuffled-edge=+0.016 mm) | `1.1 ms` / `0.0 KB` | **`PRUNE (FALSIFIED)`** |
| 17 | **`F05`** | Koenderink Apparent-Contour Horizon-Sliding | Nose grazing err=7.36 mm | tipSlide=+14.83 | alaSlide=+1.74 mm | `+0.014` / `+0.162` / `-0.149` (W CI95 `[+0.000, +0.028]`) | tipSlope delta=+0.008 | zero-mean centered OOF (no b_reg double-sub) | **FAIL** (Real dW=+0.014 mm vs shuffled-incidence=+0.005 mm) | `0.7 ms` / `0.4 KB` | **`PRUNE (FALSIFIED)`** |
| 18 | **`F02`** | Anisotropic Contour-Tangent 2x2 Precision | Stage-1 delta=+0.273 mm vs iso | `+0.046` / `+0.129` / `+0.079` (W CI95 `[+0.020, +0.072]`) | Stage-1 whole=+0.273 mm | shuffled=+0.164 mm | **FAIL** (Real S1=+0.273 mm vs shuffled-angle=+0.164 mm) | `2.4 ms` / `3.6 KB` | **`PRUNE (FALSIFIED)`** |
| 19 | **`F08`** | Unrolled 3-Step GN + Linear Shading Azimuth | Clean dW=+0.061 mm | Selfie dW=+0.119 mm | `+0.061` / `+0.022` / `+0.280` (W CI95 `[+0.039, +0.083]`) | Env-Selfie GN delta=+0.119 mm | **FAIL** (Real dW=+0.061 vs shuffled-shading=+0.059 mm) | `0.9 ms` / `0.0 KB` | **`PRUNE (FALSIFIED)`** |
| 20 | **`F19`** | NIS-Calibrated Per-Subject SURE Shrinkage | Clean dW=+0.073 mm | d5023=+0.225 mm | `+0.073` / `+0.072` / `+0.225` (W CI95 `[+0.053, +0.093]`) | vs fixed tau=0.05: dW=+0.073 mm CI95 [0.053, 0.093] | **FAIL** (Real dW=+0.073 vs shuffled-variance=+0.066 mm) | `0.2 ms` / `0.0 KB` | **`PRUNE (FALSIFIED)`** |
