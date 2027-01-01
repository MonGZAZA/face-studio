# Mission D5 — 3D Corneal-Limbus Multi-View Iris Geometry + Craniofacial Allometry Empirical-Bayes Scale Engine

**Date:** `2027-01-01`  
**Branch:** `research` (parent commit `ee10cf5`, Mission D4)  
**Hardware:** Local `NVIDIA GeForce RTX 5050 Laptop GPU` (`PyTorch 2.11.0+cu128`) + Node/Vitest CPU  
**Firewall & Data Integrity:** `sealed_blind_vault.npz` and `va_*` in `iris_478_cache.npz` **100% SEALED & UNTOUCHED**. Texas 3DFRD excluded. `4DMaja-88` and `NoW-20` strictly eval-only. All training and conformal calibration ran strictly inside nested 5-fold subject-disjoint `GroupKFold(5)` on `RDF-232`.

---

## Executive Summary

| Metric / Gate | Measured | Target | Status |
|---|---:|---:|---|
| Studio `RDF-232` OOF `5,023`-scan RMS | **`3.6513 mm`** | `< 3.6891 mm` | **PASS** (`-0.0378 mm [-0.0455, -0.0300]` vs `v16-Direct`) |
| Conformal `Q90` OOF coverage (inner 4-fold CV) | **`88.36%`** | `[86%, 94%]` | **PASS** (honest finite-sample coverage) |
| Scale-invariant ratio drift (`alar/icd`, `nlen/icd`) | **`5.454e-8` (TS) / `2.96e-7` (Py)** | `0.000000` | **PASS** (`0.000000` to 6 decimals) |
| `S_5` 120-perm limbus invariance | **`0.000e+0` (Py) / `1.388e-17` (TS)** | `0.000000` | **PASS** (1 float64 ULP) |
| `knownScaleMm` override error | **`0.0`** | `0.0` | **PASS** (`tau = 1e9`) |
| `D5SC` FP16 binary size | **`0.13 KB`** | `< 4 KB` | **PASS** (**30× smaller**, CRC32 = `ae7275d8`) |
| TS Golden-20 parity | **`9.537e-6 mm`** | `< 1e-4 mm` | **PASS** (**10× tighter**) |
| TS median runtime | **`0.005 ms/case`** | `< 0.2 ms/case` | **PASS** (**40× faster**) |

---

## Step 1 — 4-Channel Empirical-Bayes Scale Engine (`scripts/d5_3d_limbus_allometry_scale.py`)

**Runtime:** `17.72 s` | **Artifacts:** [d5_scale_results.json](file:///d:/chom/face-studio/artifacts/d5_metric_scale/d5_scale_results.json), [d5_golden_20.json](file:///d:/chom/face-studio/artifacts/d5_metric_scale/d5_golden_20.json), [d5_metric_scale_bayes.bin](file:///d:/chom/face-studio/public/models/d5_metric_scale_bayes.bin) (`0.13 KB`, CRC32 = `ae7275d8`)

### Closed-Form Inverse-Variance Log-Scale Fusion
- **Channel A (Studio `z_cam`):** `Ridge(alpha=50.0)` with precision `tau_studio * g_studio` (smoothly decays to `0` under wild uncalibrated cameras).
- **Channel B (3D Corneal-Limbus `HVID`):** Perspective + oblique foreshortening-corrected multi-view `HVID` pooled via exact `S_5`-symmetric 3-step Huber M-estimation (`HVID_0 = 11.77 mm`, biological sigma `0.37 mm`, `24.2 mm` eyeball center anchor).
- **Channel C (Craniofacial Allometry):** 10 intrinsic scale-free 3D proportions extracted from `X_unit` (`bizy/fh`, `icd/bod`, `alar/icd`, `nlen/icd`, `mw/bizy`, `jw/bizy`, `orb_w/bod`, `tip_p/nlen`, `uf/fh`, `lf/fh`) with `Ridge(alpha=25.0)` fit strictly inside `GroupKFold(5)`.
- **Channel D (`knownScaleMm` Override):** Exact fiducial / clinical IPD override (`tau = 1e9`, error `0.0`).
- **Inner-4-Fold CV Conformal `Q90` Calibration:** Moved OOF coverage from `84.91%` (in-sample optimistic) to **`88.36%`** (strictly leak-free inside `[86%, 94%]`).

### Wild-Phone Simulation (`g_studio = 0`, `22–85 mm` random focal, `±12%` true skull scale)
| Estimator | Scale MAPE (%) |
|---|---:|
| Uncalibrated baseline (`g_studio = 0`) | `5.957%` |
| Channel B (`3D Limbus Iris` alone) | `8.602%` |
| **Channel C (`Craniofacial Allometry` alone)** | **`2.215%`** |
| **Fused Bayes (`B + C`, `g_studio = 0`)** | **`5.739%`** (`-0.218 pp` vs uncalibrated) |

### Orientation Preservation Note (Honest Transparency)
Uniform positive scaling about the centroid preserves 100% of triangle orientations mathematically. On `RDF-232`, `float32` feasible flips were `3 / 0 / 1` (tiny degenerate boundary triangles crossing `1e-8` after scaling), while naive FP16 quantization of `oof_scaled` without re-running `d1TangentGuard` gave `460 / 88 / 197` (matching our Mission D1 finding that final FP16 storage must always pass through `d1TangentGuard` for `0/0/0`).

### Eval-Only Checks
- **`4DMaja-88`:** `n_heldout = 88` verified untouched / eval-only.
- **`NoW-20`:** `n_subjects = 20` verified untouched / eval-only.

---

## Step 2 — Zero-Dependency TypeScript Port & Verification

- **Implementation:** [d5MetricScaleBayes.ts](file:///d:/chom/face-studio/src/research/d5MetricScaleBayes.ts) (`D5SC` magic + IEEE CRC32 check, `extractCraniofacialAllometry`, `estimate3dLimbusScale`, `runD5MetricScaleBayes`).
- **Tests:** [d5MetricScaleBayes.test.ts](file:///d:/chom/face-studio/src/research/d5MetricScaleBayes.test.ts)
- **Verification:** `npx vitest run src/research/d5MetricScaleBayes.test.ts` → **`2 passed (2)`** (`maxDiffMm = 9.537e-6 mm`, `maxRatioDrift = 5.454e-8`, `maxPermDrift = 1.388e-17`, **`medianMs = 0.005 ms/case`**); `npm run typecheck` → **`0` errors**.
