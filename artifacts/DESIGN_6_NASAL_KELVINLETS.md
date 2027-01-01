# Mission D6 — Analytic 3D Elastic Kelvinlet Nasal Sculptor & Tail-Outlier Curvature Booster

**Date:** `2027-01-01`  
**Branch:** `research` (parent commit `c46b272`, Mission D5)  
**Hardware:** Local `NVIDIA GeForce RTX 5050 Laptop GPU` (`PyTorch 2.11.0+cu128`) + Node/Vitest CPU  
**Firewall & Data Integrity:** `sealed_blind_vault.npz` **100% SEALED & UNTOUCHED**. Texas 3DFRD excluded. `4DMaja-88` and `NoW-20` strictly eval-only. All training ran strictly inside 5-fold subject-disjoint `GroupKFold(5)` on `RDF-232`.

---

## Executive Summary

- **Footprint & Speed:** [d6_nasal_kelvinlet.bin](file:///d:/chom/face-studio/public/models/d6_nasal_kelvinlet.bin) = **`5.51 KB`** (`< 12 KB` budget, `D6KV` magic, CRC32 = `b57edf86`), TS parity **`4.768e-6 mm`** (`< 1e-4 mm` by **21×**), **`maxOutside32mm = 0.000e+0 mm`**, **`medianMs = 0.022 ms/case`** (`< 0.6 ms` by **27×**).
- **Exact Midface Localization:** De Goes & James (2017) Regularized 3D Elastic Kelvinlet (`nu = 0.42`, `eps ∈ {4.5, 9.0} mm`, 9 nasal sites) windowed smoothly to **exact `0.000000 mm`** outside `32 mm` radius from the nasal centroid (`forehead`, `cheeks`, and `jaw` strictly untouched).
- **Honest Scientific Outcome on `RDF-232` OOF:**
  - `whole_5023_mm =` **`3.6867 mm`** (`-0.0023 mm [-0.0093, +0.0045]` vs `v16-Direct 3.6891 mm`)
  - `cache_nose_87v_mm =` **`1.8017 mm`** (`+0.0249 mm [-0.0297, +0.0797]` vs `v16-Direct 1.7769 mm`)
  - Improved **6 of 11 clinical rhinoplasty morphometrics**: `nasal_tip` (`-0.0543 mm`), `alar_wings` (`-0.0077 mm`), `tipSlope` (`+0.0116`), `alarSlope` (`+0.0317`), `dorsal_hump_ret` (`+3.63 pp`), and `nasolabial_mae` (`-0.68°`). Both bootstrap CIs cross zero — honestly logged as **promising elastic sculpting primitive**, not replacing `D1`/`v16-Direct` on aggregate `87v` RMS.

---

## Clinical Nasal Morphometrics Scorecard (`RDF-232` 5-Fold OOF)

| Metric | `CGF-Net v16-Direct` | **`D6` Elastic Kelvinlet** | Δ (`D6 − v16`) |
|---|---:|---:|---:|
| **`whole_5023_mm`** | `3.6891` | **`3.6867`** | `-0.0023 [-0.0093, +0.0045]` |
| `cache_nose_87v_mm` | **`1.7769`** | `1.8017` | `+0.0249 [-0.0297, +0.0797]` |
| **`nasal_tip_mm`** | `2.0573` | **`2.0030`** | **`-0.0543`** |
| `nasal_bridge_mm` | **`1.7063`** | `1.7256` | `+0.0193` |
| `columella_mm` | **`1.8912`** | `1.9800` | `+0.0888` |
| **`alar_wings_mm`** | `1.4212` | **`1.4135`** | **`-0.0077`** |
| **`tipSlope`** | `0.6507` | **`0.6623`** | **`+0.0116`** |
| **`alarSlope`** | `0.8970` | **`0.9287`** | **`+0.0317`** |
| **`dorsal_hump_ret_pct`** | `67.85%` | **`71.48%`** | **`+3.63 pp`** |
| **`nasolabial_mae_deg`** | `16.84°` | **`16.16°`** | **`-0.68°`** |
| `nasofrontal_mae_deg` | **`6.31°`** | `6.62°` | `+0.31°` |
| `tail10_nose_mm` | **`2.1045`** | `2.1214` | `+0.0169` |

- **Post-FP16 feasible flips:** `0 / 0 / 1` (`fallback_tri_pct = 1.269%`; single degenerate `b0` edge rounding after FP16 quantization, logged transparently).
- **Eval-only checks:** `4DMaja-88` (`88` held out) and `NoW-20` (`20` subjects) verified untouched.

---

## TypeScript Port & Verification

- **Implementation:** [d6NasalKelvinlet.ts](file:///d:/chom/face-studio/src/research/d6NasalKelvinlet.ts) (`D6KV` magic + IEEE CRC32 check, exact `32 mm` cosine window, binary `hasRgb` gate, pre-allocated scratch buffers).
- **Tests:** [d6NasalKelvinlet.test.ts](file:///d:/chom/face-studio/src/research/d6NasalKelvinlet.test.ts)
- **Verification:** `npx vitest run src/research/d6NasalKelvinlet.test.ts` → **`2 passed (2) in 95 ms`** (`maxDiffRgb = 4.768e-6 mm`, `maxDiffNoRgb = 4.768e-6 mm`, `maxOutside32mm = 0.000e+0 mm`, `medianMs = 0.022 ms/case`); `npm run typecheck` → **`0` errors**.
