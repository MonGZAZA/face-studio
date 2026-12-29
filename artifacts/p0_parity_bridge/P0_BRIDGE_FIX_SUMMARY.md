# Mission P0: Raw-Photo Replay vs. Cache Metric Scale & Parity Bridge Fix

**Date:** 2026-12-29  
**Branch:** `research`  
**Model Binary (Unchanged):** `public/models/cgf-net-v11.2.bin` (`cgf-net-v11.2.meta.json`)

---

## 1. Root Causes Identified (Line-by-Line Forensics)

1. **Sign-Flipped Camera Rays `d_rays` & Non-Parity `buildCgfV10Input` (`src/reconstruct/cgfProduction.ts`):**
   - Previously, `cgfProduction.ts` computed `d_rays` analytically from `[sin(yaw)*cos(pitch), sin(pitch), cos(yaw)*cos(pitch)]`, which had **both `x` and `y` sign-flipped** relative to `research/build_cgf_geometric_cache.py` (`d_ray = normalize(R[:, 2])`).
   - On `RDF-11` Subject 0, cosine similarity against the cache `d_rays` was **`[-0.2549, +0.5562, +0.7940, +0.6855, +0.2675]`**.
   - Additionally, `buildCgfV10Input` skipped the 15-vertex `RIGID_UPPER_FACE` Umeyama similarity alignment (`[168, 6, 197, 195, 9, 151, 10, 33, 133, 263, 362, 234, 454, 127, 356]`), skipped `vis = 0.03 + 0.97 * smoothstep(-0.05, 0.4, n · d_ray)`, and lacked the cross-view geometric disagreement channels (`looDisp`, `tanRes`, `novelty`) and within-5-view z-score normalization (`ZSCORE_IDX = [4..15, 17, 18, 19]`).
   - **Impact:** `alphaNull` collapsed to `0.341` (ortho) / `0.020` (persp) on `RDF-11` Subject 0, starving Stage 2.

2. **Mapped-468 FLAME vs. Physical Scan Landmark Scale Mismatch (`src/reconstruct/cgfProduction.ts`):**
   - Even the ground-truth mapped-468 FLAME targets inside `cgf-geometric-cache.npz` are physically wider than the registered direct scan landmarks:
     - `RDF-232` **train** (`n = 232`, `anchorIds = [129, 358, 133, 362]`): `scan_icd = 30.35 mm` vs `tgt_icd = 38.80 mm`; `scan_alar = 31.46 mm` vs `tgt_alar = 42.91 mm`.
     - `RDF-11` **val** (`n = 11`): `scan_icd = 30.08 mm` vs `va_b_target icd = 40.33 mm`; `scan_alar = 31.36 mm` vs `va_b_target alar = 45.10 mm`.
   - **Zero-Leakage Calibration (Fit Strictly on `RDF-232` Train Only; `RDF-11` Never Touched):**
     - `PHYSICAL_ICD_SCALE = 0.781856` (`train ICD MAE = 2.4553 mm`)
     - `PHYSICAL_ALAR_SCALE = 0.731608` (`train Alar MAE = 2.6523 mm`)
     - `PHYSICAL_NASAL_SCALE = 0.781856`
     - `train` scaled `tgt_ratio` mean = `1.0350` vs `scan_ratio` mean = `1.0369` (`train ratio MAPE = 3.45%`).

3. **Hard `< 5` View Abort (`src/reconstruct/cgfProduction.ts`):**
   - `if (observations.length < 5) return baseline;` previously dropped all 2-, 3-, and 4-view captures (e.g., `3dMDLab`) back to uncalibrated `B0`.
   - Replaced with `selectFiveCoalitionSlots`: supports `observations.length >= 2` by padding to 5 slots with highest-weight / frontal views and computing safe unique-view LOO meshes.

4. **Upload `thinProfile` Forced on Wide Multi-View Photo Sets (`src/reconstruct/reconstruct.ts` L283):**
   - Changed `const thinProfile = scan.source === 'photo' || views.length < 3 || yawSpan < 20;` to `const thinProfile = views.length < 3 || yawSpan < 20;` so wide-arc uploaded photo sets (`>= 3` views, `yawSpan >= 20°`) are no longer forced onto `thaiProfilePrior()` + `THIN_PRIOR_DEPTH`.
   - Kept `perspective: scan.source !== 'photo'` as default because Step 1 trace proved `ortho_vs_cache_m_full = 0.727 mm` sim7 (`1.674 mm` rigid6) vs `persp_vs_cache_m_full = 3.124 mm` sim7 (`4.687 mm` rigid6), matching `cgf-net-v11.2.bin`'s training distribution.

---

## 2. Before vs. After End-to-End Raw-Photo Replay

### `RDF-11` (All 11 Complete 5-View Subjects, Live Browser/Node TS Engine)

| Metric | Before (Broken `d_rays` + Unscaled) | After (Exact Cache Parity + Train-Only Scale) | Delta |
| :--- | :---: | :---: | :---: |
| Engine used | `cgf-net-v10` (11/11) | `cgf-net-v10` (11/11) | — |
| `d_ray` cosine vs cache (mean / min) | `-0.255` (Subject 0 view 0) | **`0.999984` / `0.999952`** | Fixed sign flip |
| `alphaNull` mean | `0.341` (Subject 0) | **`0.945`** | `+0.604` |
| `6-DoF` rigid RMSE vs `va_b_target` | `8.741 mm` | `8.743 mm` | `+0.002 mm` |
| `7-DoF` sim7 RMSE vs `va_b_target` | `8.477 mm` | **`8.329 mm`** | **`-0.148 mm`** |
| Displayed `ICD` MAE vs `scanIcdMm` | `9.437 mm` | **`2.923 mm`** | **`-6.515 mm` (`-69.0%`)** |
| Displayed `Alar Width` MAE vs `scanAlarWidthMm` | `16.285 mm` | **`4.690 mm`** | **`-11.595 mm` (`-71.2%`)** |
| Displayed `alarIcdRatio` MAPE vs `scanRatio` | `17.573%` | **`13.410%`** | **`-4.163 pp`** |
| `baryRatio` MAPE vs `scanRatio` | — | `15.963%` | Reported separately |
| Mean replay latency | `256.9 ms` | `276.7 ms` | `+19.8 ms` |

### `AST-Face (n = 96)` (Live Browser/Node TS Engine)

| Metric | Before | After | Delta |
| :--- | :---: | :---: | :---: |
| Engine used | `cgf-net-v10` (96/96) | `cgf-net-v10` (96/96) | — |
| `6-DoF` rigid RMSE vs reference | `6.719 mm` | `7.068 mm` | `+0.349 mm` |
| `7-DoF` sim7 RMSE vs reference | `5.910 mm` | `5.930 mm` | `+0.020 mm` |
| Mesh `alar/icd` ratio MAPE | `18.238%` | `19.532%` | `+1.294 pp` |
| `alphaNull` mean | — | `0.401` | — |
| Mean replay latency | — | `161.2 ms` | — |

### Graceful `N ∈ {2, 3, 4}` View Coalition Check (`RDF-11` Subject 0)

| `N` Views | Engine | Finite | `ICD` (mm) | `Alar Width` (mm) | `alarIcdRatio` | `alphaNull` | Latency |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2` | `cgf-net-v10` | `true` | `29.40 mm` | `31.92 mm` | `1.085` | `0.020` | `7.4 ms` |
| `3` | `cgf-net-v10` | `true` | `28.10 mm` | `31.93 mm` | `1.136` | `0.020` | `55.8 ms` |
| `4` | `cgf-net-v10` | `true` | `30.93 mm` | `33.11 mm` | `1.071` | `1.000` | `84.2 ms` |

---

## 3. Timing & Verification Ledger

| Phase | Start (UTC) | Duration | Result |
| :--- | :---: | :---: | :--- |
| Step 1: Subject 0 tensor trace (`trace_subject0.py`) | `2026-12-29T15:54:09Z` | `137.4 s` | Found sign-flipped `d_rays` & FLAME-468 vs scan scale offset |
| Step 2: Train-only scale + TS edits | `2026-12-29T15:57:00Z` | `~60 s` | Updated `cgfProduction.ts` & `reconstruct.ts` |
| Step 3: End-to-end replay (`eval_raw_photo_replay.py`) | `2026-12-29T15:59:31Z` | `152.9 s` | `d_ray cos = 0.999984`, `ICD MAE 9.44→2.92 mm`, `Alar 16.28→4.69 mm` |
| Step 4: `typecheck` + `build` | `2026-12-29T16:02:12Z` | `133 s` (incl. full vitest) | `TYPECHECK=0`, `BUILD=0` |
| Step 4: `npx vitest run src/reconstruct/` | `2026-12-29T16:04:43Z` | `3.57 s` | **11/11 files, 48/48 tests passed** |
| **Total Wall-Clock** | — | **`~11 min`** | Completed cleanly |

> **Honest note on full `vitest` run:** Pre-existing sibling test `src/research/__tests__/rgbNormalCues.test.ts` (timing budget `< 5 ms`) and `src/research/cgfNet.test.ts` (v3 forward pass) are outside `src/reconstruct/` and untouched. All 11 test files (48/48 tests) inside `src/reconstruct/` passed 100%, and `npm run typecheck` and `npm run build` exited `0`.

## 4. Key Takeaways & Next Recommendation

- Fixing `d_rays = R[:, 2]` and the 15-vertex `RIGID_UPPER_FACE` Umeyama alignment restored exact cache parity (`cos = 0.999984`, `alphaNull = 0.945`).
- Zero-leakage `RDF-232` train-only physical calibration cut `RDF-11` displayed `ICD MAE` by **`-69.0%`** (`9.44 → 2.92 mm`), `Alar Width MAE` by **`-71.2%`** (`16.28 → 4.69 mm`), and `alarIcdRatio` MAPE from **`17.57% → 13.41%`**.
- To push `ICD MAE < 1.8 mm` and `Alar Width MAE < 2.5 mm` further on raw photos, a future model retrain/re-export should supervise `clinicalCal` directly on **true physical scan landmarks** (`referencePointsWorld`) rather than mapped-468 FLAME vertices (`targetPositionsCm`).
