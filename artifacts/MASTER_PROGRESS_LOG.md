# Face Studio — Master Research Progress Log (`CGF-Net v12-Apex`)

- **Branch:** `research` (aligned with `research/accuracy-noncommercial`)
- **Primary Compute:** Google Colab Pro `NVIDIA L4` (`22.03 GB` VRAM)
- **Blind External Vault (`RDF-11`, `AST-Face n=96`, `3dMDLab 8 scans`, `Multiface n=8`, `Pan Shot n=15`):** **100% SEALED & UNTOUCHED across Stages I–III**
- **Excluded Dataset:** Texas 3DFRD (permanently excluded)

---

## Timeline & Runtime Summary

| Stage | Commit | L4 GPU Compute (s) | Key Outcome | Flips |
|---|---|---:|---|---:|
| **Stage I** (`F01`–`F20` Audit) | `ddd8d42` | `305.2` | `Anchor-v11-Clean` (`5.475 / 2.166 / 4.450 mm`); **5 promoted** (`F01, F06, F15, F17, F20`), **15 pruned** | `0` |
| **Stage II** (5-Fold Solvers & Stress) | `6833ace` | `1035.0` | `7/7` pytest green (`FP64 gradcheck`, `< 1e-6 mm` `F01` perm invariance); `F17/F06/F20` pass all OOD stress gates | `0` |
| **Stage III** (Stack, LOMO & Freeze) | *(this commit)* | `1712.6` | **`CGF-Net v12-Apex` (`Anchor + F06 + F17 + F20`) FROZEN** (`5.027 MB`, `sha256: 6ddace35...`); `refRatio` **`9.79% -> 6.99%` (`-2.80 pp`)**, Nose **`2.166 -> 2.161 mm`** | `0` |

**Cumulative Colab Pro L4 GPU Compute (Stages I–III):** **`3052.8s` (`50.9 min`)**

---

## Stage III Executive Digest (`CGF-Net v12-Apex`)

- **Accepted Stack:** `Anchor-v11-Clean + F06 + F17 + F20`
  - `F17` (`CurvatureSaddleGeodesicReadout`): **`-2.61 pp` `refRatio`** verified by LOMO (`0.000 mm` surface cost)
  - `F06` (`InteriorWillmoreBendingSolver`): **`-0.0054 mm` Nose RMSE** & **`-0.019 pp` `refRatio`** verified by LOMO; `tipSlope 0.334 -> 0.336`; `k=3 14.084 -> 13.976 mm`; Train–OOF gap `+0.417 -> +0.406 mm`
  - `F20` (`LogDetSymmetricDirichletBarrier`): Smooth interior-point orientation barrier (`0` flips, unbroken gradients)
- **Pruned in Interaction Tournament:** `F15` (`+0.273 mm` whole regression), `F01` (`+0.352 mm` clean studio whole regression)
- **Detailed Live Report & Timing Ledger:** [STAGE3_LIVE_SUMMARY.md](v12_stage3_stack/STAGE3_LIVE_SUMMARY.md)
- **Frozen Checkpoint:** `artifacts/v12_stage3_stack/CGF-v12-Apex-Frozen.pt` (`5.027 MB`, `sha256: 6ddace35adb2ad780ee2af2d3117ae2a23e8f10fb5ab95324e475b41f2e1514b`)

---

## Stage IV Executive Summary & End-to-End Scorecard (Stages I–IV Complete)

- **Stage IV Commit:** *(this commit)* | **L4 GPU Compute:** `20.51s` (`130.0 MB` peak VRAM) | **Cumulative L4 GPU (I–IV):** **`3073.3s` (`51.2 min`)**
- **Pre-Unseal SHA-256 Verified:** `6ddace35adb2ad780ee2af2d3117ae2a23e8f10fb5ab95324e475b41f2e1514b` (`0` retuning, `0` gradients, **`0` flips everywhere**)
- **Pure-TS Parity (`PASS`):** `2.170 MB` JSON export | max vertex discrepancy **`4.33e-6 mm`** | ratio diff **`1.10e-7`** | latency **`p50 = 0.523 ms` / `p95 = 0.805 ms`**
- **Blind Vault Scorecard (`CGF-v12-Apex` vs `CGF-v11.2-Full`):**
  - **`RDF-11` Val:** Whole **`5.681 -> 5.565 mm`**, Nose **`2.334 -> 2.141 mm`**, 5,023-scan **`4.833 -> 4.781 mm`**, `tipSlope 0.386 -> 0.469`, `alarSlope 0.484 -> 0.575`, `F17` geo ratio **`8.08%`**
  - **`Pan Shot (n=15)`:** **STRICT WIN** — `14.61% ->` **`14.37%`** (`-0.232 pp`, CI95 `[-0.364, -0.056]`, beats `B0`!)
  - **`3dMDLab (8 scans)`:** Nasal `%IWD` `6.830% ->` **`6.819%`** (`F17` geo ratio **`4.89%`**)
  - **`AST-Face (n=96)`:** `3.390 -> 3.425 mm` (`+0.035 mm`, CI95 `[-0.019, +0.086]`)
  - **`Multiface (n=8)`:** `9.96% -> 10.87%` (`+0.913 pp`, CI95 `[+0.165, +1.857]`; `F17` geo **`8.59%`**)
  - **Composite-5:** `v11.2 =` **`8.0552`** vs `v12-Apex = 8.1934` (`geoRatio = 8.5621`)
- **Final Ship Decision:** **`ARCHIVE (DO NOT OVERWRITE PROD)`** — **`CGF-v11.2-Full`** retained in `public/models/cgf-net-v11.2.*` and `src/research/cgfNet.ts`. Full dossier: [STAGE4_FINAL_VAULT_SUMMARY.md](v12_stage4_vault/STAGE4_FINAL_VAULT_SUMMARY.md).

---

## Unified `CGF-Net v12` Complete Campaign (`RegimeGated_F17 + F06 + F20`)

- **Commit:** *(this commit)* | **Total Campaign Wall-Clock:** `318.67s` (`241.2s` L4 GPU) | **Peak VRAM:** `550.5 MB` train / `120.8 MB` vault
- **Frozen Checkpoint:** `artifacts/cgf_v12_complete/CGF-v12-Frozen.pt` (`5.027 MB`, `sha256: 22cdb816f4263023cdb3d3e58e8fe15c40d59e57a4203bb457b704264fed17fa`, **`0` flips everywhere**)
- **Pure-TS Parity (`PASS`):** `2.170 MB` JSON export | max vertex diff **`4.33e-6 mm`** | ratio diff **`1.29e-7`** | latency **`p50 = 0.524 ms` / `p95 = 1.333 ms`**
- **Breakthrough (`RegimeGated_F17`):** `scale_eff = 1.0 + alpha_studio * (scale_cal - 1.0)` eliminated `v12-Apex`'s handheld `Pan Shot` overshoot (`18.50% -> 14.45%`, **strict win** CI95 `[-0.249, -0.028]` vs `v11.2`), cut **`Multiface` to `7.83%`** (`-2.13 pp`), cut **`RDF-11` `refRatio` to `8.10%`** (`-4.77 pp`), improved **`RDF-11` NoW 6-DoF/7-DoF (`5.320 / 5.214 mm`)**, and dropped **Matched Composite-5 from `8.0552 -> 7.6011` (`-0.4541`!)**
- **Ship Gate:** Archived cleanly in `artifacts/cgf_v12_complete/` (zero overwrite of `public/models/cgf-net-v11.2.*` or `src/research/cgfNet.ts` since `7.6011 > 5.9801` threshold).
- **Master Report:** [CGF_V12_COMPLETE_REPORT.md](cgf_v12_complete/CGF_V12_COMPLETE_REPORT.md)


---

## Mission P0 — Raw-Photo Replay vs. Cache Metric Scale & Parity Bridge Fix (`2026-12-29`)

- **Root causes fixed:**
  1. `src/reconstruct/cgfProduction.ts`: Fixed sign-flipped `d_rays` (`cos = -0.255` -> **`0.999984` mean / `0.999952` min**) using exact 15-vertex `RIGID_UPPER_FACE` Umeyama alignment (`d_ray = R[:, 2]`), `vis = 0.03 + 0.97 * smoothstep(-0.05, 0.4, n · d_ray)`, and 20-D disagreement + within-5-view z-score features matching `build_cgf_geometric_cache.py`.
  2. `src/reconstruct/cgfProduction.ts`: Added zero-leakage `RDF-232` train-only physical millimeter readout calibration (`PHYSICAL_ICD_SCALE = 0.781856`, `PHYSICAL_ALAR_SCALE = 0.731608`, `PHYSICAL_NASAL_SCALE = 0.781856`; `RDF-11` untouched).
  3. `src/reconstruct/cgfProduction.ts`: Added graceful `N ∈ {2, 3, 4}` view coalition support (`selectFiveCoalitionSlots`) replacing the hard `< 5` view fallback.
  4. `src/reconstruct/reconstruct.ts`: Fixed `thinProfile` so wide-arc uploaded photo sets (`>= 3` views, `yawSpan >= 20°`) no longer force `thaiProfilePrior()`.
- **Results (Live TS Replay):**
  - `RDF-11` (`n=11`): `alphaNull` **`0.341 -> 0.945`**, `7-DoF sim7` **`8.477 -> 8.329 mm`**, Displayed `ICD MAE` **`9.437 -> 2.923 mm` (`-69.0%`)**, Displayed `Alar Width MAE` **`16.285 -> 4.690 mm` (`-71.2%`)**, `alarIcdRatio` MAPE **`17.573% -> 13.410%` (`-4.163 pp`)**.
  - `AST-Face` (`n=96`): `7-DoF sim7` `5.910 -> 5.930 mm`, `6-DoF rigid` `6.719 -> 7.068 mm`, `alphaNull = 0.401`, `161.2 ms/subj`.
  - `N ∈ {2, 3, 4}` coalition (`RDF-11` S0): 100% `cgf-net-v10`, finite, `ICD = 28.10–30.93 mm`, `Alar = 31.92–33.11 mm`, `7.4–84.2 ms`.
- **Verification:** `npm run typecheck` (`0`), `npm run build` (`0`), `npx vitest run src/reconstruct/` (**11/11 files, 48/48 tests passed**).
- **Full report:** [P0_BRIDGE_FIX_SUMMARY.md](file:///d:/chom/face-studio/artifacts/p0_parity_bridge/P0_BRIDGE_FIX_SUMMARY.md)
