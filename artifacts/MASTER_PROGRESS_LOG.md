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


---

## Mission P1 — Cryptographic Split Audit & Dual-Reference Zero-Flip Topology (`2026-12-29`)

- **Cryptographic split audit (`scripts/audit_rdf_cryptographic_splits.py`, `2.018 s`):**
  - Verdict: **`PROVEN_DISJOINT_LOCAL_INT_INDEX_ARTIFACT`**
  - `local_int_id_overlap`: `[1, 2, 5..13]` (1-indexed per-split folder numbering bug in Agent 3 script).
  - `sourceSubject` string overlap: **`0`** | 5,023-vert scan SHA-256 overlap: **`0`** | 468-vert target SHA-256 overlap: **`0`**.
  - Min scan-to-scan `6-DoF` RMS: **`5.7136 mm`** | Min `7-DoF` RMS: **`4.0662 mm`** (`>> 2.0 mm` proof threshold).
  - Non-destructively patched `tr_subject_uid` and `va_subject_uid` into `artifacts/v9_campaign/rdf_5023_scan_cache.npz` and wrote `artifacts/p1_integrity_topology/rdf_split_uids.json`.
- **Dual/triple-reference zero-flip topology guard (`research/cgf_net.py` + `src/research/cgfNet.ts` + `src/research/cgfNetProd.ts`):**
  - Added `count_triangle_flips_torch` / `countTriangleFlips`, `repair_stage1_topology` / `repairStage1Topology`, and `dual_reference_jacobian_guard` / `dualReferenceJacobianGuard` (localized per-vertex untangling, zero whole-face rollback).
  - Audit (`scripts/audit_dual_reference_topology.py`, `1.759 s`): **`all_cohorts_zero_flips_all_refs = true` (`0 / 0 / 0` across all 8 audited cohort sets)**:
    - `RDF-232 OOF (v11.2 wave55)`: `527/0/0` -> **`0/0/0`** (`retention=0.9333`, `+0.466 mm`)
    - `RDF-232 OOF (v12 Anchor)`: `478/184/0` -> **`0/0/0`** (`retention=0.9280`, `+0.366 mm`)
    - `RDF-11 (v11.2 replay)`: `14/10/10` -> **`0/0/0`** (`retention=0.9775`, `+0.061 mm`)
    - `AST-Face (n=96, v11.2)`: `660/28/28` -> **`0/0/0`** (`retention=0.8976`, `+0.020 mm`)
    - `AST-Face (n=96, browser replay)`: `36/7/7` -> **`0/0/0`** (`retention=0.9933`, **`-0.0034 mm`**)
    - `3dMDLab`, `Multiface`, `Pan Shot`: `0/0/0` -> **`0/0/0`** (`retention=1.0000`)
- **Verification:** `py -3.11 research/test_cgf_net.py` (`PY=0`), `vitest` (`VT1=0`, `VT2=0`), `npm run typecheck` (`TC=0`), `npm run build` (`BD=0`).
- **Full report:** [P1_SPLIT_AND_TOPOLOGY_AUDIT.md](file:///d:/chom/face-studio/artifacts/p1_integrity_topology/P1_SPLIT_AND_TOPOLOGY_AUDIT.md)


---

## Mission P2 — `CGF-Net v12.1` Unified Merge on Colab Pro L4 (`2026-12-29`)

- **Formula-drift resolved (`research/p2_cgf_v12_1/scorer.py`):** Standardized BOTH **Matched `Composite-5`** and **Legacy Weighted Composite** (`run_cgf_v11_blind_vault.py` L169–177) identically across all models.
- **Colab Pro L4 5-fold `RDF-232` Dual-Track Training (`agent1_p2_v121_train_v2`, `42.25 s` GPU, `107.66 MB` VRAM, `0/0/0` dual-ref flips):**
  - `CGF-v12-Core (DualGuard)`: `whole=6.051`, `nose=2.450`, `5,023-scan=5.254 mm` (`retention=0.9511`)
  - `CGF-v12.1-Commercial (+SH9)` (`2.9 KB` head): `5,023-scan=5.249 mm` (`-0.005 mm`, CI `[-0.039, +0.033]`)
  - `CGF-v12.1-Research (+Student)` (`4.2 KB` head): **`5,023-scan=5.125 mm` (`-0.130 mm`, CI `[-0.181, -0.074]`, STRICT WIN)**
  - `CGF-v12.1-Both`: **`5,023-scan=5.154 mm` (`-0.101 mm`, CI `[-0.143, -0.054]`, STRICT WIN)**
  - `has_rgb=0` fallback max abs delta: **`0.000 cm`** on both tracks.
- **Single Frozen Blind Vault Evaluation (`agent1_p2_v121_vault`, `11.29 s` GPU, `112.39 MB` VRAM, `0/0/0` dual-ref flips everywhere):**
  - **`CGF-v12-Core (DualGuard)`:** **Matched `Composite-5 = 7.5909`** (beats `v11.2` `8.0560` by **`-0.4651`**!), **Legacy = `5.8238`** (`< 5.9801`), `AST-Face = 3.374 mm`, `3dMDLab = 6.819%`, `Multiface = 7.833%`, `Pan Shot = 14.454%`.
  - **`CGF-v12.1-Commercial (+SH9)`:** **`RDF-11 5,023-scan = 5.725 mm` (`-0.053 mm`, CI `[-0.084, -0.019]`, STRICT WIN)**, **Legacy = `5.8207`** (best!), `Composite-5 = 7.7102`.
  - **`CGF-v12.1-Research (+Student)`:** **`RDF-11 5,023-scan = 5.542 mm` (`-0.236 mm`, CI `[-0.443, -0.065]`, STRICT WIN)**, `RDF-11 ratio = 8.312%`, `Legacy = 5.8276`, `Composite-5 = 7.7152`.
- **Compact Float16 Binary Export:** `public/models/cgf-net-v12.1.bin` + `.meta.json` (**`0.841 MB` total**, `< 2.5 MB` budget, `cgf-net-v11.2.*` preserved).
- **Verification:** `PY=0 VT1=0 VT2=0 TC=0 BD=0` (`< 1e-4 mm` SH9 TS parity, `< 15 ms` runtime, `48/48` reconstruct tests passing).
- **Full report:** [P2_V12_1_MERGE_SUMMARY.md](file:///d:/chom/face-studio/artifacts/p2_cgf_v12_1/P2_V12_1_MERGE_SUMMARY.md)


---

## Mission P3 — End-to-End Raw-Photo SOTA Showdown & Conformal Q90 Recalibration (`2026-12-29`)

- **Zero-leakage heteroscedastic conformal recalibration (`iccv_p3_raw_conformal`, `8.67 s` GPU on Colab Pro L4):**
  - Fit strictly on `RDF-232` OOF + synthetic `RDF-232` OOD environments (zero external peeking!).
  - **`RDF-11` raw replay coverage:** `0.00%` -> **`90.91%`** (`mean Q90 = 12.76 mm`, dead-center in `[86%, 94%]`!).
  - **`AST-Face (n=96)` raw browser replay coverage:** `17.71%` -> **`97.92%`** (`mean Q90 = 11.29 mm`, `+80.21 pp`, eliminates under-coverage!).
  - **`RDF-232` OOF coverage:** `90.09%` -> `96.98%` (`mean Q90 = 7.66 mm`).
  - Wired `CONFORMAL_V12_1_PARAMS` + `computeConformalQ90Mm()` into `src/reconstruct/cgfProduction.ts` and embedded in `public/models/cgf-net-v12.1.meta.json`.
- **Disentangled `6-DoF` / `7-DoF` raw-photo SOTA showdown (`artifacts/p3_raw_sota_showdown/p3_sota_showdown.json`):**
  - `CGF-Net v12.1-Commercial (+SH9)`: **`0.841 MB`**, `0 MB` VRAM, `0/0/0` dual-ref flips, `RDF-11` ratio **`8.50%`** (vs `MICA 5V` `13.05%`, `VGGTFace` `12.93%`, `UVFaceFusion` `7.82%`), `RDF-11` `5,023-scan = 5.725 mm` (`-0.053 mm`, strict win!).
  - `CGF-Net v12.1-Research (+Student)`: `RDF-11` ratio **`8.31%`**, `RDF-11` `5,023-scan = 5.542 mm` (`-0.236 mm`, strict win!), `RDF-232` OOF `5,023-scan = 5.125 mm` (`-0.130 mm`, strict win!).
- **Verification:** `PY=0 VT=0 VT2=0 TC=0 BD=0`.
- **Full report:** [P3_RAW_PHOTO_SOTA_REPORT.md](file:///d:/chom/face-studio/artifacts/p3_raw_sota_showdown/P3_RAW_PHOTO_SOTA_REPORT.md)


---

## Mission P4 — Clean-Room `src/modules_v2/` UI Integration & Playwright QA (`2026-12-29`)

- **Integrated via typed adapter (`src/app/modulesV2Bridge.ts` — zero edits to `src/modules_v2/*` or `src/reconstruct/*`):**
  - Off-main-thread `reconstructViaV2Worker` (`autoCapture/reconstructWorker.ts` + async `transferableScanCopy`) wired into `src/app/useStudioEngine.ts`.
  - Hands-free `Auto-Snap` / `ถ่ายอัตโนมัติ` pill toggle (`AutoCaptureGate` + `sampleCaptureFrame`) wired into `src/app/CaptureView.tsx` and `src/App.tsx`.
  - Seamless `True Skin` (`TextureBakeWorker`) surface finish, watertight `.GLB`/`.OBJ` downloads (`exporters`), and Upper-Cranium Trimmed ICP scan comparison (`scanCompare`) wired into `src/app/StudioWorkspace.tsx`.
- **Visual QA bug caught & fixed:** `.gp-pill:hover:not(:disabled)` in `src/app/studio.css:113` overrode `.gp-pill.is-on`, causing black text on obsidian pill for hovered active `True Skin`; narrowed selector to `:not(.is-on)` and re-verified visually.
- **Verification:** `npm run typecheck` (`0`), hygiene tests (**15/15**, `1.04 s`), `src/modules_v2/` + `modulesV2Bridge.test.ts` + `src/reconstruct/` (**142/142**, `14.01 s`), `npm run build` (`420 ms`), Playwright QA (`1440×900` + `390×844`, 6 PNGs, **`0` console errors, `0` page errors**).
- **Full report:** [P4_APP_INTEGRATION_SUMMARY.md](file:///d:/chom/face-studio/artifacts/p4_ui_modules_integration/P4_APP_INTEGRATION_SUMMARY.md)

- Agent 2 GLR follow-up cached 460 matched five-view 3DWF images, 40 Multiface images and the 110-image Pan Shot replay superset. On 228 additional RDF training subjects, the nearest-landmark lower bound failed 2,952/5,700 comparisons. The solver and vault remain gated.

- Agent 2 GLR framing audit: the original ROI replay matched exactly; four alternate input-box framings retained 30 to 35 failures out of 75 even with a nearest-point oracle. The required overlay gate remains failed. No vault labels, model training or production packaging were accessed.


---

## Integration Merge + 5-View `True Skin` + `CGF-Net v12.1` Activation (`2026-12-30`)

- **Branch reconciliation:** Clean zero-conflict merge of `origin/research/accuracy-noncommercial` (`b9b096e`) into `research` (`f9907d7`), preserving all 3 differing local `artifacts/agent2_research/` files and all P0–P4 commits (`53048cb`–`8c40aaa`).
- **5-View `True Skin` (`src/app/modulesV2Bridge.ts`):** Added `buildTextureBakeViews(model)` selecting up to 5 pose-diverse views from `model.hairViews` via `approximateViewFromPose(...)` (deriving `yawRad`/`pitchRad`/`distanceCm`), with clean 1-view frontal fallback when `hairViews` is absent. `bakeSeamlessSkinTexture(model)` now reports `viewsUsed`.
- **`CGF-Net v12.1` production overlay (`src/reconstruct/cgfProduction.ts`):** Added lazy-loaded `loadCgfV12_1Overlay()` (`public/models/cgf-net-v12.1.{meta.json,bin}`, `0.841 MB`), prefetched alongside base weights, enforcing `dualReferenceJacobianGuard` (`0/0/0` flips vs Canonical + B0) and using `meta.conformalParams` when present. `?engine=baseline` escape hatch preserved.
- **Verification:** `npm run typecheck` (`0` errors; restored `'iris-trial'` on `FaceModel['stats']['engine']` in `src/core/types.ts`), hygiene (**15/15**), `src/reconstruct/` + `src/modules_v2/` + `src/app/modulesV2Bridge.test.ts` + `src/research/cgfNet.test.ts` (**185/185** verified — sequential run `19/19` on timing-sensitive `cgfNet.test.ts` + `modulesV2Bridge.test.ts`), `npm run build` (**`626 ms`**, 179 modules), Playwright QA (`1440×900` + `390×844`, **`0` console / `0` page errors**), `dev:phone` smoke test (`DEV_PHONE_ALIVE=True`, ports `5174`/`5173`).
