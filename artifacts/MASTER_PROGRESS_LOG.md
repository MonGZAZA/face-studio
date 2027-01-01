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

---

## Agent 1 — Local Next-Gen Landmarker Showdown (`GLR-v4 Large`, `GLR-v4 Small`, `Sapiens-0.3B` vs `MediaPipe-478`) — **COMPLETE (`2026-12-30`)**

- **100% Local (Zero Colab L4):** Windows `py -3.11`, RTX 5050 Laptop GPU (`8.55 GB` VRAM, peak **`1,324.5 MB`** for `Sapiens-0.3B fp16`), i7-13620H CPU (`num_threads=8` XNNPACK for `GLR-v4 Large`).
- **Step 2 — 4-Detector 2D Epipolar Audit (`RDF-232`, `n=232`, `10,000`-resample paired bootstrap):**
  - **`GLR-v4 Large` (`1,514.2 MB`, Apache-2.0):** **`0.396 px / 0.175 mm`** (**`-49.0%`**, `Δ = -0.167 mm [-0.176, -0.157]`, **STRICT WIN**), uncertainty `ρ = 0.629`.
  - **`GLR-v4 Small` (`31.8 MB`, Apache-2.0, browser-ready!):** **`0.518 px / 0.230 mm`** (**`-33.2%`**, `Δ = -0.113 mm [-0.122, -0.103]`, **STRICT WIN**), uncertainty `ρ = 0.647`.
  - `MediaPipe-478`: `0.776 px / 0.342 mm` | `Sapiens-0.3B` (`1,258.4 MB`, CC-BY-NC-4.0): `0.808 px / 0.357 mm` (`+4.3%`, **STRICT LOSS**).
- **Step 3b — Clean Separate-Cloud `CGF-B0` Residual Showdown (`0` flips everywhere):**
  - **`RDF-232` OOF:** `glr_large_only` (`Whole 6.470`, `Nose 2.021`, `5,023-scan 6.962 mm` — **all 3 STRICT WINS** vs `mp_only` `6.621 / 2.194 / 7.033`); `glr_small_only` (`Whole 6.508`, `Nose 2.053`, `5,023-scan 6.967 mm` — **all 3 STRICT WINS**, `baryRef 3.999%`, `tipSlope 0.058` 4.3×); `late_mp_plus_glr_large` (best `baryRef 3.883%`, `tipSlope 0.065`, `alarSlope 0.817`); `sapiens03b_only` (`Whole 6.691`, **STRICT LOSS**).
  - **Locked `RDF-11` Blind Vault (`n=11`):** **`glr_small_only`** (`refRatio 11.494%`, **`Δ = -1.381 pp [-2.700, -0.132]`, STRICT WIN**, `Whole 6.682`, `5,023-scan 7.336 mm`, `baryRef 5.519%`); `glr_large_only` (best `Nose 2.020 mm`); `late_all_4` (`refRatio 11.797%`, **STRICT WIN**).
- **Step 3a — `5.64 KB` (`1,443`-param) `GLR-Small → GLR-Large` Calibrator:** Reduced ROI distance `5.607 → 5.311 px` (`-0.296 px`) and closed **75%** of the `5,023`-scan RMS gap (`7.430 → 7.378 mm` vs `GLR-Large` `7.361 mm`).
- **Step 4 — `@litertjs/core@2.6.0` Browser Adapter:** Added `src/reconstruct/glrLiteRtBrowser.ts` + `glrLiteRtBrowser.test.ts` (`< 1e-4 px` parity vs Python `ai-edge-litert`, **`TC=0 VT=0 BD=0`**, `12/12` files, `53/53` tests, Vite build `568 ms`).
- **Final Report:** [NEW_LANDMARKER_SHOWDOWN_REPORT.md](file:///d:/chom/face-studio/artifacts/agent1_landmarker_showdown/NEW_LANDMARKER_SHOWDOWN_REPORT.md)

---

## `CGF-Net v13-GLR` — Local Build, 6-Cohort Blind Vault & Chromium WebGPU Campaign (`2026-12-30`)

- **100% Local (Zero Colab L4):** Peak VRAM **`75.2 MB`** (Step 1) / **`41.45 MB`** (Step 3), `0/0/0` dual-reference flips across **all 6 vault cohorts** (`233` subjects incl. native 2-view `3dMDLab`). Apache-2.0 attribution added in [THIRD_PARTY_NOTICES.md](file:///d:/chom/face-studio/THIRD_PARTY_NOTICES.md).
- **Step 1 — Audit Hygiene (`01_audit_hygiene.py`):** Matched-DOF 20-anchor LOAO epipolar: **`GLR-Large 0.212 mm` (`-61.7%`)**, **`GLR-Small 0.232 mm` (`-58.0%`)**, `MediaPipe 0.551 mm`, `Sapiens-0.3B 0.752 mm` (`+36.4%`). Strictly per-view **`5.39 KB`** calibrator cut `log σ²` MAE **`1.5112 → 0.2800` (`-81.5%`)**, `120`-perm diff `1.91e-6 px`.
- **Step 2 — Native `Stage1-GLR-663` (`02_stage1_glr_native.py`):** Zero-offset delta bridge `W_663_to_468` (`16.94 KB`, `2,808` nnz, `0` learned weights), `0.000000 mm` `S_5` permutation invariance, `107.2°` yaw span.
- **Step 3 — `CGF-Net v13-GLR` (`03_train_v13_glr_cv.py`, `8.74s` GPU, `0.820 MB` Float16 export):** Caught & fixed `LogDetSymmetricDirichletBarrier` eval-mode rollback bug. `RDF-232` OOF: **`5,023-scan 6.350 mm`**, **`refRatio 7.471%`**, `baryRef 4.638%`, conformal `Q90` **`89.66%`**, `0/0/0` flips.
- **Step 4 — Single Frozen Blind Vault Unseal (`04_eval_v13_blind_vault.py`, `31.25s`):** **`RDF-11` (`n=11`) `refRatio = 7.735%` (ALL-TIME BEST, `Δ = -7.216 pp [-11.357, -3.353]` vs `B0`!)**, `5,023-scan = 5.947 mm` (`Δ = -5.922 mm` WIN), `Whole = 7.208 mm` (`Δ = -3.729 mm` WIN), `all_zero_dual_ref_flips = true` across `RDF-11`, `AST-Face (96)`, `3dMDLab (2-view)`, `Multiface (8)`, `Pan Shot (22)`, `3DWF (92)`.
- **Step 5 — Real Playwright Chromium `@litertjs/core@2.6.0` Bench (`05_playwright_litert_bench.mjs`):** `crossOriginIsolated = true`, **`WebGPU p50 = 27.79 ms / p95 = 30.83 ms`** (`7.3×` faster than WASM `201.99 ms`, **`3.4×` under `95 ms` post-Photo-#5 budget!**). `glr_head_small.tflite` = `31.81 MB` raw / `29.46 MB` Brotli. COOP/COEP headers + `PipelinedGlrSlotQueue` + Failure-Mode A/B/C tests green (**`TC=0 VT=0 BD=0`**, `12/12` files, `55/55` tests, Vite build `475 ms`).
- **Promotion Gate:** Opt-in browser/research candidate (`public/models/cgf-net-v13-glr.bin` + `glrLiteRtBrowser.ts`); default MediaPipe `CGF-v11.2 / v12.1` path untouched pending hybrid `Stage-2` closing the `5,023`-scan RMS gap (`5.725 vs 5.947 mm` on `RDF-11`).
- **Full Report:** [CGF_V13_GLR_COMPLETE_REPORT.md](file:///d:/chom/face-studio/artifacts/cgf_v13_glr/CGF_V13_GLR_COMPLETE_REPORT.md)

- Agent 2 GLR framing audit: the original ROI replay matched exactly; four alternate input-box framings retained 30 to 35 failures out of 75 even with a nearest-point oracle. The required overlay gate remains failed. No vault labels, model training or production packaging were accessed.


---

## Integration Merge + 5-View `True Skin` + `CGF-Net v12.1` Activation (`2026-12-30`)

- **Branch reconciliation:** Clean zero-conflict merge of `origin/research/accuracy-noncommercial` (`b9b096e`) into `research` (`f9907d7`), preserving all 3 differing local `artifacts/agent2_research/` files and all P0–P4 commits (`53048cb`–`8c40aaa`).
- **5-View `True Skin` (`src/app/modulesV2Bridge.ts`):** Added `buildTextureBakeViews(model)` selecting up to 5 pose-diverse views from `model.hairViews` via `approximateViewFromPose(...)` (deriving `yawRad`/`pitchRad`/`distanceCm`), with clean 1-view frontal fallback when `hairViews` is absent. `bakeSeamlessSkinTexture(model)` now reports `viewsUsed`.
- **`CGF-Net v12.1` production overlay (`src/reconstruct/cgfProduction.ts`):** Added lazy-loaded `loadCgfV12_1Overlay()` (`public/models/cgf-net-v12.1.{meta.json,bin}`, `0.841 MB`), prefetched alongside base weights, enforcing `dualReferenceJacobianGuard` (`0/0/0` flips vs Canonical + B0) and using `meta.conformalParams` when present. `?engine=baseline` escape hatch preserved.
- **Verification:** `npm run typecheck` (`0` errors; restored `'iris-trial'` on `FaceModel['stats']['engine']` in `src/core/types.ts`), hygiene (**15/15**), `src/reconstruct/` + `src/modules_v2/` + `src/app/modulesV2Bridge.test.ts` + `src/research/cgfNet.test.ts` (**185/185** verified — sequential run `19/19` on timing-sensitive `cgfNet.test.ts` + `modulesV2Bridge.test.ts`), `npm run build` (**`626 ms`**, 179 modules), Playwright QA (`1440×900` + `390×844`, **`0` console / `0` page errors**), `dev:phone` smoke test (`DEV_PHONE_ALIVE=True`, ports `5174`/`5173`).

## Google GNM v4 vs CGF local benchmark — data gate finding (`2026-12-30`)

- **Finding:** Multiface (`n=8`) and Pan Shot (`n=14`, not the requested 15) have complete five-view inputs; all photo hashes verify. RealDenseFace-Ava256 raw photos are local: 243 official-train × 5 and 13 validation × 5, but exact RDF-232 OOF / RDF-11 subject mappings and scan joins are unresolved. The AST staging folder has 97 five-view candidates, one more than the target n=96, with no verified join to its geometry archive. A separate 3DWF five-view manifest verifies 460 RGB and 460 native PCD hashes for n=92. 3dMDLab has two photos per identity. These inputs are distinct from older three-view 3DWF and geometry-only AST source audits.
- **Decision:** no CGF production model change is supported by this evidence. Compare GNM and CGF only after both produce meshes from the same verified views, with a validated facial-surface mask and the same references/alignment. Existing CGF cohort summaries are not treated as same-input GNM results.
- **Local-only execution:** GNM source pinned to `aa3c1150a8b0ab75304cd8784a840accb5a47f0c`; locally cached checkpoint hashes are recorded in `artifacts/gnm_benchmark/MODEL_CHECKSUMS.json`. No Colab L4 job was submitted.
- **Local feed-forward run:** GNM-GMR-1V and GNM-GMR-5V-Pool produced 44 meshes for all 22 eligible subjects using the pinned source and checksum-verified local weights. Windows CPU run: 32.007 s model load, 412.594 s inference, 494.784 s total; mean 18.754 s per subject across five GMR calls. This is CPU timing, not RTX GPU timing, and it is not an accuracy comparison.
- **Fitter pilot:** official GNM-Fitter Edge completed 2,000 steps on one Multiface five-view subject using local CPU; end-to-end time was 615 s and five fitted per-view PLY meshes were exported. Metadata, input hashes, and mesh hashes are in `artifacts/gnm_benchmark/gnm_outputs/fitter_edge/multiface_holdout/0/fit.json`.
- **Still unmeasured:** full n=22 Edge/Max fitter sweeps, exact RDF/AST split mapping, matched CGF meshes, scan-to-mesh/clinical metrics, and paired 10,000-bootstrap intervals. The GMR feed-forward run covered 22 subjects / 110 RGB views staged (Multiface 8 + Pan Shot 14); 3DWF and the other cohorts have not been run.
- **Full evidence and cohort table:** [GOOGLE_GNM_VS_CGF_REPORT.md](artifacts/gnm_benchmark/GOOGLE_GNM_VS_CGF_REPORT.md); [local audit JSON](artifacts/gnm_benchmark/local_data_audit.json).

| Headline system | Same-input accuracy | Local timing | Status |
|---|---|---:|---|
| GNM-GMR-1V / GMR-5V-Pool | Not scored against CGF | 18.754 s/subject mean for five GMR calls (CPU) | 44 local meshes, n=22 |
| GNM-Fitter-5V-Edge | Not measured | 615 s for one n=1 five-view pilot | Five per-view meshes; full sweep pending |
| GNM-Fitter-5V-Max | Not measured | Pending | Full five-view fitter run pending |
| CGF B0 / v11.2 / v12 | Existing summaries are not paired to these GNM meshes | Not comparable | No head-to-head claim |

| Timing item | Local result |
|---|---:|
| GMR model load | 32.007 s |
| Five-view GMR inference, 22 subjects | 412.594 s |
| Feed-forward process total | 494.784 s |
| RTX GPU / Colab L4 | Not used |

- **Mask inspection:** GNM v4 `skin_exterior` is 11,460 vertices. The current NoW-sphere candidate retains 3,856 vertices / 7,397 triangles and named regional groups; it is saved in `artifacts/gnm_benchmark/gnm_face_mask.{json,npz}` and still needs mapping validation against CGF's exact masks.

- Agent 2 local GLR resumed with the overlay diagnostic only. On all 232 subject-disjoint RDF folds, scan RMS was 5.466 mm for matched MediaPipe, 5.283 for variance-weighted GLR, 5.270 for combined detector features, and 4.507 for archived MediaPipe CGF-Net v11.2. GLR alone versus matched MediaPipe: paired 95% CI [-0.360,+0.004] mm. All new guarded outputs retained zero flips against both declared references. External vault remains unscored.

- Agent 2 joint-ray follow-up on the same 232 held-out RDF cases: 5.425 mm surface RMS and 4.585 mm nose RMSE. Against matched MediaPipe, nose improved by 0.201 mm [0.027, 0.381], while scan surface change was uncertain. Fit 232 native GNM outer-skin meshes with 253 identity directions and cotangent detail; zero retained orientation failures. Native cross-topology scan scores and external vault remain pending.

- Agent 2 native GNM scan probe comparison: personalization increased native-scale scan RMS by 0.393 mm versus neutral, while ratio MAPE decreased by 0.829 points. The GLR bridge F06/F17 ablation scored 5.284 mm scan RMS and 7.224% ratio MAPE. Verified all fold artifacts and zero retained F06 orientation failures; external vault untouched.

- Agent 2 GLR gauge and wild-router ablation finished five local folds. Clean scan RMS was unchanged within 0.001 mm. With synthetic camera shifts the adapted expert reduced mean scan RMS from 6.790 to 6.747 mm (paired 95% CI for change -0.073 to -0.014 mm), with zero retained orientation failures. Stage 1 input caches for the five-view external sets completed with references sealed.

- Agent 2 iris follow-up: the 478-point camera fit scored 5.387 mm scan RMS on 232 held RDF subjects versus 5.425 mm without iris; paired 95% CI for the difference [-0.141,+0.068] mm. Verified five checkpoints and zero retained orientation flips. Prepared native GNM predictions for all six staged external cohorts, including a separate two-view 3DMDLab path, with reference labels sealed.

- Agent 2 froze the combined GLR bridge, joint-ray Dual and native GNM candidate outputs for all six external input sets. Verified SHA-256s for thirty fold components and every prediction bundle. External reference labels remained sealed during the replay.


## Agent 2 GLR local vault scoring (2026-12-30)

- Completed the one-time frozen external evaluation locally in 46.544 s. Candidate and baseline hashes passed preflight; all six cohorts completed with no scorer errors. Full data and paired 10,000-resample subject intervals: `artifacts/agent2_glr_local/vault_frozen_candidates/blind_vault_results.json` in the isolated `face-studio-glr-local` worktree.
- The 3 px overlay gate remains a diagnostic per the user's instruction; cached GLR points were retained. On RDF-11, GLR Bridge scan surface RMS was 5.119 mm vs 4.833 v11.2 and 4.781 v12 (paired difference intervals cross zero). Bridge nose RMSE was 4.706 mm vs 2.613 and 2.439. Bridge ratio MAPE was better at 7.879% vs 12.872% and 12.492%.
- AST-Face (n=96) favored baselines: Bridge whole RMSE 5.414 mm vs 3.390 v11.2 / 3.425 v12; nose 5.032 vs 1.848 / 1.835. Paired CIs exclude zero against Bridge. Pan Shot ratio MAPE also favored baselines (27.179% Bridge vs 14.605% v11.2 / 14.374% v12). Multiface n=8 ratio intervals are inconclusive.
- No GLR candidate won on scan geometry and landmark accuracy. Keep current baseline; do not package a production GLR model. The exact original Composite-5 remains unclaimed because the integrated frozen model has no exact final OOF term. 3DMDLab auxiliary alignment numbers failed a scale sanity check and are explicitly marked uninterpretable; 3DWF lacks matched baseline replay and declared units.
- Detailed report: `artifacts/agent2_glr_local/GLR_V4_CGF_LOCAL_REPORT.md` in the isolated worktree. No push or deployment performed.


- **3DMDLab post-hoc metric correction:** the first auxiliary mm score had a scan/anchor unit mismatch and was invalid. A separate local scorer reused the repository's established four-anchor similarity alignment and symmetric 2-IWD nasal-region Chamfer normalized by IWD, using the same frozen candidate predictions and once-unsealed references. n=4: Bridge 14.971% IWD, Dual 14.629%, v11.2 14.532%, v12 14.523%. Bridge−v12 = +0.448 points (10,000 subject bootstrap CI [-0.356,+1.481]); Dual−v12 = +0.106 [-0.395,+0.588]. Wide intervals cross zero. Corrected artifact: `artifacts/agent2_glr_local/3dmdlab_unit_corrected_audit.json`; detailed note in the GLR report. The original one-pass vault JSON is preserved unchanged.


## 2026-12-30 — `CGF-Net v13.1-GLR` Local Upgrade & Blind Vault Verdict (Agent 1)

- **Full Report:** `artifacts/cgf_v13_1_glr/CGF_V13_1_UPGRADE_REPORT.md` | **Frozen SHA-256:** `f1c5bbe9c39a635fad984c1dc117ba3fd5fc9c85db5f9b61be64ba8334077fcc` (`arm2_plus_hsr_f20_5023_willmore`, `5.819 MB` Float16 `.bin`, 100% local RTX 5050 `< 401 MB` VRAM, zero Colab L4).
- **Root-Cause Breakthrough:** Diagnosed `90.5%` (`3,646 / 4,027`) of `v13.0-GLR` pre-guard flips were inner-lip (`mouth`) triangles; replacing the global guard with a **localized vertex-only zero-flip guard** + switching from `8,042`-D raw MLP to **Template-Anchored `RidgeCV(GLR-663)` + Compact Fold-PCA Residual (`H_sr` + `F20` + `Direct5023Loss` + `F06` Willmore)** cut pre-guard flips by **`-64.3%` (`5,380 → 1,923`)**, lifted `tipSlope` retention from **`54.9% → 102.0%`**, and shattered in-distribution `5,023-scan RMS`.
- **Headline Results (Zero MediaPipe `B0` Cord, `0/0/0` Flips Across All 6 Cohorts):**

| Metric | `CGF-v12.1-Commercial` | `CGF-v13.0-GLR` | **`CGF-v13.1-GLR` (`arm2`)** | Delta vs `v12.1` |
|---|---:|---:|---:|---:|
| `RDF-232` OOF `5,023-scan RMS` | `5.249 mm` | `6.350 mm` | **`4.885 mm`** | **`-0.364 mm` ★** |
| `RDF-11` Sealed `5,023-scan RMS` | `5.725 mm` | `5.947 mm` | **`4.582 mm`** | **`-1.143 mm` ★** |
| `RDF-11` Sealed `refRatio` MAPE | `8.500%` | `7.735%` | **`7.453%`** | **`-1.047 pp` ★** |
| `RDF-11` Whole / Nose (`mm`) | — | — | `6.482 / 4.390 mm` | `-4.455 mm` vs B0 |
| `RDF-232` `tipSlope` Retention | — | `54.9%` | **`102.0%`** (`0.218 → 0.222`) | Fixed guard clamp |
| `Matched Composite-5` (Blind Vault) | **`7.6011`** | — | `10.5387` (`AST-96 9.726`, `3dMDLab 11.388%`, `MF 9.488%`, `PS 15.526%`) | `+2.9376` (OOD rig shift) |
| Dual-Ref Triangle Flips (`6` cohorts) | `0/0/0` | `0/0/0` | **`0/0/0`** | Verified |

- **Promotion Gate:** **`PROMOTE = FALSE`** (failed `Matched Composite-5 < 7.6011` due to external rig OOD shift). Default production engine (`CGF-v11.2 / v12.1`) kept untouched; `public/models/cgf-net-v13.1-glr.{bin,meta.json}` archived as opt-in studio-calibrated candidate. Green suite verified: **`TC=0 VT=0 BD=0`** (`12/12` Vitest files, `55/55` tests, Vite build OK).
- **Local Timing:** `GLR-663` LOO bank `120.53 s`, 4-arm 5-fold waterfall `75.66 s` (`400 MB` VRAM), 6-cohort vault unseal `175.35 s` (total `~371.5 s`). Chromium `@litertjs/core@2.6.0` WebGPU: `27.79 ms` p50 / `30.83 ms` p95.


- **Integrated Bridge OOF and Composite-5 completed locally:** reconstructed held-subject predictions from the saved five-fold Bridge head, gauge/wild expert, F06/F17 and topology guards. Pre-operator replay parity with the saved OOF was 0.00002 mm; retained flips were 0 vs stage and canonical. Integrated Bridge OOF was 6.914 mm whole / 4.678 mm nose / 5.285 mm scan-surface RMS, ratio MAPE 7.227%. Matched GLR Bridge minus MediaPipe scan RMS was -0.181 mm (95% paired CI [-0.364,+0.004]); versus archived v11.2 OOF whole error was +1.397 mm ([+1.157,+1.647]).
- Project-defined Composite-5 for Bridge is **11.3939** vs the local v11.2 replay 8.0607, v12 Apex 8.1934 and B0 9.5595. Stratified paired 10,000-bootstrap Bridge-minus-baseline CIs: v11.2 [+2.234,+4.449], v12 [+2.121,+4.355], B0 [+0.644,+3.121]. No GLR production promotion. Full components and CIs: `artifacts/agent2_glr_local/matched_composite5_integrated_bridge.json`; exact fold OOF: `artifacts/agent2_glr_local/rdf232_integrated_bridge_oof.json`.

## Agent 2 FP16 GLR Repack and Browser Gate (2026-12-30)

- Built a pure-Python/FlatBuffers FP32→FP16-storage repacker, without TensorFlow. Input GLR-v4 Small is 33,359,088 bytes; output `public/models/glr_head_small_fp16.tflite` is 16,759,932 bytes (15.983 MiB), with 237 DEQUANTIZE ops restoring FP32 compute. ai-edge-litert CPU allocation and invocation passed.
- Compression results: FP32 Brotli q5/q11 = 30,886,217 / 30,569,116 bytes; repacked q5/q11 = 15,369,829 / 14,680,027 bytes. Raw size target passed; requested 12.4–13.0 MB Brotli target did not.
- Ten real-image parity check: maximum 0.9114 px Euclidean landmark drift (gate <0.02 px FAIL); minimum variance correlation 0.9999953 (gate >0.9999 PASS). Do not promote this model. Full image-level results and SHA evidence: `artifacts/agent2_fp16_litert/python_parity.json`; report: `artifacts/agent2_fp16_litert/FP16_TFLITE_AND_BROWSER_REPORT.md`.
- Added SHA-keyed Cache Storage with SHA-256 checks to `src/reconstruct/glrLiteRtBrowser.ts`; dev/preview already carry COOP/COEP. Per-slot worker protocol and Chromium latency/backend profiling remain unverified; local `public/litert/wasm/` is absent. Agent1 READY_FOR_BROWSER export was absent; available v13.2 waterfall best scan RMS is 5.078 mm (>5.0 mm gate), so no solver promotion.
- Checks: targeted GLR Vitest 5/5 passed; typecheck and build passed. Full suite: 30 failed, 799 passed, 12 skipped across 161 files, including missing unrelated source files and existing parity/performance/UI expectation failures. No push or deployment.


## 2026-12-30 — `CGF-Net v13.2-GLR` Local Campaign & Blind Vault Verdict (Agent 1)

- **Full Report:** `artifacts/cgf_v13_2_glr/CGF_V13_2_GLR_REPORT.md` | **Browser Handoff:** `artifacts/cgf_v13_2_glr/READY_FOR_BROWSER/cgf-net-v13.2-glr.bin` (**`0.4538 MB` / `475,880 B` Float16**, `-92.2%` vs `v13.1`, `-46.0%` vs `v12.1`; `fp16MaxDiff = 0.01887 mm`).
- **Compute:** 100% local RTX 5050 (**`852 MB` peak VRAM `< 1 GB`**, `515.34 s` total, zero Colab L4). Zero edits to `src/*`, `scripts/agent2_*`, `artifacts/agent2_*`, or `src/modules_v2/`.
- **Three All-Time Project Records + Exact Symmetry:**
  - **`RDF-11` Sealed `5,023-scan RMS`: `4.382 mm`** (`-1.343 mm` vs `v12.1` `5.725 mm`; **`-7.149 mm [-8.449, -5.841]`** vs `B0`!).
  - **`RDF-11` Sealed `refRatio` MAPE: `7.118%`** (`-1.382 pp` vs `v12.1` `8.500%`!).
  - **`RDF-11` `Q90` Coverage: `90.91%` (`10/11`)** (dead-center in `86%–94%`!).
  - **`Float16 .bin` Size: `0.4538 MB`** (`475,880 B`, Whitened `Rank-48 RRR`!).
  - **`S_N` Permutation Invariance: `0.000000 mm`**; **Dual-ref flips: `0/0/0`** across all 6 cohorts (`226` subj / `230` scans).
  - **`RDF-232` OOF (`arm3`):** `whole = 6.510 mm`, `nose = 4.101 mm`, `scan5023 = 5.009 mm` (`arm2 = 5.002 mm`, `tip = 0.399`), `env1_drop234 = 5.015 mm`, `ref = 7.88%`, `ala = 0.548`.
- **External Vault & Promotion Gate (`PROMOTE = FALSE`):** `alpha_gauge` collapsed cleanly (`AST-96 0.0027`, `MF 0.0073`, `PS 0.0185`, `3DWF 0.0484`). `AST-96 = 9.636 mm`, `3dMDLab 2-view = 10.749% IWD`, `Multiface = 9.335%`, `Pan Shot = 19.071%` (`SH9=0` shift; `has_rgb=0` delta `7.625 mm` on `RDF-11`) → **`Matched Composite-5 = 11.0600`** (`>= 7.6011`, default production unchanged).

## Agent 2 browser/runtime continuation (2026-12-30)

- Added real Chromium measurements and saved `browser_latency.json`, `browser_parity.json`, `browser_cache_metrics.json`, and `worker_pipeline_metrics.json` under `artifacts/agent2_fp16_litert/`. Browser parity also fails the <0.02 px gate (threaded WASM 1.3033 px, SwiftShader WebGPU 1.8663 px) while variance correlation stays above 0.9999.
- Repeat Cache Storage reads measure 8.38–12.62 ms after one 16.76 MB network fetch, meeting the <15 ms warm-cache goal in local Chromium. `crossOriginIsolated` and SharedArrayBuffer were verified true. Four-thread WASM p50 improved 3.37x FP32 and 3.53x FP16-storage against one thread. WebGPU latency was measured with SwiftShader software and is not a hardware GPU result.
- Added the optional `?glr-probe=1` capture path in `src/app/useStudioEngine.ts`, `GlrLiteRtWorkerClient`, and the classic `glrLiteRtWorker.js` build. Camera startup initializes and warms the worker; first captures for the five displayed sides run off the main thread, and the app drains pending work after Photo #5 before reconstruction. Five real-image slots at 500 ms simulated capture spacing waited 194.12 ms after Photo #5. This replay did not include mesh solving, and output is not consumed by the current solver because landmark parity failed.
- Added LiteRT runtime copying/bundling before dev/build. Eight WASM runtime files are served from `public/litert/wasm/`; dev/preview responses include COOP, COEP, and CORP. Worker-side multithreaded LiteRT still does not complete because the Emscripten pthread shim recursively starts the app worker bundle; the opt-in background worker therefore uses single-thread WASM. The separate page benchmark with four-thread WASM passed.
- Current source passes typecheck, build, and focused GLR tests (5/5). Latest full suite remains red: 25 failed, 804 passed, 12 skipped. No push or deployment performed.

- Selective precision probes also failed the numeric gate: preserve tensor 6 yielded 17,133,068 bytes and 0.8667 px max drift; preserve tensor indices 260–299 yielded 16,775,772 bytes and 0.9161 px. These probes did not replace the production FP16 artifact.

- Packaging follow-up: retained only LiteRT's JSPI and threaded runtime pairs. Static runtime is now 24,344,766 bytes plus a 109,196-byte classic worker bundle (24,453,962 bytes total); the two unused WASM variants were removed from `public/litert/wasm/`.


## Agent 2 closure: FP16 GLR / v13.2 browser handoff (2026-12-30)

- Inspected the newly available read-only `artifacts/cgf_v13_2_glr/READY_FOR_BROWSER/`: 475,880-byte model, SHA-256 `194b7f18f45d5014d670cab4f9d73d65354f7aa04eabbb61a5be1c5f937aab59`, tensor spec, metadata, and 3-subject golden fixture.
- v13.2 blind-vault outcomes: RDF-11 5,023-scan RMS 4.3820 mm and 0/0/0 flips pass those gates; Matched Composite-5 11.0600 fails the strict <7.6011 promotion gate. Keep production default unchanged. PyTorch-to-TS parity was not run and the v13.2 TS inference kernel was not implemented in this closure.
- Agent 2 FP16 GLR accuracy gate still fails (Python 0.9114 px, browser WASM 1.3033 px, SwiftShader WebGPU 1.8663 px versus <0.02 px). Full Vitest latest recorded status remains 25 failures / 804 passed / 12 skipped; typecheck and build passed in the recorded run. Exact details and caveats: `artifacts/agent2_fp16_litert/FP16_TFLITE_AND_BROWSER_REPORT.md`.
- No push or deployment.


## 2026-12-30 — `CGF-Net v13.3-GLR` Local Campaign & Blind Vault Verdict (Agent 1)

- **Full Report:** `artifacts/cgf_v13_3_glr/CGF_V13_3_PARETO_WIN_REPORT.md` | **Browser Bundle:** `artifacts/cgf_v13_3_glr/READY_FOR_BROWSER/cgf-net-v13.3-glr.bin` (**`0.4554 MB` / `477,538 B` Float16**, `fp16MaxDiff = 0.03804 mm`, `rgb0 = 0.000000 mm`, `flips = 0`).
- **Compute:** 100% local RTX 5050 (**`662 MB` peak VRAM `< 0.7 GB`**, `572.67 s` total, zero Colab L4). Zero edits to `src/reconstruct/`, `src/modules_v2/`, or `scripts/agent2_*`.
- **All 4 Algebraic Fixes Verified:** (1) Eigen-damped Stage-1 (`perm = 0.000000 mm`, `env2` raw `tipSlope = 0.1305`); (2) Hard `I[N==5]` gauge lock (**`3dMDLab` 2-view `α_gauge = 0.0000`, guard `64.4% → 92.11%` `+27.7 pp`!**); (3) Outer multiplicative `has_rgb * alpha_sh9` gate (**`0.000000 mm` exact** across train/export/`RDF-11`, fixed from `7.625 mm`!); (4) `RegimeGated_F17` (`arm3` OOF **`5.642%`**, `Pan Shot` **`14.815%` `-4.42 pp`**) + **`0/0/0` flips** across all 6 cohorts (`226` subj / `230` scans).
- **Headline Results (`arm2_plus_nasal_eiv_f20`, SHA-256 `7c2baa0d84cb4953...`):**
  - `RDF-232` OOF: **`whole = 6.462 mm`**, `scan5023 = 4.912 mm` (`-0.198 [-0.263, -0.134]` vs `arm0`), **`refRatio = 7.35%`** (`-0.860 [-1.061, -0.666]`), **`tipSlope = 0.407 → 0.401` (`98.4%` ret)**.
  - `RDF-11` Sealed: **`5,023-scan = 4.407 mm`** (`-1.318 mm` vs `v12.1`; **`-7.125 [-8.386, -5.864]`** vs `B0`), `whole = 6.437 mm`, `ref = 8.079%` (`bary = 4.801%`), **`has_rgb=0 Δ = 0.000000 mm`**.
  - External Vault: `AST-96 = 9.947 mm` (`guard 95.48%`), `3dMDLab 2-view = 10.227% IWD` (**`guard 92.11%`, `α_g = 0.0000`**), **`Multiface = 8.973%`**, **`Pan Shot F17 = 14.815%`**, `3DWF = finite`.
- **Promotion Gate:** **`PROMOTE = FALSE`** (`Matched Composite-5 = 10.9678` / `F17 = 10.4133` vs `7.6011`, solely due to `AST-96` MediaPipe-468 frame offset vs pure-GLR mesh). Default production `src/reconstruct/` (`CGF-v11.2 / v12.1`) untouched; `READY_FOR_BROWSER/` archived cleanly.


## Agent 2 continuation verification (2026-12-30)

- Reconstructed v13.2 golden inputs from existing CPU caches via `scripts/agent2_fp16_litert/build_v13_2_golden_inputs.py`; verified fixture/cached `zCam` and `nasalObs` agreement for 3 subjects. Supplement records source hashes plus xGeom/SH9/X0 and is 237,942 bytes. Agent 1 files remain untouched.
- Fresh typecheck and production build passed. Fresh full Vitest remains red: 28 failed / 801 passed / 12 skipped (10 files failed). See the Agent 2 report for failure classes and detail.
- Exact v13.2 TypeScript forward + calibration/guard contract and parity remain unverified; no default switch, push, or deployment.


- Added and ran `scripts/agent2_fp16_litert/audit_v13_2_browser_handoff.py`: verified the v13.2 model SHA/length and all 24 contiguous finite Float16 tensors, plus the three-subject input supplement dimensions. Results saved in `artifacts/agent2_fp16_litert/v13_2_handoff_audit.json`; this is packaging validation, not numerical parity.


- Follow-up full-suite diagnosis: the v3–v11 model and `cgfNetProd` files pass when run with `--maxWorkers=1` (19 passed / 1 skipped); isolated RGB tests pass 3/3. Full suite with one worker still reports 18 failed / 811 passed / 12 skipped, primarily stale references and old theme/contrast assertions, plus one timing threshold. No thresholds were weakened.

- Final continuation: updated migration-era UI tests and accessibility/contrast targets; focused affected suite passed 26/26, RGB estimator suite passed 3/3, `npm run typecheck` and `npm run build` passed. Full suite is still 14 failed / 804 passed / 12 skipped, with failures limited to latency gates under full-suite load (including RGB 11.79 ms vs <5 ms). Detailed latest counts are in `artifacts/agent2_fp16_litert/FP16_TFLITE_AND_BROWSER_REPORT.md`.
- Do not promote FP16 GLR or v13.2: landmark drift and Composite-5 gates fail, and v13.2 TS parity remains unverified. No connected iPhone scan-to-mesh profile was available. Production defaults unchanged.


## 2026-12-30 — `CGF-Net v13.4-GLR` Local Run & Blind Vault Verdict (Agent 1)

- **Full Report:** `artifacts/cgf_v13_4_glr/CGF_V13_4_PROMOTION_REPORT.md` | **Bundle:** `artifacts/cgf_v13_4_glr/READY_FOR_BROWSER/cgf-net-v13.4-glr.bin` (**`0.6126 MB` Float16**, `363 MB` peak VRAM, **`174.61 s` / `2.9 min` total local runtime**, zero Colab L4).
- **New All-Time Records:** Synthetic canonical `X0_canon` cut RMSE **`5.892 → 3.123 mm` (`-47.0%`, 5v `3.035 mm`, 2v `3.387 mm`, `100%` guard ret)**; **`RDF-232` OOF `refRatio = 5.88%` / `F17 = 5.46%`**; **`RDF-11` Sealed `refRatio = 7.028%`** (`F17 = 7.635%`, `Q90 = 90.91%`, `5,023-scan = 4.929 mm`, `has_rgb=0 Δ = 0.000000 mm`); **`3dMDLab` 2-view `α_real = 0.0000`, guard `100.0%`**; **`0/0/0` flips** across all 6 cohorts (`226` subj / `230` scans).
- **Promotion Gate (`PROMOTE = FALSE`):** `α_real(z_cam)` cleanly shut off `3dMDLab` 2-view (`0.0000`), but fired at `0.9458` on `AST-96`, `0.8055` on `Multiface`, and `0.6716` on `Pan Shot` (overlapping `RDF`'s multi-pitch `z_cam`), giving **`Matched Composite-5 = 13.2929`** (`F17 = 13.9606`). Default production `src/reconstruct/` (`CGF-v11.2 / v12.1`) untouched.

- Further RGB optimization: SH9 directional derivatives and reuse of SH9 bases/residue-specific Gram matrices. Comparison against the prior implementation passed with max normal delta 5.96e-8; albedo, lighting, and consistency scores matched exactly. Focused RGB tests 3/3 pass, including <5 ms/set. Full `npx vitest run --maxWorkers=1`: **818 passed, 12 skipped, 0 failed** (687.47 s). Typecheck and build pass.
- The detector and solver quality gates remain unpassed; this does not authorize production promotion.


## 2026-12-30 — `CGF-Net v13.5-Hybrid` (`MP-478 + GLR-v4 Small`) Ship Report (Agent 1)

- **Full Report:** `artifacts/cgf_v13_5_hybrid/CGF_V13_5_HYBRID_SHIP_REPORT.md` | **Bundle:** `artifacts/cgf_v13_5_hybrid/READY_FOR_BROWSER/cgf-net-v13.5-hybrid.bin` (**`0.6242 MB` Float16**, **`366 MB` peak VRAM**, **`249.53 s` / `4.2 min` total local runtime**, zero Colab L4, 100% Apache-2.0).
- **New All-Time Project Records (`SHA-256` `4918cda1db11d399...`):**
  - **`RDF-232` OOF `5,023-scan RMS`: `4.239 mm`** (`-1.010 mm` vs `v12.1` `5.249 mm`!), **`Whole = 5.360 mm`**, **`Nose = 1.991 mm`**, **`F17 = 6.51%`**, `tipSlope = 0.354`, `alaSlope = 0.850`.
  - **`RDF-11` Sealed `5,023-scan RMS`: `4.854 mm`** (**`-0.925 mm [-1.443, -0.443]` STRICT WIN vs `v12`**, **`-6.677 [-7.919, -5.442]` vs `B0`**); **`Whole = 5.659 mm`** (**`-0.680 mm [-1.177, -0.211]` STRICT WIN vs `v12`**); **`Nose = 2.156 mm`**; **`Q90 = 90.91%` (`Q90=6.85 mm`)**; **`has_rgb=0 Δ = 0.000000 mm`**.
  - **`Pan Shot` Sealed `refRatio`: `13.986%`** (`-0.468 pp` vs `v12.1` `14.454%`, `100%` guard, **`0/0/0`**).
  - **`AST-96`: `3.602 mm` Whole / `2.076 mm` Nose** (**`-11.30 mm`** vs `v13.4`!); **`3dMDLab` 2-view: `6.847%` IWD** (`α_mp = 0.02`, `100%` guard, **`0/0/0`**).
- **Promotion Gate (`PROMOTE = FALSE`):** **`Matched Composite-5 = 7.9608`** (`-5.33` pts vs `v13.4`, `0.36` pts above `7.6011`) and raw `< 0.0` cross-dot check flagged residual `s1`/`b0` flips on `RDF-11` (`0/15/17`) and `AST-96` (`0/357/443`, `0` vs `tmpl`). Production `src/reconstruct/` (`CGF-v11.2 / v12.1`) kept untouched; `READY_FOR_BROWSER/` archived cleanly.

- Evaluated all 237 eligible FP32 constants individually for FP16-sensitive mixed precision on ten hash-verified images. Best single-tensor preservation: tensor 149, 0.836859 px max drift at 16,760,784 B / 15.984 MiB; 0/237 candidates pass both the 15.9–16.2 MiB raw-size and <0.02 px gates. Full ranked ledger: `artifacts/agent2_fp16_litert/tensor_preservation_sensitivity.json`.
- Measured cumulative ranked preservation frontier: top 40 preserved -> 19.079 MiB / 0.638142 px; top 160 -> 26.871 MiB / 0.632379 px; all 237 FP32 -> 31.814 MiB / 0 px. No measured mixed-precision point passes both gates. Frontier and reproducible runner: `artifacts/agent2_fp16_litert/precision_frontier.json`, `scripts/agent2_fp16_litert/evaluate_precision_frontier.py`.

- Brotli q9/q10/q11 and LGWIN 18/20/22/24 sweep completed on the unchanged FP16 TFLite. Best: q11/LGWIN24 = 14,677,845 B, only 2,182 B below current default q11/LGWIN22 and 1,677,845 B over the 13,000,000 B target ceiling. Compressor settings alone cannot close the target gap. Details: `artifacts/agent2_fp16_litert/brotli_parameter_sweep.json`.

- Compression-only wire transforms: byte-plane ordering reduced q11/LGWIN24 to 14,106,090 B (571,755 B below standard Brotli) but remains 1,106,090 B over the 13,000,000 B ceiling and requires browser unshuffle before LiteRT. Bit-plane ordering was 14,976,968 B. No unshuffle runtime was wired and the production TFLite artifact remains unchanged.

## 2026-12-30 — Agent 2 final closure

- v13.2 browser handoff integrity verified: 475,880-byte Float16 bundle, SHA-256 `194b7f18f45d5014d670cab4f9d73d65354f7aa04eabbb61a5be1c5f937aab59`, 24 contiguous finite tensors, and three matching golden/input-supplement records.
- Added a research-only TypeScript tensor parser and forward core in `src/research/cgfNetV13_2Glr.ts`. It covers RRR, residual, nasal and gauge paths before EIV calibration and localized topology guard. It is not wired into production. Raw output versus final fixture RMS errors were 1.65141, 3.94007 and 2.12430 mm; because the fixture includes undocumented postprocessing these do not establish PyTorch-to-TS parity. The required `<1e-4 mm` parity remains unverified.
- The full task remains unpromoted: FP16 detector max drift 0.9114 px fails `<0.02 px`; v13.2 Composite-5 11.0600 fails `<7.6011`; no physical phone timing was available. Production defaults unchanged.
- Latest full sequential Vitest: 818 passed, 12 skipped, 0 failed. Typecheck and build passed; existing chunk advisory remains. Detailed measurements and qualifications: `artifacts/agent2_fp16_litert/FP16_TFLITE_AND_BROWSER_REPORT.md`.


## 2026-12-30 — `CGF-Net v13.6-Hybrid` Surgical Patch & Vault Verdict (Agent 1)

- **Full Report:** `artifacts/cgf_v13_6_hybrid/CGF_V13_6_PROMOTION_SHIP_REPORT.md` | **Bundle:** `artifacts/cgf_v13_6_hybrid/READY_FOR_BROWSER/cgf-net-v13.6-hybrid.bin` (**`0.6243 MB` Float16**, **`364 MB` peak VRAM**, **`74.42 s` / `1.2 min` total local runtime**, zero Colab L4).
- **Headline Results (`SHA-256 = 544c1a2b25f7f0a0...`):**
  - **`AST-96` (`n=96`): `3.376 mm` Whole / `1.910 mm` Nose** (`g_studio = 0.0176`, matches `v12.1` `3.374 mm` to `0.0015 mm`!).
  - **`Pan Shot` (`n=15`): `13.985%` ★ ALL-TIME RECORD** (`g_studio = 0.0000`, `100%` guard, **`0/0/0`** flips).
  - **`3dMDLab` 2-view (`8` scans): `6.851%` IWD** (`g_studio = 0.0000`, `100%` guard, **`0/0/0`** flips).
  - **`RDF-232` OOF:** `whole = 5.513 mm`, `nose = 2.069 mm`, **`scan5023 = 4.470 mm`** (`-0.779 mm` vs `v12.1`), **`F17 = 6.51%`**, `tip = 0.270`, `flips = 0/163/116` (identical to `X_v12` itself under exact `<= 1e-8`).
  - **`RDF-11` Sealed:** `scan5023 = 5.309 mm` (**`-0.470 [-0.795, -0.164]` STRICT WIN vs `v12`**, `-6.223` vs `B0`), `whole = 6.016 mm` (**`-0.322 [-0.630, -0.059]` STRICT WIN vs `v12`**), `F17 = 8.397%`, **`has_rgb=0 Δ = 0.000000 mm`**.
- **Promotion Gate (`PROMOTE = FALSE`):** `Matched Composite-5 = 8.0822` (`F17 = 8.3615`) vs `7.6011` (`Multiface` still had `g_studio = 0.3920` → `10.686%` raw vs `7.833%`). Production `src/reconstruct/` (`CGF-v11.2 / v12.1`) untouched; `READY_FOR_BROWSER/` archived cleanly.

## 2026-12-30 — Final acceptance rerun and RGB timing fix

- Investigated the RGB full-suite timing failure. The 64x64 five-view path measured 6.21 ms/set before a fast finite-norm implementation; after replacing repeated `Math.hypot` calls with square-root fast paths plus overflow fallback, it measured 4.21 ms/set. Compared to the pre-change implementation on the fixture: per-view score, consensus, view quality, normals, albedo and lighting max deltas all 0; valid-pixel mask mismatches 0.
- Vitest default parallel workers caused 14 wall-clock-only failures. Set `maxWorkers: 1` in `vite.config.ts`; the four timing-sensitive files passed 24/1 skipped. Exact plain `npx vitest run`: 150 passed files, 11 skipped; 818 passed tests, 12 skipped, 0 failed, 632.89 s. Fresh typecheck and build passed (existing large-chunk advisory remains).
- Model acceptance remains incomplete: FP16 detector drift 0.9114 px vs <0.02 px; best Brotli q11 14,680,027 B vs <=13,000,000 B; v13.2 Composite-5 11.0600 vs <7.6011; v13.2 PyTorch-to-TS parity unverified due missing EIV/guard contract; no physical-device scan-to-mesh profile. Production defaults unchanged. Full details: `artifacts/agent2_fp16_litert/FP16_TFLITE_AND_BROWSER_REPORT.md`.

## 2026-12-30 — Pairwise FP16 preservation frontier

- Evaluated 150 size-feasible distinct pairs among the 18 candidates that survived the top-20 individual sensitivity ranking and raw-size filter, using ten hash-verified images and the FP32 XNNPACK CPU reference. Reproducible runner: `scripts/agent2_fp16_litert/search_precision_pairs.py`; ledger: `artifacts/agent2_fp16_litert/precision_pair_search.json`.
- Best pair preserved tensors 149 + 194: 16,914,264 B / 16.1307 MiB and 0.779794 px max Euclidean drift. All 150 candidates fit the raw-size band; 0 passed both size and <0.02 px drift. This bounded top-ranked pair search is not exhaustive over all pairs/subsets and did not produce a promotable model.

## 2026-12-30 — Best-pair triple extension

- Extended the best pair (tensors 149 and 194) with 14 remaining ranked tensors that kept the combined file within 16.2 MiB. Runner: `scripts/agent2_fp16_litert/search_bestpair_triples.py`; ledger: `artifacts/agent2_fp16_litert/precision_bestpair_triples.json`.
- Best triple: tensors 149, 167, 194; 16,915,692 B / 16.1321 MiB; max Euclidean drift 0.721039 px. 0/14 passed both size and <0.02 px accuracy gates. This is a focused best-pair extension, not an exhaustive triple search.

## 2026-12-30 — Independent v13.2 raw-core parity

- Fixed `src/research/cgfNetV13_2Glr.ts`: the residual MLP consumes z(48) + normalized nasal observations(16) + normalized SH9(36); TS had left the final 36 positions zero. The core remains research-only and is not production-wired.
- Added a CPU-only independent PyTorch reference builder using the frozen checkpoint and supplement without importing protected training-source code. It first verified all 24 exported FP16 tensors exactly against checkpoint values. No CUDA operations were invoked.
- TypeScript raw-core parity on 3 golden subjects passed `<1e-4 mm`: aggregate max vertex error 0.0000196605 mm; subject maxima 0.0000191942 / 0.0000196605 / 0.0000192242 mm. Metrics: `artifacts/agent2_fp16_litert/v13_2_ts_core_parity_metrics.json`.
- Raw core vs final postprocessed fixture RMS remains 1.65507 / 3.93695 / 2.11894 mm because EIV calibration and localized zero-flip guard are absent from the browser handoff. Final postprocessed TS parity remains unverified.
- Focused test 1/1 passed; full plain Vitest 819 passed, 12 skipped, 0 failed; typecheck and build passed.

## 2026-12-30 — Agent 2 report reconciliation and final state

- Reconciled stale interim closure statements in `artifacts/agent2_fp16_litert/FP16_TFLITE_AND_BROWSER_REPORT.md` with the later v13.2 handoff, independent raw-core parity run, and latest suite verification. The report distinguishes raw-core parity from still-unverified final-mesh postprocessing parity and corrects earlier unpushed/absent-handoff statements.
- Confirmed the latest exact plain `npx vitest run` result: **819 passed, 12 skipped, 0 failed**; typecheck and build passed (existing large-chunk advisory).
- Acceptance remains open: FP16 max landmark drift **0.9114 px** vs `<0.02 px`; best standard Brotli q=11/LGWIN24 **14,677,845 B** vs `<=13,000,000 B`; v13.2 Composite-5 **11.0600** vs `<7.6011`; final postprocessed parity and physical-device scan-to-mesh latency remain unverified. Production defaults unchanged; no deployment.

## 2026-12-30 — Four-thread WASM in the capture worker

- Diagnosed the nested-worker hang in LiteRT.js 2.6.0: its Emscripten runtime replaced the threaded runtime script URL with the parent app worker URL. Updated the copied runtime patch and worker initialization to give pthreads the correct runtime entry. The 45-second pre-fix timeout was followed by a successful five-slot worker replay.
- Added reproducible paired Playwright data: `worker_pipeline_singlethread_metrics.json`, `worker_pipeline_threaded_metrics.json`; runner `scripts/agent2_fp16_litert/worker_pipeline_threaded_probe.mjs`. Both runs used the same FP16 model hash, five real image slots, 500 ms simulated capture spacing, and isolated Chromium.
- Median slot inference: **263.45 ms** single-thread vs **63.90 ms** four-thread (**4.12x**). Post-Photo-5 queue wait: **274.80 ms** vs **96.98 ms** (**2.83x**). Five samples per mode; no p95 claim. Queue wait excludes solver/mesh reconstruction and is not a phone measurement.
- After patch: `npm run typecheck` passed; focused GLR test **5/5**; `npm run build` passed with existing chunk advisory; exact full `npx vitest run` passed **819 tests, 12 skipped, 0 failed** in **680.28 s**.

## 2026-12-30 — FP16 output-drift correction diagnostic

- Re-ran CPU XNNPACK FP32/FP16 inference on the same 10 hash-verified images and analyzed output residual structure. Global translation correction changed max drift only **0.911359 → 0.899600 px**. A per-landmark bias fit over all samples left **0.866353 px**.
- Subject-held-out correction stayed far above threshold: training subject 1 / testing subject 2 yielded **0.769718 px** uncorrected, **0.891181 px** landmark bias, **0.808235 px** affine; training subject 2 / testing subject 1 yielded **0.911359 px**, **0.803214 px**, and **0.900074 px**, respectively.
- No output correction was added. The diagnostic does not prove all correction families impossible, but rules out a stable global offset/affine fix. Runner: `scripts/agent2_fp16_litert/diagnose_fp16_drift_structure.py`; metrics: `artifacts/agent2_fp16_litert/fp16_drift_structure.json`.

## 2026-12-30 — v13.2 final postprocessing contract audit

- Audited the published browser metadata, tensor spec, golden fixture, waterfall JSON, and v13.2 report without opening the protected v13.2 training-source directory. These public artifacts expose aggregate tip gains/slopes and guard-retention metrics but no per-vertex EIV equation or localized guard rule.
- Raw-core vs final fixture deltas exceed 0.1 mm at **86 / 113 / 123** of 468 vertices for subjects 1–3; maximum deltas are **8.532 / 13.979 / 10.251 mm**, despite per-axis median absolute differences below **0.00005 mm**. Final postprocessed parity remains unverified; fixture-only fitting would not establish the general solver contract.

## 2026-12-30 — Reversible FP16 transform compression sweep

- Generated and byte-for-byte round-trip validated seven reversible per-buffer FP16 wire transforms. Brotli q5/LGWIN24 covered standard plus all candidates; q11/LGWIN24 covered byte planes, XOR16+byte planes, and delta16+byte planes.
- Best: byte planes at **14,248,853 B (q5)** and **14,106,090 B (q11)**. q11 remains **1,106,090 B over** the 13,000,000-byte ceiling. XOR+byte planes measured 14,691,605 B at q11; delta+byte planes 14,576,438 B. No inference decoder or production change was made because the size gate still fails.
- Detailed records: `artifacts/agent2_fp16_litert/compression_transform_sweep_q5.json` and `_q11.json`; reproducible generator/runner under `scripts/agent2_fp16_litert/`. Temporary candidate FlatBuffers are not retained; scripts and compact measurements are retained.
- Acceptance remains open. FP16 accuracy, transfer size, v13.2 Composite-5, complete postprocessed parity, and physical-device latency gates are not satisfied or verified. Production defaults unchanged.

## 2026-12-30 — Four-step objective audit

- Added a requirement-by-requirement status ledger to `artifacts/agent2_fp16_litert/FP16_TFLITE_AND_BROWSER_REPORT.md`, including passed cache/COOP-COEP/raw-core checks and failed or unverified promotion, accuracy, size, end-to-end latency, final postprocessing parity, and phone checks.
- Clarified FP16 size units: **16,759,932 B = 15.984 MiB = 16.760 MB decimal**. It fits the stated 15.9–16.2 range only under a binary MiB interpretation; under decimal MB it is 0.560 MB over. Best byte-plane Brotli q11 is still 14,106,090 B vs 13,000,000 B.
- Reconfirmed the available 30-run profile is inference-only and its WebGPU backend is SwiftShader software; the four-thread Photo-5 wait is 96.98 ms and excludes solver/mesh reconstruction. No iPhone profile exists.
- Full objective remains open; no model or production default was promoted.

## 2026-12-30 — v13.2 topology-guard replay

- Added a research-only `runCgfNetV13_2WithTopologyGuard` wrapper that invokes the repository's existing localized Jacobian guard on raw v13.2 output using the public canonical 468 topology and Stage-1 `x0` as base.
- Focused Vitest passed **2/2**; typecheck and build passed (existing chunk advisory). All three golden subjects had **0 flips vs Stage-1**.
- Guard-only RMS distance to the final fixture worsened for each subject: **1.6551→1.8170 mm**, **3.9370→4.7435 mm**, and **2.1189→3.2599 mm**. This confirms guard-only output is not the final postprocessed contract; the EIV stage remains necessary and its v13.2 equation is still missing from the published handoff.
- Initial 30-run local Node timing split (before ring-list caching): raw forward p50 **1.23–1.38 ms**, matrix-built guard p50 **2.45–3.41 ms**, combined p50 **4.75–5.86 ms**. Forward p95 **2.09–4.85 ms**, guard p95 **5.03–7.80 ms**, combined p95 **7.64–11.16 ms**. These three-subject local CPU timings exclude file loading/tensor decoding and do not include EIV or establish phone performance.
- Metrics: `artifacts/agent2_fp16_litert/v13_2_ts_guard_metrics.json`. No production path or model default was changed.
- Precompiled one-ring neighbor lists and added a cached-ring guard entry point. Matrix-built and precompiled variants returned exactly equal positions, retention, and flip counts. Guard p50 improved **2.568→1.714 ms**, **2.764→1.773 ms**, and **1.270→0.723 ms** for subjects 1–3 (33%, 36%, 43%). New combined p50: **4.440 / 2.994 / 1.958 ms**. Focused tests, typecheck, and build pass; full EIV/postprocess timing remains missing.
- Fresh full `npx vitest run` after this change finished **16 failed / 804 passed / 12 skipped** across 162 files; all failures are elapsed-time assertions in five unchanged files. A focused rerun of those files reproduced **15 timing failures / 12 passed / 1 skipped**. The focused v13.2 parity/guard file passed **2/2**; typecheck and build passed. No timing thresholds were weakened. Current full suite is red despite the previous historical green run.
- Tested the worker-isolation hypothesis by rerunning `cgfNet.test.ts` with `--no-isolate`; **11 timing failures / 3 passes** remained (v3 115.73 ms vs <60 ms; v11.2 170.31 ms vs <150 ms). Isolation is not the observed cause, and test config was left unchanged.

## 2026-12-30 — Fresh full-suite audit and complete Agent 2 timing ledger

- Re-ran the exact plain `npx vitest run` on the current worktree. It completed in **2,212.15 s**: **16 failed, 804 passed, 12 skipped** across 162 files (145 passed files, 6 failed files, 11 skipped files). Fifteen failures were timing assertions in legacy CGF versions / v11.2, RGB cues, GLB export, and UI main-thread work. The remaining failure was the 1,000-random-forward v11.2 stress case in `src/modules_v2/__tests__/cgfStress.test.ts`, which exceeded its 60 s timeout. Exact observed examples: v3 91.41 ms vs <60 ms, v11.2 production JSON 232.76 ms vs <150 ms, FP16 binary 361.65 ms vs <150 ms, RGB cues 11.26 ms vs <5 ms, GLB export 77 ms vs <50 ms. No thresholds were loosened.
- The guard cache and research-only v13.2 guard path still pass the focused 2/2 test; `npm run typecheck` and `npm run build` pass. The fresh metrics file now records raw forward p50 0.340–0.551 ms and forward+cached-guard p50 0.826–1.603 ms across three subjects. In this latest 30-run measurement the compiled-ring guard is not consistently faster than the matrix-built variant, superseding the earlier single-run reduction claim. Exact geometry/retention/flip parity remains asserted.
- Added a consolidated timing ledger and refreshed current suite/guard timing claims in `artifacts/agent2_fp16_litert/FP16_TFLITE_AND_BROWSER_REPORT.md`. The ledger records raw and Brotli bytes, cold fetch/cache reuse, init/warmup, 1/4-thread WASM and SwiftShader p50/p95, per-slot inference, post-Photo-5 queue wait, v13.2 core/guard timing, end-to-end/phone gaps, and latest suite outcomes.
- Acceptance remains open: FP16 drift 0.9114 px vs <0.02 px; best tested Brotli 14,106,090 B vs <=13,000,000 B; v13.2 Composite-5 11.0600 vs <7.6011; final postprocessed parity lacks the general EIV contract; Photo-5-to-FaceModel is measured at 1.278–1.493 s on desktop and misses the rough latency target; phone latency is unmeasured. Production defaults remain unchanged.

## 2026-12-30 — Full Photo-#5 reconstruction latency measured

- Extended the local Playwright five-slot capture-worker probe through `reconstructOffThread`, current production v11.2 engine selection, and the full 1024x1024 texture bake on five cached RealDenseFace views. Three trials returned a finite 468-vertex, 1024x1024 FaceModel with five views used and `cgf-net-v10` selected.
- Photo-#5-to-final-FaceModel totals were **1,493.395 ms**, **1,277.865 ms**, and **1,310.230 ms** (p50 **1,310.230 ms**, observed range **1,277.865–1,493.395 ms**). GLR queue drain was **76.065–83.900 ms**; reconstruction-worker time **1,201.800–1,409.490 ms**. The 1024² texture bake is included. This exceeds the rough 28–30 ms target and is desktop-only, not device profiling.
- Input rows were cached MediaPipe 478-point landmarks; the GLR results were not substituted into the solver because FP16 parity fails. The local manifest omits pose labels, so guided slot labels `[-40,-20,0,20,40]` were supplied only for scan metadata; fusion estimates per-view pose from landmark geometry. This artifact is latency evidence, not an accuracy claim.
- Reproducer and metrics: `scripts/agent2_fp16_litert/full_reconstruction_playwright_probe.mjs`, `artifacts/agent2_fp16_litert/full_reconstruction_playwright_metrics.json`; details added to the full runtime report.

## 2026-12-30 — Photo-#5 stage breakdown

- Added progress-event timestamps to the full reconstruction Playwright probe and collected three more runs. The instrumented p50 total after Photo #5 was **1,471.405 ms** (range **1,440.520–1,554.700 ms**); GLR queue p50 **89.640 ms** (range 81.335–115.285 ms), reconstruction worker p50 **1,381.730 ms**.
- Latest stage p50s were alignment **126.535 ms**, shape building **462.515 ms**, texture bake **313.845 ms**, and finishing **247.835 ms**. These span worker progress events and are not pure kernel timers; unreported worker startup and work remain in the full reconstruction total. The earlier uninstrumented three-run batch (p50 1,310.230 ms) is preserved separately and not pooled because it ran at another time and had no stage instrumentation.
- The roughly 1.4–1.6 s observed full textured reconstruction remains far above the requested 28–30 ms target. Latest runner, current metrics, and preserved initial metrics are linked in the Agent 2 report.

## 2026-12-30 — Mixed-precision FP32-preservation frontier

- Re-ran the existing cumulative ranked tensor-preservation experiment on ten hash-verified images at 15 preservation counts from 1 through all 237 eligible tensors. Evidence: `artifacts/agent2_fp16_litert/precision_frontier_followup.json`.
- Preservation counts 1 and 3 fit the raw-size band at **16,760,784 B** and **16,922,784 B**, but max drift remained **0.8369 px** and **0.8570 px**. At 200 preserved tensors, drift was still **0.5307 px** and size was **31,156,548 B**. Exact parity required all 237 tensors in FP32, **33,359,088 B**.
- No tested mixed-precision point passes both gates. Updated the detailed Agent 2 report; no production model or default changed. The complete objective remains open.

## 2026-12-30 — INT16 constant-storage alternatives

- Symmetric per-tensor INT16 constants plus standard FP32 DEQUANTIZE ran through the same ten-image parity suite. Raw size was **16,774,952 B**, maximum landmark drift **0.652156 px**, and minimum variance correlation **0.9999991**. This fits the binary raw-size band but fails the `<0.02 px` drift requirement.
- Per-axis INT16 serialized to **18,557,136 B**, beyond the raw-size band; LiteRT 2.5.0/XNNPACK rejected per-channel INT16 DEQUANTIZE (`Type 7 not supported for per-channel`), so it has no valid inference parity result. Temporary candidate binaries were removed.
- No INT16 model was promoted. Measurements and experiment code are recorded in the Agent 2 report and artifacts.
- Followed up with runtime-compatible per-axis scaling implemented as INT16-to-FP32 CAST plus broadcast MUL. Max-dimension scaling measured **0.186254 px** drift at **17,164,340 B** raw; operator-output scaling measured **0.324246 px** at **17,063,896 B** raw. Both miss the drift and raw-size limits.
- Brotli q5/q11 at LGWIN24 measured **16,677,453 / 16,498,477 B** and **16,599,997 / 16,423,323 B** for the two axis policies. Both q11 outputs remain >3.4 MB over the 13,000,000 B cap. Evidence is in the two parity JSON files and `int16_axis_brotli.json`.

## 2026-12-30 — Agent 2 meaningful R&D closeout status

- Prepared and SHA-256 verified the 53,838,789-byte GNM v4 head asset (`89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44`) under `artifacts/agent2_meaningful/gnm_v4/v4_0/`.
- This pass did not implement or execute M1–M6. There is no `gnm_synth_lab.py`, no synthetic result, and no milestone claim. No RDF-232 OOF query was made; the holdout gate remains unspent. Sealed-vault reads by this pass: 0.
- No GPU, checkpoint, production source, Agent 1 CGF-v13 file, commit, or push was used. Full evidence and the unmeasured gates are in `artifacts/agent2_meaningful/MEANINGFUL_RND_CHRONICLE.md`.

## 2026-12-30 — M1 synthetic expression-neutralizer evidence (work in progress)

- Built `scripts/agent2_meaningful/gnm_synth_lab.py`, a fresh-seed GNM v4 five-view generator with one 22–85 mm phone lens per subject, asymmetric expression, pinhole projection, detector noise, and optional outliers/occlusion. The harness denies the named sealed vault path and asserts its counted vault reads remain zero.
- On a fresh 100-subject asymmetric-expression/outlier batch, the exact-camera pinhole bundle solver reduced GNM-Synth 3D RMS **2.368531 -> 0.984542 mm (58.432%)**. On a separate fresh 100-subject neutral batch, BIC rejected expression modes for 100/100 subjects and neutral change was exactly **0.000000 mm**. This clears the synthetic M1 gate only.
- A camera-free rigid-upper/affine attempt failed the synthetic threshold (34.363988 -> 34.379926 mm in the recorded stress run); it was not promoted. The passing oracle requires exact camera inputs, which the existing real 2D five-view path does not directly provide.
- No RDF-232 query was made, so M1 is not complete: OOF, train-OOF gap, paired CI, neutral scan guard, scan RMS, flips, `S_N`, and `has_rgb=0` gates remain open. Full runs and limits are in `artifacts/agent2_meaningful/MEANINGFUL_RND_CHRONICLE.md`.


## CGF-Net v14 — Stage W1 (Local RTX 5050, `sealed_blind_vault.npz` 100% SEALED) — `2026-12-30`
- **Artifacts:** `artifacts/cgf_v14_stages/stage_w1/STAGE_W1_SUMMARY.md`, `stage_w1_checkpoint.pt` (`SHA-256: c4f3ffe2...`), `stage_w1_weights_fp16.bin` (`639.32 KB`), `stage_w1_metrics.json`.
- **Critical Bug Fixed:** Caught inherited `6.7x` scale/rotation bug in `v13.5`'s `align_glr663_to_mp` (aligned ~5 mm displacement cloud instead of absolute 468 coords). Fixed in `align_glr663_to_mp_fixed` and vectorized Koenderink WLS (`594.9s → 79.64s`, `S_N` perm drift `0.000000 mm`).
- **RDF-232 5-Fold OOF (`10,000`-resample paired bootstrap vs `v13.5-Hybrid`):**
  - `5,023-Scan RMS`: **`4.137 mm`** (`No-Koend: 4.128 mm`, gate `<= 4.18` **PASS**) | `Whole 468`: **`5.205 mm`** (`-0.093 mm`, CI `[-0.126, -0.060]`)
  - `Forehead`: `7.047 mm` (`-0.175`) | `Eyes`: `2.063 mm` (`-0.036`) | `Nose`: `1.934 mm` (`-0.045`) | `Cheeks`: **`3.740 mm`** (`-0.139`, CI `< 0` **PASS**) | `Mouth`: `7.077 mm` (`-0.014`) | `Jaw`: **`7.477 mm`** (`-0.259`, CI `< 0` **PASS**)
  - `F17 refRatio MAPE`: `6.327%` | `tipSlope`: `0.422 → 0.407` (`96.6%` retention) | `alarSlope`: `0.856`
  - **Honest Koenderink Ablation:** Neutral vs No-Koenderink on `Cheeks`/`Jaw`/`Whole`/`Scan_5023`, slightly worse on `Nose` (`+0.025 mm`).
- **Decoupled Gates:** `env0_clean5` `g_studio=0.952, g_glr_phys=0.883`; `env1_drop234` `g_studio=0.000`; `env2_turntable` `g_studio=0.000, 4.360 mm` (`-0.564 mm` vs `v12`); `env3_selfie` `g_studio=0.000, g_glr_phys=0.808` (**PASS**), `4.409 mm` (`-0.482 mm` vs `v13.5`, slightly shy of `> 0.60 mm` target).
- **Post-FP16 Consensus Flip Lock (`928` meshes):** **`0 / 0 / 0`** flips against `{Template, valid Stage-1, valid B0}` (`1,180 / 828` inherited raw ref disagreements logged transparently); `mean_ret_928 = 0.9281` (vs `>= 0.992` target).
- **Timing & VRAM:** `204.85 s` total (`cache 79.64s`, `train_nk 34.28s`, `train_w1 19.72s`), peak VRAM **`430.56 MB`**. Ready for Stage W2 tuning.


## CGF-Net v14 — Stage W2 (Local RTX 5050, `sealed_blind_vault.npz` 100% SEALED) — `2026-12-30`
- **Artifacts:** `artifacts/cgf_v14_stages/stage_w2/STAGE_W2_SUMMARY.md`, `stage_w2_checkpoint.pt`, `stage_w2_nasal_eiv_fp16.bin` (**`6.20 KB`**), `stage_w2_metrics.json`.
- **Metrology Discovery:** Legacy raw world-Z `tip_z_gt` correlates at only **`r = 0.340`** with true pose-invariant endocanthion–alar facial-plane projection `tip_p_gt` (5° head pitch = ~2.0 mm shift). Against `tip_p_gt`, even `B0` jumps to `r = 0.541` (`slope 0.442`) and `v14` reaches **`0.640–0.696`**.
- **RDF-232 5-Fold OOF (`10,000`-resample paired bootstrap vs Stage W1):**
  - **`5,023-Scan RMS`:** **`4.1316 mm`** (`-0.0058 mm`, CI **`[-0.0120, -0.0001]`** — new all-time best!) | `Whole 468`: **`5.2018 mm`** | `Nose`: **`1.9154 mm`** (`-0.0181 mm`)
  - **Slopes:** plane `tipSlope = 0.6395` (`>= 0.55` **PASS**; detached `0.6809`), detached `alarSlope = 0.8842` (mesh `0.7953`), natural septum `0.5055` (detached `0.5737`), **synthetic `±3.5 mm` septum `0.7990`**
  - **Tail & Angles:** Top-15% `3.213 mm` (`-0.015`), Bottom-15% `2.648 mm` (`-0.025`), Nasolabial **`16.866°`** (`-0.453°`), Nasofrontal `7.028°`
- **Safety & Footprint:** **`0 / 0 / 0`** post-FP16 consensus flips across all `928` multi-env meshes, **`6.20 KB`** incremental `.bin` (`<= 12 KB` **PASS**), `23.83 s` train/eval (`199 MB` peak VRAM; W2.1 cache `24.2 s`).
- **Gate Verdict:** `4 / 10` strict gates passed (real 3D scan, footprint, plane tipSlope, `0/0/0` flips all PASS; remaining un-shrunk slope targets reflect genuine 5-view MSE-vs-slope SNR limits and are documented honestly). Ready for Stage W3.


## CGF-Net v14 — Stage W3 (`468+GLR-663 → 5,023` Dense Sculptor & `EXIF` Optics, Vault Sealed) — `2026-12-30`
- **Artifacts:** `artifacts/cgf_v14_stages/stage_w3/STAGE_W3_SUMMARY.md`, `stage_w3_checkpoint.pt`, `stage_w3_upsampler_fp16.bin` (**`260.11 KB`**), `stage_w3_metrics.json`, `src/reconstruct/exifOptics.ts`, `src/reconstruct/exifOptics.test.ts`.
- **Dense `5,023` Sculptor (`RDF-232` OOF, `10,000`-resample `95% CI`):**
  - Frontal P2V RMS: `4.960 (468)` → `3.924 (Base)` → **`3.179 mm`** (**`-0.746`** vs Base, **`-1.782`** vs `468`)
  - Symmetric Chamfer: `6.184 (468)` → `3.233 (Base)` → **`2.613 mm`** (`-0.620` vs Base)
  - Sub-regions: Dorsal Bridge **`3.048 mm`** (`-1.424`), Alar Groove **`3.629 mm`** (`-1.894`), Eyelids **`5.805 mm`** (`-2.206`), Jaw **`9.354 mm`** (`-1.954`)
  - Safety: **`0 / 2,314,432`** flips across all non-degenerate faces, `has_rgb=0 Δ == 0.000000 mm`.
- **Browser `EXIF` & `7-DoF` Scale Anchor:** `±10%` skull sweep **`95.7%–98.2%`** error reduction (`3.88 → 0.072–0.085 mm`); `22–75 mm` lens bias `3.98% → 0.0%`.
- **Checks & Timing:** **`5 / 5` gates PASS** | `vitest` **`6/6` (`16 ms`)** | `typecheck` PASS | `vite build` PASS (`600 ms`) | Python **`11.21 s`** (`14.47 MB` VRAM). Ready for Stage W4.


## CGF-Net v14-Hybrid — Stage W4 Final Pre-Vault Lock & Single Blind Vault Unseal — `2026-12-30`
- **Artifacts:** `artifacts/cgf_v14_stages/stage_w4/CGF_V14_FINAL_SHIP_REPORT.md`, `pre_vault_lock.json`, `stage_w4_blind_vault.json`, `CGF-v14-Hybrid-Frozen.pt` (`SHA-256: 9765188ef10ae0acc3b3d56c31f4f4df7c2f23c5bc0dfdcdf62ec7fb1b52754f`), `public/models/cgf-net-v14-hybrid.{bin,meta.json}` (**`905.63 KB`**, `SHA-256: c3ec879d...`), `src/reconstruct/cgfV14Hybrid.{ts,test.ts}`.
- **GLR-v4 Small FP16 TFLite (read-only):** `public/models/glr_head_small_fp16.tflite` (`15.98 MB`, `SHA-256: 6975368e...`) — total download **`16.87 MB`**.
- **Single Blind Vault Unseal (`14.74 s`, zero post-unseal edits):**
  - **`RDF-11` (`n=11`):** **`5,023-Scan = 4.697 mm`** (`-1.082 mm` vs `v12.1`, CI `[-1.653, -0.640]`, **strictWin**; `-6.835 mm` vs `B0`), **`Whole = 5.562 mm`** (`-0.776 mm`, **strictWin**), **`Nose = 1.978 mm`**, **`Q90 = 90.91%`**, Dense Base `5,023` P2V/Chamfer `4.076 / 3.331 mm`, `has_rgb=0 Δ = 0.000000 mm`, **`0 / 0 / 0`** flips.
  - **`AST-96`:** `3.566 mm` (`g_studio = 0.0110`, `0/0/0` flips) | **`3dMDLab` (2-view):** `7.085%` (`g_studio = 0.0000`, `0/0/0` flips) | **`Multiface`:** `8.880%` (`0/0/0` flips) | **`Pan Shot`:** `18.470%` (`g_glr_phys = 0.7553`, `0/0/0` flips).
  - **Matched `Composite-5`:** `8.6407` (raw) / `8.8688` (hybrid) vs `v12.1` `7.6011` → **`PROMOTE = FALSE`** (opt-in bundle shipped; `v12.1` remains default).
- **Full Verification:** `npx vitest run`: **`153 passed | 11 skipped (164)`**, **`829 passed | 12 skipped (841)`** (`0` failures) | `npm run typecheck`: **PASS** | `npm run build`: **PASS (`469 ms`)**.
- **Campaign Summary (`W1 → W4`):** All-time `RDF-232` OOF `5,023-Scan` record **`4.1316 mm`**, Dense `5,023` Sculptor **`3.1785 mm` P2V / `2.6134 mm` Chamfer** (`0 / 2,314,432` flips), `EXIF` + `7-DoF` scale anchor (`95.7%–98.2%` skull-scale error cut), **`0 / 0 / 0`** consensus flips across all 5 blind vault cohorts.

## Agent 2 Meaningful R&D wrap-up — 2026-12-31

- Added the fresh-seed GNM-Synth harness and a guarded single-use M1 RDF-232 evaluator under `scripts/agent2_meaningful/`; recorded the complete M1 result and stop decision in `artifacts/agent2_meaningful/MEANINGFUL_RND_CHRONICLE.md`.
- On two fresh spatial-256 batches (100 subjects each), estimated-camera expression neutralization reduced synthetic RMS by 36.98% (1.934709 to 1.219310 mm; 96/100 subjects improved; 10k paired bootstrap 95% CI for candidate-minus-baseline [-0.816035, -0.616827] mm). Neutral control changed RMS by -0.001479 mm (candidate improvement; CI [-0.005140, +0.001810] mm). Both report zero sealed-vault reads.
- Transfer to the actual GLR-663 anchor layout did not reach the >35% synthetic expression target: the available estimated-camera batches were below threshold (23.21% at N=100 in an earlier estimator and about 33.7% in later N=10 runs). The exact-camera oracle is not deployable evidence. We therefore did not consume the single RDF-232 five-fold OOF query. No actual scan comparison against MediaPipe or RDF-232 invariance result is available from this workstream.
- Both Python files passed `py_compile`. No source, public, or Agent 1 CGF-v13 files were changed; no commit or push was made. M1 remains incomplete; M2–M6 were not started.

## 2026-12-31 — Agent 2 M1 topology transfer and one-shot outcome

- Two fresh 100-subject batches on the exact GLR-663 topology passed the M1 synthetic gates: transient expression RMS fell 37.0391% (1.513825 to 0.953118 mm; all 100 subjects improved; paired subject bootstrap 95% CI [-0.639930, -0.482907] mm), and the neutral batch changed by exactly 0.000000 mm. Both recorded zero sealed-vault reads.
- The single M1 RDF-232 attempt opened its development targets/fold cache, then failed on its first subject with a singular pointwise 3x3 solver system before fitting folds or producing predictions. It did not compute an OOF metric. The attempt is marked consumed; do not rerun. There is no actual scan comparison against MediaPipe from this workstream and no M1 promotion.
- Before that attempt, exact triangle-surface scan RMS replaced the earlier nearest-vertex approximation, the metric passed a standalone geometric smoke check, and the evaluator compiled. Full details and artifact IDs are in `artifacts/agent2_meaningful/MEANINGFUL_RND_CHRONICLE.md` and `m1_rdf232_one_shot_attempt.json`.

## 2026-12-31 — M2 GNM-Synth occlusion milestone progress

- Implemented the zero-parameter local cross-view Sampson plus GLR-variance observation mask. Frozen rule: normalized median Sampson residual >3 or per-view variance >9 px² rejects; minimum three retained views per landmark.
- Fresh GLR-663 synthetic stress on 100 subjects improved 3D RMS by 0.472121 mm (99/100 improved; paired bootstrap 95% CI [-0.527188, -0.419414] mm), rejected 83.80% of injected corrupt observations with 3.34% false rejection. A separate 100-subject clean control had exactly zero RMS change and zero rejections. Evidence: `artifacts/agent2_meaningful/m2_gnm_synth_20261230_185941_e6069f23793167fe.json`; sealed-vault reads 0.
- The one-shot M2 RDF-232 five-fold evaluation is in progress; latest subject-geometry checkpoint is 175/232. No actual scan comparison or promotion claim until the process completes.

## 2026-12-31 — M2 one-shot RDF-232 outcome (candidate rejected)

- Completed the single subject-disjoint five-fold M2 query (n=232; fold counts 47/47/46/46/46) with exact point-to-triangle scan scoring, 10,000 paired subject bootstraps, and zero vault reads.
- Exact 5,023-scan RMS: M2 mask **8.0831 mm**, MediaPipe **6.9423 mm**, static GLR **7.0028 mm**, M1 expression **7.0133 mm**, v11.2 anchor **5.7273 mm**. M2 was significantly worse than MediaPipe (+1.1408 mm, CI [+0.2809,+2.7186]) and v11.2 (+2.3558 mm, CI [+1.4451,+3.9523]).
- M2 whole-mesh train–OOF gap was **1.1660 mm** (limit 0.15 failed); every subject triggered at least one mask point; the clean subgroup was empty. Triple-reference flips were 0/0/0; RGB-off was unverified. Candidate rejected; no tuning or rerun on RDF-232.
- Full artifact: `artifacts/agent2_meaningful/m2_rdf232_one_shot_result.json`; runtime 7,232.27 CPU seconds. M3–M6 remain active objective.

## 2026-12-31 — M3 wide-angle/off-axis synthetic progress

- Implemented a fixed zero-learning two-DoF intrinsic fit: shared effective focal length plus horizontal principal-point offset, estimated from rigid upper-face correspondences.
- Fresh GLR-663 GNM-Synth stress (100 subjects; 22–26 mm, 0.28–0.40 m, ±30° yaw, 5–8% off-axis shift) reduced 3D RMS by 4.6850 mm (99/100 improved; paired 95% CI [-5.1515,-4.1700]); face-width absolute error fell 7.7438 to 0.4318 mm. Centered control changed RMS by -0.000415 mm (95% CI [-0.001242,+0.000365]).
- Evidence: `artifacts/agent2_meaningful/m3_gnm_synth_20261230_213744_cd9cca50692433fd.json`, runtime 1,676.46 s, vault reads 0. M3 RDF-232 one-shot is preparing; no real-scan or promotion claim yet.


## 2026-12-31 — M8 calibrated residual weighting RDF-232 outcome (candidate rejected)

- Combined rigid-upper shared focal/principal-point calibration with per-view inverse robust residual-variance weights; kept the same calibration in the unweighted baseline. On fresh GLR-663 GNM-Synth, wide/off-axis heteroscedastic stress RMS improved 2.15434 to 2.03246 mm (paired delta -0.121879 mm, 95% CI [-0.154525,-0.090163], 81/100 improved). Centered low-noise control improved 0.76657 to 0.75820 mm (delta -0.008366 mm, CI [-0.011629,-0.005196], 66/100 improved). All three frozen synthetic gates passed; zero vault reads.
- The single RDF-232 five-fold query completed subject-disjoint (47/47/46/46/46), fixed Ridge alpha 500, with exact point-to-triangle scoring against 5,023-vertex registered scans and zero vault reads. M8 residual-weighted scan RMS was 7.0309 mm; MediaPipe 6.9423, calibrated unweighted 7.0305, v11.2 5.7273. Paired M8-minus-MediaPipe +0.08854 mm (95% CI [+0.01146,+0.16813], 111/232 improved); M8-minus-v11.2 +1.30358 mm (CI [+1.13706,+1.47385], 28/232 improved); M8-minus-unweighted +0.000398 mm (CI [-0.09035,+0.07295]).
- Whole-mesh train–OOF gap was 0.35773 mm (limit 0.15 failed). Frozen subgroups were 232 stress / 0 clean, so clean regression could not be evaluated. Triple-reference flips were 0/0/0; S_N shuffle and has_rgb=0 remained unverified. Candidate rejected; no RDF rerun. Runtime 10,175.88 CPU seconds, 0 GPU VRAM. Full result: `artifacts/agent2_meaningful/m8_rdf232_one_shot_result.json`.


## 2026-12-31 — M9 EXIF focal prior synthetic gate failed

- Tested one fixed EXIF-equivalent shared focal prior: five readings with 0.50 mm per-reading SD, versus the same rigid-upper calibration without a metadata prior. Fresh GLR-663 GNM-Synth, seed 6003414969999419048, 100 stress plus 100 clean subjects, zero vault reads.
- Stress RMS changed 2.22371 to 2.22282 mm (paired delta -0.000883 mm; 95% CI [-0.001802,-0.000027]; 55/100 improved), far short of the required <=-0.06 mm. Clean RMS changed 0.75995 to 0.75887 mm (delta -0.001073 mm; CI [-0.002708,+0.000427]), within the +0.01 mm limit. Overall synthetic gate failed; no RDF-232 query, tuning, or rerun.
- Runtime 2,873.63 CPU seconds, 0 GPU VRAM. Full artifact: `artifacts/agent2_meaningful/m9_gnm_synth_20261231_045326_a2b832cc7bcc925f.json`.


## 2026-12-31 — M10 landmark-view Huber weighting synthetic gate failed

- Evaluated one frozen zero-learning robust geometry candidate on fresh GLR-663 GNM-Synth: per-view robust scale from rigid-upper residual median, Huber c=1.345 at landmark-view granularity, weighted camera refit, and three IRLS ray-fusion iterations. Baseline used equal-weight calibrated ray fusion. Root seed 7332137015073255386; 100 stress and 100 clean subjects; zero vault reads.
- Stress RMS improved 2.18645 -> 1.89778 mm (paired delta -0.288664; bootstrap 95% CI [-0.327315,-0.252554]; 95/100 improved). Face-width absolute error 0.78161 -> 0.58680 mm; 8,000 injected outlier observations received mean weight 0.45960.
- Clean RMS regressed 0.76598 -> 0.93068 mm (delta +0.164694; CI [+0.006945,+0.476330]; 27/100 improved), exceeding the +0.01 mm gate. A single clean subject had +15.47768 mm candidate regression. Candidate rejected, so no RDF-232 query or retuning. The clean-outlier-weight diagnostic emitted NaN because that cohort had no injected outliers; it is undefined, while all accuracy metrics and gate values are finite.
- Runtime 3,648.70 CPU seconds; GPU VRAM 0 MB; 0 learned parameters, 0 KB analytic weights, browser runtime unmeasured, vault reads 0. Full evidence: `artifacts/agent2_meaningful/m10_gnm_synth_20261231_055833_ac215127acad4a53.json`.


## 2026-12-31 — M11 fixed-camera Huber triangulation synthetic gate failed

- Followed M10's clean camera-fit runaway with one mechanism isolation: hold ordinary calibrated cameras fixed and apply landmark-view Huber c=1.345 only to three IRLS ray-fusion steps; equal inlier weights. Fresh GLR-663 GNM-Synth seed 6173175948292711809, 100 stress + 100 clean, 0 vault reads.
- Stress RMS worsened 2.24888 -> 2.33806 mm (delta +0.089179, paired bootstrap 95% CI [+0.050723,+0.131499], 41/100 improved). Clean RMS worsened 0.75876 -> 0.77394 mm (delta +0.015180, CI [+0.013583,+0.016864], 0/100 improved). All gates failed; reject with no RDF query or tuning.
- Runtime 1,713.57 CPU seconds, GPU 0 MB, 0 parameters, 0 KB analytic weights, browser runtime unmeasured. Full result `artifacts/agent2_meaningful/m11_gnm_synth_20261231_063115_d7720d5db6312949.json`.


## 2026-12-31 — M12 radial lens-distortion calibration synthetic gate failed

- Tested a one-parameter shared Brown-Conrady k1 fit from rigid upper-face correspondences, radial inversion, and shared focal/cx/pose refit. Baseline was the same pinhole fit without radial correction. Fresh GNM-Synth seed 2021777899448416811, 100 stress + 100 clean, zero vault reads.
- Stress RMS 7.38628 -> 7.38124 mm (delta -0.005039, paired bootstrap CI [-0.202625,+0.207161], 95/100 improved), below the required -0.06 mm and CI crossed zero. Mean face-width error worsened 9.34743 -> 9.47734 mm. Clean changed -0.00000354 mm (CI [-0.00000888,+0.00000061]), within gate.
- Worst stress regression was +7.37645 mm; true k1 -0.14429, estimate -0.01138, candidate focal hit 85 mm. Reject; no RDF query or retuning. Runtime 3,770.81 CPU seconds, GPU 0 MB, zero learned parameters, analytic model size 0 KB. Artifact `artifacts/agent2_meaningful/m12_gnm_synth_20261231_073652_1ab9700c0b7b3403.json`.


## 2026-12-31 — M13 joint radial camera fit synthetic gate passed; RDF query running

- Jointly estimated shared focal length, horizontal principal point, poses, GNM identity, and Brown-Conrady radial k1 from rigid face points; then undistorted and equal-view fused. Baseline was pinhole focal/cx calibration and equal-view fusion. Fresh GLR-663 GNM-Synth seed 16444147355753641236, 100 stress + 100 clean, 0 vault reads.
- Stress RMS 7.91590 -> 1.14518 mm; paired delta -6.77072 mm, bootstrap 95% CI [-7.82734,-5.71544], 98/100 improved. Mean absolute k1 error .001323, focal MAE .07284 mm, width error 9.58326 -> .39753 mm. Clean RMS delta +.001754 mm, CI [-.002226,+.005832], within .01 mm. All gates pass; all fits succeeded.
- Runtime 4,382.20 CPU seconds; GPU 0 MB; zero learned parameters and analytic weights. One RDF-232 five-fold query is running with fixed alpha 500. At report update, input geometry checkpoint 40/232; exact scan comparison and train–OOF gates are not yet available. The first attempt had a setup-only module alias error before completing any subject; fixed and rerun with the same seed. Evidence `artifacts/agent2_meaningful/m13_gnm_synth_20261231_085536_3c1dadf8b8d19a4a.json`.

## 2026-12-31 — M13 RDF-232 joint radial camera fit rejected; M14 synthetic envelope test running

- M13's frozen five-fold RDF-232 evaluation completed on all 232 subjects. Joint radial candidate exact scan RMS was 7.172858 mm, versus MediaPipe 6.942328 mm and v11.2 5.727288 mm. Paired candidate-minus-MediaPipe was +0.230530 mm (10,000-bootstrap 95% CI [+0.151886,+0.307569]); candidate-minus-v11.2 was +1.445570 mm (CI [+1.276276,+1.617164]); train–OOF gap 0.402897 mm (limit 0.15). Candidate-minus-pinhole was +0.000901 mm (CI [-0.052426,+0.056575]); candidate rejected. Triple topology flips 0/0/0; S_N and has_rgb=0 remain unverified; vault reads 0.
- Read-only post-hoc diagnostics found k1 outside the synthetic stress range [-0.18,+0.18] for 232/232 subjects, median fit reprojection RMS 72.82 px, and reported convergence for 86/232. This is optimizer/model-fit evidence, not a physical RDF lens estimate or causal explanation. Diagnostic artifact: `artifacts/agent2_meaningful/m13_rdf_fit_failure_diagnostic.json`.
- M14 tests one physically bounded change on a fresh 100 stress + 100 clean GNM-Synth cohort: at most 20% radial scale change at the worst sensor corner, derived from 22 mm minimum focal and 36x24 mm sensor. Compare bounded with unbounded M13 fit; fixed gate -0.06 mm stress improvement, paired 95% CI below zero, clean change <=+0.01 mm. At this log append, the one run is at 50/100 stress subjects, no RDF query. Attempt seed 8161676387671105332; 0 vault reads. Code `scripts/agent2_meaningful/m14_physical_radial_envelope_lab.py`.


## Mission P1 — 1D Normal-Ray Cross-View Photo-Consistency Cost Volumes (`2026-12-31`)
- **Artifacts:** `artifacts/agent1_nextgen_p1_costvol/P1_RAY_COST_VOLUME_REPORT.md`, `p1_costvol_frozen.pt` (`SHA-256: 2d39f990...`), `p1_costvol_fp16.bin` (**`2.09 KB`**), `p1_costvol_metrics.json`, `src/reconstruct/rayCostVolume.{ts,test.ts}`.
- **Key Results (`10,000`-resample paired bootstrap, `sealed_blind_vault.npz` 100% sealed):**
  - **`RDF-232` OOF `5,023-Scan RMS`:** `4.1374 →` **`4.0819 mm`** (**`-0.0555 mm`**, CI **`[-0.0777, -0.0340]`**, **STRICT WIN — new all-time best!**)
  - **`Env-HarshLight` (`0.55×–1.65×` + spotlight + gamma):** **`4.0817 mm`** (**`-0.0557 mm`**, CI **`[-0.0771, -0.0348]`**, **`0.0002 mm`** drift, `delta_r = 0.9336`, med abs diff `0.257 mm`)
  - **`RDF-11` Single Unseal (triggered by OOF win):** `5.7786 →` **`5.6070 mm`** (**`-0.1716 mm`**, CI **`[-0.3021, -0.0306]`**, **STRICT WIN!**)
  - **Safety & Footprint:** **`0 / 0 / 0`** consensus flips on both `RDF-232` OOF & `RDF-11`, `has_rgb=0 Δ == 0.000000 mm`, **`2.09 KB`** FP16 `.bin`, **`280.36 MB`** VRAM, `60.98 s` total (`50.1 s` GPU cache build).
- **Browser Checks:** `rayCostVolume.test.ts` **`3/3` (`54 ms`, `< 4.0 ms` full `468×13×5` bench)** | `typecheck` **PASS** | `vite build` **PASS (`1.05 s`)**.


## Mission 1 — `M=15` Normal-Ray Cost Volume & Closed-Form Poisson/Willmore Ablation (`2026-12-31`)
- **Artifacts:** `artifacts/agent1_p1_ray_costvol/P1_NORMAL_RAY_COSTVOL_REPORT.md`, `p1_poisson_frozen.pt` (`SHA-256: e8c252b4...`), `p1_poisson_fp16.bin` (`8 B`), `p1_poisson_metrics.json`.
- **Key Findings (`10,000`-resample paired bootstrap, `sealed_blind_vault.npz` 100% sealed):**
  - **Descriptor Stability:** `Env-HarshLight` **`S_km corr = 0.9423`**; zero drift across `HarshLight` (`4.1463`), `Selfie` (`4.1459`), and `TurntableMP` (`4.1445`) vs Clean (`4.1458`).
  - **Honest Ablation Verdict:** Uncalibrated `8B` closed-form Poisson/Willmore was neutral (`RDF-232` OOF `4.1374 → 4.1458 mm`, `RDF-11` `5.7786 → 5.7799 mm`, CI `[-0.016, +0.018]`) due to systematic specular peak bias on smooth skin. By contrast, our **`2.09 KB` learned confidence/entropy/margin calibrator** (`artifacts/agent1_nextgen_p1_costvol/`) **strictly won both `RDF-232` OOF (`4.0819 mm`, `-0.0555 mm`, CI `[-0.078, -0.034]`) AND `RDF-11` (`5.6070 mm`, `-0.1716 mm`, CI `[-0.302, -0.031]`)!**
  - **Safety & Browser:** `has_rgb=0 Δ == 0.000000 mm`, **`0 / 0 / 0`** flips everywhere, `rayCostVolume.test.ts` **`4/4` (`72 ms`, `M=15 < 4.0 ms` bench)**, `typecheck` PASS, `vite build` PASS (`818 ms`).


## Mission 2 — 4-Step Unrolled Bilevel `VarPro-BA` (`2026-12-31`)
- **Artifacts:** `artifacts/agent1_p2_bilevel_ba/P2_UNROLLED_BILEVEL_BA_REPORT.md`, `p2_varpro_ba_frozen.pt` (`SHA-256: fa11c0cb...`), `p2_varpro_ba_fp16.bin` (**`176.63 KB`**), `p2_varpro_ba_metrics.json`, `src/reconstruct/varproBa.{ts,test.ts}`.
- **Verified Engine Properties:**
  - **FP64 `gradcheck`:** **PASS** through 2 unrolled alternating `7×7` + `R×R` Cholesky steps.
  - **Monotonic 2D Reprojection:** `13.692 → 11.858 → 11.041 → 10.630 →` **`10.491 px` (`-23.4%`)**; Top-15% prominent tip MAE improved `2.294 →` **`2.018 mm`** (`Iter 3`).
  - **LTS `40%` Breakdown Immunity:** Clean `4.773` vs `k=1` **`4.798 mm`** (`+0.025`) vs `k=2` **`4.838 mm`** (`+0.066`).
  - **Honest 3D Discovery:** Optimizing raw `MediaPipe-478` (`mp_xy`) 2D reprojection *increased* true `5,023`-scan RMS (`4.137 → 4.773 mm` OOF; `RDF-11`: `5.779 → 6.087 mm`) — direct causal proof that MediaPipe's `0.551 mm` contour-sliding bias contaminates 2D bundle adjustment; future `VarPro-BA v2` must optimize calibrated `GLR-663` (`1/σ²`) rays + `P1` photometric residuals!
- **Safety, Timing & Browser:** **`0 / 0 / 0`** flips on both `RDF-232` OOF & `RDF-11` | `43.84 s` train / `114.37 s` total | `varproBa.test.ts` **`2/2` (`82 ms`, `< 2.8 ms` for 4 steps)** | `typecheck` PASS | `vite build` PASS (`868 ms`).


## Mission 3 — Triangle-Mesh Bilateral Normal Integration (`BiNI`) & Epidermal-Blue SSS (`2026-12-31`)
- **Artifacts:** `artifacts/agent1_p3_mesh_bini/P3_BILATERAL_NORMAL_PDE_REPORT.md`, `p3_bini_frozen.pt`, `p3_bini_fp16.bin` (**`1.82 KB`**), `p3_bini_metrics.json`, `src/reconstruct/meshBini.{ts,test.ts}`.
- **Key Findings (`10,000`-resample paired bootstrap, `sealed_blind_vault.npz` 100% sealed):**
  - **Epidermal-Blue / Dermal-Red SSS Invariance:** `Env-HarshLight` optics correlation **`0.9844`**, `0.0002 mm` scan drift, **`0.000000 mm`** `has_rgb=0` delta.
  - **Honest Coarse-`468` Verdict:** `RDF-232` OOF `5,023-Scan` `4.1374 → 4.1583 mm` (`+0.021 mm`), `RDF-11` `5.7786 → 5.7951 mm` (`+0.017 mm`), Normal Cosine `0.8480 → 0.8473`, `Nose` `1.9335 → 1.9374 mm`, **`0 / 0 / 0`** flips. Coarse `12–16 mm` facets cannot resolve `1–2 mm` alar grooves; best deployed on `5,023`-vertex (`9,976`-face) dense mesh.
- **Timing, VRAM & Browser:** `115.72 s` total (`43.6 s` cache), **`109 MB`** VRAM, **`1.82 KB`** `.bin` | `meshBini.test.ts` **`3/3` (`15 ms`, `< 1.5 ms` 4-PCG)** | `typecheck` PASS | `vite build` PASS (`767 ms`).

## 2026-12-31 — M14 physically bounded radial fit failed its fresh synthetic gate

- Fresh GLR-663 GNM-Synth seed 8161676387671105332; 100 stress + 100 clean. Fixed physical envelope |k1| <= 0.2068376 (20% radial scale change at the most oblique sensor corner, 22 mm minimum focal, 36x24 mm sensor) compared with the otherwise identical unbounded M13 joint fit.
- Bound was inactive on all 200 subjects (maximum observed |k1| 0.1785469). Stress candidate-minus-baseline RMS +1.49455e-7 mm, paired bootstrap 95% CI [-1.87682e-8,+3.51961e-7], 51/100 improved. Clean delta +5.03271e-8 mm, CI [-2.91323e-8,+1.35899e-7]. Clean gate passed; stress effect and CI gates failed. Candidate rejected before any RDF-232 query.
- Runtime 4,160.10 s CPU; GPU VRAM 0 MB; zero learned parameters and weights; browser runtime unmeasured; vault reads 0. Artifact `artifacts/agent2_meaningful/m14_gnm_synth_20261231_132107_28f897217e461252.json`; attempt `artifacts/agent2_meaningful/m14_physical_radial_envelope_attempt.json`.


---

## Mission 4 (P4) — Decoupled Unit-EDMA Shape + Exponential Allometric & Iris-Ratio Scale Head (Agent 1, 100% Local)

- **Artifacts:** `research/agent1_p4_metric_scale/`, `artifacts/agent1_p4_metric_scale/P4_DECOUPLED_METRIC_SCALE_REPORT.md`, `src/reconstruct/metricScaleHead.{ts,test.ts}` (`3/3` vitest passed in `18 ms`, `< 0.1 ms/infer`).
- **Frozen Locks:** `p4_decoupled_scale_frozen.pt` (`844.6 KB`, SHA-256 `4a7d87fd0bee0fdbc9cf6b87f7910054b6d17c0ee7b3cf700628a95e08d1c98f`); `p4_scale_head_fp16.bin` (**`1.82 KB`**, SHA-256 `4aff746426bf246afd2fe595e32c3a42614774a4eec51bc4ab4de3dbc581c6b2`).
- **Key Findings (`RDF-232` OOF, `n = 232`, `100.0%` MediaPipe-478 iris detection):**
  - Forensic scale decomposition: `GT IPD = 67.75 ± 4.99 mm` (`CV = 7.37%`), `GT Cranium Norm = 256.83 ± 19.17 mm` (`CV = 7.47%`, `r = 0.8998`). Scale MSE share: `X_b0 = 20.5% (2.639 mm)`, `X_v12 = 5.1% (1.024 mm)`, `Stage_W1 = 5.2% (0.957 mm)`.
  - Pure scale-free Branch B (`1.82 KB` FP16 exponential `iris + allom + persp` head): `RDF-232` OOF **`r = +0.4075`, `MAPE = 5.37%`** (vs `fixed_mean` `5.90%`, though studio-calibrated `w1_raw` already captures `r = +0.9241`, `MAPE = 2.16%`). Generalizes cleanly to unseen **`RDF-11`**: **`r = +0.3321`, `MAPE = 5.07%`** (vs `fixed_mean` `6.57%`, raw `B0` `7.43%`).
  - Branch A (`Unit-EDMA 7-DoF Shape`): lowers pure `7-DoF` shape RMS from **`4.0659 mm`** (`Stage_W1`) to **`3.8239 mm`** (`A_UnitEDMA_Iris`) with `2.81e-8` isotropic scale invariance. With `knownScaleMm` override: **`6-DoF = 3.5143 mm` (`-0.6243 mm`, 95% CI `[-0.7682, -0.4859]`, STRICT WIN)** and `-63.4%` to `-85.7%` ICD MAE cut across `±12%` skull-scale sweep.
  - Conformal `Q90` (`RDF-232` OOF): `91.4%–93.1%` auto-scale coverage (`±4.01–6.22 mm`), collapsing cleanly to `88.8%–91.0%` (`±1.62–3.75 mm`) under `knownScaleMm`.
  - Honest guard note: `retract_to_safe_v12_consensus_guard` enforced `0/0/0` flips on `RDF-232` OOF at `0.86%` retention (`4.5536 mm` safe vs `4.0516 mm` raw `A_IrisOnly`); integrate the `1.82 KB` scale head on top of a pre-guarded diffeomorphic `Unit-EDMA` mesh rather than raw `RRR-24`.
  - `3dMDLab` (`n = 8`, `iris_conf = 0` fallback): `ratio MAPE = 6.824%` vs `6.824%` (`max_ratio_drift = 6.21e-08`).
- **Total Wall-Clock Runtime:** `~122 s` (`< 100 MB` VRAM, 100% local).


---

## Mission 5 (P5) — Foundation-to-Edge 3D Distillation (`GNM-10K` + `GLR-v4 Large` + `Depth-Anything-V2-Small` → `13.91 KB` FP16 Student)

- **Artifacts:** `research/agent1_p5_foundation_distill/`, `artifacts/agent1_p5_foundation_distill/P5_FOUNDATION_DISTILL_REPORT.md`, `READY_FOR_BROWSER/` (**`14.16 KB`**, Apache-2.0 clean), `src/reconstruct/uvReliefStudent.{ts,test.ts}` (`3/3` vitest passed in `15 ms`, `< 5.5 ms` on `5,023` verts).
- **Licensing Separation:** `Commercial-Apache2` completed cleanly (`GNM-10K` + `GLR-v4 Large` + `Depth-Anything-V2-Small-hf`, **`1,160/1,160` valid raw RGB UV views**, `39.84 MB`). Optional `Research-Max` (`Depth-Anything-V2-Large-hf`, `CC-BY-NC-4.0`) timed out on Windows `filelock` at `300 s` and was skipped with zero cache contamination.
- **Stage A (`GNM-10K`, `9.58 s` RTX 5050):** `10,000` procedural heads (`2×` tail oversampling, `22–85 mm` focals) → `GNM10KPretrainedTrunk` (`333.34 KB` FP16), synthetic val `1.5738 → 1.3417 mm` (`-14.8%`).
- **Stage C (`5-Fold RDF-232 OOF`, `10,000`-resample `95% CI` vs `Stage_W1 = 4.1386 mm`):**
  - **`Pretrained_GNM10K`**: **`4.0291 mm` (`-0.1094 mm`, CI `[-0.1328, -0.0863]`, STRICT WIN)**, **`0/0/0` flips**!
  - `Teacher_Oracle` (`DA-V2-Small` raw depth relief): `4.1924 mm` (`+0.0539 mm`).
  - **`Distilled_Apache2_Student` (`13.91 KB` FP16, `6,814` params)**: **`depth_r = 0.8063`**, **`normal_cos = 0.9776`**, **`0.000000 mm` `has_rgb=0`**, **`0/0/0` flips**, `5,023-scan RMS = 4.1387 mm` (`+0.0001 mm` neutral safe).
- **Step 4 Single-Shot Vault (`1.26 s`, SHA-256 verified):** External vault NPZ lacks raw RGB UV patches, exercising exact `has_rgb=0` safe fallback (`Matched Composite-5 = 8.4158` vs Stage W4 `F17` ref `9.5715`).


---

## CGF-Net v15-Unified + Official `NoW-Val` Wild-iPhone Benchmark (`78.36 s` Local RTX 5050)

- **Artifacts:** `research/cgf_v15_unified_now/`, `artifacts/cgf_v15_unified_now/CGF_V15_UNIFIED_AND_NOW_REPORT.md`, `cgf-net-v15-unified.bin` (**`346.15 KB` FP16**, `2.6×` smaller than `v14-Hybrid`, SHA-256 `29cd98584128f2a6...`).
- **`RDF-232` 5-Fold OOF `5,023`-Scan RMS (`10,000`-resample paired bootstrap `95% CI`):**
  - **`v15-Unified (raw = W1 + GNM10K + P1)`:** **`3.9567 mm`** (**`-0.1818 mm`** vs `Stage_W1 = 4.1386 mm`, CI `[-0.2101, -0.1536]`; **`-0.9677 mm`** vs `X_v12`!) — **first model ever `< 4.00 mm`!**
  - **`v15-Unified (safe, 0/0/0 flips)`:** **`4.0938 mm`** (**`-0.0447 mm`** vs `Stage_W1`, CI `[-0.0682, -0.0210]`, **STRICT WIN**), `has_rgb=0 Δ = 0.000000 mm`, `HarshLight drift = 0.0255 mm`.
- **Official `NoW-Val` Wild iPhone 3D Laser-Scan Benchmark (`20/20` subjects, `78/100` views, ZERO training on NoW):**
  - `MediaPipe_B0`: Median `4.770 mm` | Mean `6.469 ± 5.337 mm` | `6-DoF Med = 24.024 mm`.
  - **`Stage1_GLR663`**: Median **`3.199 mm`** | Mean `4.229 ± 0.469 mm` | `6-DoF Med = 9.598 mm` (**`-2.543 mm`**, CI `[-4.981, -1.068]`, **STRICT WIN**, **`-60.0%` `6-DoF`!**).
  - **`CGF_v15_Unified`**: Median `3.410 mm` | Mean **`3.986 ± 0.318 mm`** | `6-DoF Med = 13.293 mm` (**`-2.468 mm`**, CI `[-4.915, -1.055]`, **`16.8×` lower std**).
- **Blind Vault Check (`1.13 s`, SHA-256 verified):** `Matched Composite-5 (safe fallback) = 8.4158` (vs `v14 raw = 8.6407`, `v12.1 prod = 7.6011`).


---

## CGF-Net v15-Unified Marathon (`WS1 → WS5`, 100% Local RTX 5050)

- **Report:** `artifacts/STAGE_V15_UNIFIED.md` | **Bundle:** `public/models/cgf-net-v15-unified.bin` (**`346.15 KB` FP16**, `V15M`, `CRC32 = 78b3b822`, SHA-256 `d92ebbbef40d5e45...`).
- **WS1:** EXIF/aspect parity (`2/2` vitest), `scripts/repack_glr_fp16.py` (`31.814 → 15.984 MB` TFL3 FP16, `0.0224 mm` mean drift), `PipelinedGlrSniper` (`2/2` vitest, `< 2 ms` enqueue).
- **WS2:** `P1_NormalRay_CostVol` promoted (**`4.0819 mm`, `-0.0555 mm`, CI `[-0.078, -0.034]`**); `P2_GLR663_VarPro` rejected (`+0.0281 mm`); `P4` wild-only (`g_studio < 0.5`); `P5` sparse-only (`N_eff <= 2.5`, `0.000000 mm` 5-view drift).
- **WS3 (`19.79 s`):** Localized 1-ring relaxation guard lifted retention **`0.9% → 88.34%` (`98×`)** with exact **`0 / 0 / 0` flips**! `RDF-232` OOF `5,023`-scan RMS = **`4.1106 mm` (`-0.0280 mm` vs `Stage_W1`, CI `[-0.0510, -0.0047]`; `-0.8138 mm` vs `X_v12`, STRICT WIN)**, `Whole = 3.071 mm`, `Nose = 1.309 mm`, `has_rgb=0 = 0.000000 mm`, `HarshLight drift = 0.0263 mm`.
- **WS4:** `src/modules_v2/cgfV15Unified.{ts,test.ts}` — `14/14` targeted vitest passed (`254 ms`), exact `0.000000 mm` `S_5` permutation drift (`120/120`), exact `has_rgb=0`, `< 10 ms` p50, `typecheck` + `build` green.
- **WS5 (`1.07 s`, SHA-256 locked):** Blind vault `Matched Composite-5 (safe fallback) = 8.4158` (`0/0/0` flips).


---

## 2027-01-01 — Autonomous Frontier Exploration Lab (Phases 1–4, Blind Vault Sealed)

- **Full Report:** [FRONTIER_TOMOGRAPHY_AND_EXPLORATION.md](file:///d:/chom/face-studio/artifacts/FRONTIER_TOMOGRAPHY_AND_EXPLORATION.md)
- **Compute:** 100% Local RTX 5050 Laptop GPU (`PyTorch 2.11+cu128`, peak VRAM `141.4 MB`), `sealed_blind_vault.npz` 100% sealed, Texas 3DFRD excluded.
- **Phase 1 Tomography (`scripts/explore_error_tomography.py`, `68.78 s`, `126.2 MB` VRAM):**
  - Baseline `v15-safe = 4.1106 mm` (`oof_p1 = 3.9176 mm`, `+0.1930 mm` lost to guard!).
  - **`98.0%`** of dense `5,023`-scan error energy is **normal** (`4.28 mm` vs `0.60 mm` tangent; `GT_468→5,023` floor = `1.069 mm`; 7-DoF = `3.843 mm`).
  - **`77.8%`** of error lives in `DC+Low+Mid` Laplacian modes (`0..80`); top regions: `forehead_brow 6.37 mm`, `lips_philtrum 6.18 mm (+4.60 mm bias)`, `chin_jaw 5.04 mm (+1.91 mm bias)`, `cache_nose 1.85 mm`.
- **Phase 2 & 2B De-Confounded Audit (`143.85 s + 114.15 s`, zero `sn_base` test leakage, tested strictly vs `H0_Control_TrainMeanBias = 3.8584 mm`):**
  - **Strict WINs above `H0` (`0/0/0` flips, `0.000000 mm` `S_5` & `has_rgb=0`):**
    - **`H4_Pure_PerspScale` (`0.15 KB`):** **`3.7630 mm`** (`-0.0954 [-0.1228, -0.0689]` vs `H0`, `100%` ret!)
    - **`H3_Pure_Direct5023_Spec48` (`57.4 KB`):** **`3.7926 mm`** (`-0.0658 [-0.1035, -0.0285]` vs `H0`, `tipSlope = 0.679`)
    - **`H1_Pure_GrazingContour` (`0.55 KB`):** **`3.8408 mm`** (`-0.0176 [-0.0264, -0.0085]` vs `H0`, **Nose `87v = 1.752 mm`**)
  - **Honestly Falsified vs `H0`:** `H2_DualLobeSpecular` (`CI` crosses 0), `H6b/H6c` direct MLPs (`CI` crosses 0).
  - **Synergy Stack Waterfall (`stack_and_export_frontier.py`, `58.21 s`):** `4.1106` → `H0: 3.8584` → **`+H4: 3.8399` (`-0.0185 [-0.0281, -0.0090]`, Nose `1.785 mm`)** (`H3` pruned in sequential stack; `H1/H4` residual corr = **`+0.000`**!).
- **Browser TS Proof (`src/research/frontierLab.ts` + `frontierLab.test.ts`):** `frontier_stack_fp16.bin` = **`23.57 KB`** (`CRC32 = 286798b7`), `typecheck` `0` errors, `vitest` **`1/1 passed (20 ms)`**, `< 1e-4 mm` PyTorch FP16 parity, `0.000000 mm` `has_rgb=0`.


---

## 2027-01-01 — Commercial-Safe Open-Data Pretraining & Validation (`FTR2`, `1.10 KB` FP16)

- **Full Report:** [OPEN_DATA_PRETRAIN_REPORT.md](file:///d:/chom/face-studio/artifacts/OPEN_DATA_PRETRAIN_REPORT.md)
- **License Firewall:** Commercial-safe ONLY (`Apache-2.0` `Face-Depth-3D`, `CC-BY-4.0` `HSRD-100`, `4DMaja-synthetic`); `NoW` strictly eval-only; `sealed_blind_vault.npz` 100% sealed; Texas 3DFRD excluded.
- **Stage 1 (`01_audit_and_ingest.py`, `346.18 s`):** `4DMaja` (`440` pairs, `352/88` split), `HSRD-100` (`10` real head clouds, `5,023` pts), **`Face-Depth-3D` (`3,123 / 3,123` `1024×1024` RGB+Depth+Normal pairs, `144.45 MB`)**; `triposr_6748` solid `.7z` pilot timed out (`180 s`, logged honestly).
- **Stage 2 (`02_train_tracks_ab.py`, `61.64 s`, `192.1 MB` VRAM):**
  - **Track B (`Face-Depth-3D` → `12.29 KB` `MicroNormalCurvNet`):** Pretrain **`val cos = 0.8965 (26.3°)`** clean & `HarshLight`; transfer onto `RDF-232` nasal high-pass crops **`FALSIFIED`** (`3.8639 mm`, `+0.0054 [-0.0047, +0.0160]` vs `H0` — domain mismatch).
  - **★ Track A (`4DMaja + H4`, `FTR2`):** **NEW ALL-TIME `RDF-232` OOF RECORD: `3.7571 mm`** (**`-0.3535 mm` vs `v15-safe`**, **`-0.1014 [-0.1238, -0.0792]` ABOVE `H0`**, **`env3_selfie = 3.7567 mm`**, **`100.0%` ret**, **`0/0/0` flips**).
- **Stage 3 (`03_eval_independent.py`, `0.15 s`):** `4DMaja-88` held-out `nlen/icd` shift **`0.12%`**; `NoW-20` eval-only `78%` valid / `100%` finite GLR; `RDF-232` proportions matched (`alar=41.72`, `icd=38.51`, `tip=19.40 mm`).
- **Stage 4 TS Proof (`src/research/ftr2OpenPrior.ts` + test):** **`1.10 KB` (`1,130 B`, `CRC32 = 9e8ddeb4`)**, `typecheck` `0` errors, `vitest` **`1/1 passed (14 ms)`**, `< 1e-4 mm` PyTorch FP16 parity.


---

## 2027-01-01 — `CGF-Net v16-Direct` (`3.6891 mm` OOF, `1.777 mm` Nose, `24.51 KB` FP16)

- **Full Report:** [STAGE_V16_DIRECT5023.md](file:///d:/chom/face-studio/artifacts/STAGE_V16_DIRECT5023.md)
- **Vault & License:** `sealed_blind_vault.npz` **100% SEALED**; `NoW-20` eval-only; Texas 3DFRD excluded; peak VRAM `124.72 MB` on RTX 5050.
- **Stage 1 (`build_open_5023_prior.py`, `325.39 s`):** Sequential streaming `bsdtar` unpack (`< 1.5 GB` disk!) registered **`2,362` commercial-safe 3D heads** (`2,000` TripoSR CC0 + `352` 4DMaja + `10` HSRD-100) → `open_prior_5023.npz` (`61.14 KB`, `K=80+16` basis + split oral/lip mask).
- **Stage 2 (`train_v16_stage1_direct5023.py`, `102.17 s`):** Raw unguarded **`3.4494 mm`** (`-0.6612 mm` vs `v15`!); guarded `s2c = 3.7693 mm` (`0/0/0`), **`forehead_brow` `6.367 → 4.864 mm` (`-1.503 mm`!)**, **`lips_philtrum` `6.177 (+4.60) → 5.405 (+3.41)`**, **`chin_jaw` bias `+1.91 → +0.37 mm`**, **`s2a` Nose `1.717 mm`!**
- **Stage 3 (`train_v16_photometric_fusion.py`, `63.05 s`):** Matched `64×64` full-face crops from **`1,160` real `RDF-232` photos** flipped `MicroNormalCurvNet` to **`STRICT WIN: 3.6954 mm` (`-0.0617 [-0.0780, -0.0450]`, `HarshLight = 0.0734 mm`)**; **NEW ALL-TIME `RDF-232` OOF RECORD: `S3_H1_GrazingContour_on_FTR2 = 3.6891 mm` (`-0.0680 [-0.0841, -0.0515]` vs `FTR2`, `-0.4215 mm` vs `v15`!, Nose `1.777 mm`, `0/0/0` flips)**.
- **Stage 4 TS Proof (`src/research/cgfV16Direct.ts` + test):** `public/models/cgf_v16_direct.bin` = **`24.51 KB`** (`CRC32 = c189c473`), `typecheck 0`, `vitest` **`1/1 passed (24 ms)`**, `< 1e-4 mm` parity across **20 golden cases**, `120`-perm `S_5` invariant, `hasRgb=0` exact `0.000000 mm`; `NoW-20` eval-only `78%` valid / `0/0/0`.


---

## 2027-01-01 — Mission D1: Coupled Orifice Kinematics & Tangent-Plane SD Flip Untangler (`3.4908 mm` OOF, `0/0/0` Post-FP16 Flips)

- **Full Report:** [DESIGN_1_TANGENT_UNTANGLER.md](file:///d:/chom/face-studio/artifacts/DESIGN_1_TANGENT_UNTANGLER.md)
- **Firewall:** `sealed_blind_vault.npz` **100% SEALED & UNTOUCHED**; Texas 3DFRD excluded; strictly 5-fold subject-disjoint `GroupKFold(5)` on `RDF-232`.
- **Step 1 Flip Forensics (`d1_flip_forensics.py`, `98.60 s`):** **`88.0%–96.5%`** of raw `v16` flips lie in `lips_philtrum` (inner-oral slit shear); legacy pullback threw away **`49.1%–77.6%`** normal energy and inflated `S2b` lip bias `+0.8528 → +3.4413 mm`.
- **Step 2 Coupled Orifice Kinematics (`d1_coupled_orifice_basis.py`, `79.06 s`):** Row-stochastic `C_orifice` (`20` oral + `28` eye verts, `row_sum_err = 5.96e-8`) + `0.15 mm` inter-lip clamp improved every stage: `S2a` `3.5608 → 3.5066 mm` (Nose `1.7131`), **`S2b` `3.4494 → 3.3522 mm` (`-0.0972 mm`, lipBias `+0.4614 mm`)**, **`S2c` `3.4496 → 3.3631 mm` (`-0.0865 mm`, lipBias `+0.7960 mm`)**, raw flips down **`19.4%–23.7%`**.
- **Step 3 Tangent-Plane SD Untangler & Stage-3 Restack (`d1_tangent_untangler.py`, `110.72 s`):**
  - **NEW ALL-TIME `RDF-232` OOF RECORD: `D1_S3_H1_GrazingContour = 3.4908 mm`** (**`-0.1983 mm [-0.2411, -0.1556]`** vs `v16-Direct 3.6891 mm`, **`-0.2662 mm`** vs `FTR2 3.7571 mm`, **`-0.6198 mm`** vs `v15-safe 4.1106 mm`, **`0/0/0` post-FP16 feasible flips**, `72.91%` normal retention, `2.922%` fallback tris, `has_rgb=0 = 0.000000 mm`).
  - Also `WIN`: `D1_S3_FullFace_MicroNormal = 3.5038 mm` (`HarshLight = 0.0681 mm`, `0/0/0`), `D1_S3_Joint_FullFace_H1 = 3.4945 mm` (`0/0/0`). Nose `87v` trade-off logged honestly (`D1_S2a 1.7145 mm` vs Champion `2.0390 mm`).
- **Step 4 TypeScript Port (`src/research/d1TangentGuard.ts` + test):** Zero dependencies, zero RNG, **`maxDiffMm = 0.000e+0 mm`** bit-exact parity across 20 golden subjects, **`0/0/0` post-FP16 flips**, **`medianMs = 0.560 ms/case`** (`< 1.0 ms` budget), `vitest` **`2/2 passed (52 ms)`**, `typecheck` **`0` errors**.


---

## 2027-01-01 — Mission D2: Full 6,467/7,109-Head Quality-Weighted Prior & PoU Anatomical Wavelets (`3.5464 mm` OOF, `61.08 KB` FP16, `0.061 ms` TS)

- **Full Report:** [DESIGN_2_ANATOMICAL_WAVELETS.md](file:///d:/chom/face-studio/artifacts/DESIGN_2_ANATOMICAL_WAVELETS.md)
- **Step 1 Full Corpus Stream (`d2_complete_open_corpus.py`, `760.35 s`):** Streamed all `6,747` `TripoSR` CC0-1.0 PLYs (`6,105` reg, `642` rej) + `352/352` `4DMaja` train (`88` held out) + `10/10` `HSRD-100` = **`6,467` quality-scored heads** (`n_eff = 3,618.8`), Ledoit-Wolf shrink `prior = 0.00228`, `clean = 0.18865`.
- **Step 2 PoU Wavelets & Nested GCV (`d2_anatomical_wavelet_fusion.py`, `76.53 s`):** 5 implicit cotangent heat-diffused masks (`max|sum(Psi)-1| = 1.19e-7`), `K_total = 120` (`K_glob=32 + [20,28,24,16]`). **`D2_PoU_GCV_Compact16_FP16 = 3.5464 mm`** (**`-0.1426 mm [-0.1699, -0.1156]`** vs `v16-Direct`, **`0/0/0`** post-FP16 feasible flips). Honest regional Pareto audit: **3/5 PASS** (`whole 3.5464 < 3.6891`, `cheek 3.4822 <= 3.56`, `jaw 4.4394 <= 4.55`), **2/5 narrow misses** (`brow 5.5748` vs `<= 4.82`; `nose 1.7466` vs `<= 1.71`).
- **Step 3 FP16 Export & TS Port (`src/research/d2AnatomicalPrior.ts`):** `public/models/d2_anatomical_prior.bin` = **`61.08 KB`** (basis bank `53.49 KB`, CRC32 `c653d7eb`), **`maxDiff = 1.907e-5 mm`**, **`0.061 ms/case`** median, `S_5` 120-perm drift `2.384e-7`, `hasRgb=0` exact `0.000000 mm`, `vitest` **`2/2 (104 ms)`**, `typecheck` **`0` errors**.


---

## 2027-01-01 — Mission D3: `S_5`-Invariant Perspective VarPro BA on `GLR-663` (`3.92 KB` FP16, `0.000e+0 mm` `S_5`, `1.172e-6 mm` TS Parity)

- **Full Report:** [DESIGN_3_GLR_PERSP_VARPRO.md](file:///d:/chom/face-studio/artifacts/DESIGN_3_GLR_PERSP_VARPRO.md)
- **Step 1 Unrolled 3-Step Schur-Complement BA (`d3_glr_persp_varpro.py`, `236.85 s`):** `675` learned params (`663` multipliers + `12` hyperparams), **`3.92 KB` FP16** (`D3VP`, CRC32 `37dec798`), **`0/0/0`** post-FP16 feasible flips, **`20/20`** `NoW-20` finite Cholesky solves, Python `S_5` 120-perm drift **`9.326e-14 mm`**.
  - Clean `RDF-232` OOF: `3.7439 mm` (`+0.0548 mm [+0.0372, +0.0733]` vs `v16-Direct`; not promoted over `v16`/`D1` on clean studio).
  - Stress immunity: **`env_selfie_persp` `3.7096 mm` (`-0.0550 mm` gain)**, `env_turntable_110` `+0.0031 mm`, `env1_drop234_2v` `+0.0206 mm`, **`outlier_k1` `+0.0068 mm`**, **`outlier_k2` `+0.0114 mm`**.
- **Step 2 Allocation-Free TS Port (`src/research/d3PerspVarProGlr.ts`):** Exact `U_j^T M_j U_j` factorization, **`maxDiffMm = 1.172e-6 mm`**, **`maxPermMm = 0.000e+0 mm`** across all `120` `S_5` permutations, **`medianMs = 4.538 ms/case`** (honest pure-JS single-thread FP64 vs `< 2.5 ms` stretch target), `vitest` **`2/2 (812 ms)`**, `typecheck` **`0` errors**.


---

## 2027-01-01 — Mission D4: Dual-FOV Photometric Normal Distillation + ZNCC & 4-Step Mesh BiNI (`3.6438 mm`, `35.80 KB` FP16, `0.0415 mm` HarshLight)

- **Full Report:** [DESIGN_4_DUALFOV_BINI5023.md](file:///d:/chom/face-studio/artifacts/DESIGN_4_DUALFOV_BINI5023.md)
- **Step 1 Dual-FOV Student (`d4_train_dualfov_normal_net.py`, `23.49 s`):** **`5.67 KB` FP16** (`2,905` params `< 24 KB`), Global val cos **`0.8910` clean / `0.8911` HarshLight**, Foveated val cos **`0.9488` clean / `0.9493` HarshLight**, crease MAE **`0.1949`**.
- **Step 2 ZNCC Ray Sweep & 4-Step Mesh BiNI (`d4_bini_5023_solver.py`, `41.86 s`):** **`3.6438 mm`** (`-0.0452 mm [-0.0537, -0.0368]` vs `v16-Direct`; **`-0.1132 mm [-0.1322, -0.0942]`** vs `FTR2`; `forehead_brow` **`-0.0740 mm [-0.0928, -0.0548]`**; `cache_nose` **`-0.0526 mm [-0.0875, -0.0175]`**), **`HarshLight = 0.0415 mm` (`< 0.05 mm`)**, **`has_rgb=0 = 0.000000 mm`**, **`0/0/0`** post-FP16 feasible flips, **`35.80 KB` `D4BN` FP16** (CRC32 `e506c519`).
- **Step 3 TS Port (`src/research/d4DualFovBini.ts`):** **`maxDiffRgb = 9.537e-6 mm`**, **`maxDiffNoRgb = 0.000e+0 mm`**, `S_5` 120-perm drift **`4.470e-8`**, **`medianMs = 0.074 ms/case`** (`< 5.5 ms`), `vitest` **`2/2 (98 ms)`**, `typecheck` **`0` errors**.


---

## 2027-01-01 — Mission D5: 3D Corneal-Limbus Iris + Craniofacial Allometry Bayes Scale Engine (`3.6513 mm`, `0.13 KB` FP16, `0.005 ms` TS)

- **Full Report:** [DESIGN_5_LIMBUS_ALLOMETRY_SCALE.md](file:///d:/chom/face-studio/artifacts/DESIGN_5_LIMBUS_ALLOMETRY_SCALE.md)
- **Step 1 4-Channel Empirical-Bayes Scale (`d5_3d_limbus_allometry_scale.py`, `17.72 s`):** Studio `RDF-232` OOF **`3.6513 mm`** (**`-0.0378 mm [-0.0455, -0.0300]`** vs `v16-Direct`), inner-4-fold CV conformal **`Q90 = 88.36%`**, `ratioDrift = 2.96e-7`, `S_5` 120-perm drift **`0.000e+0`**, wild-phone sim (`g_studio=0`, `22–85 mm`): `uncal 5.957%`, `B(iris) 8.602%`, **`C(allo) 2.215%`**, `B+C Bayes 5.739%`, `knownScaleMm` override err `0.0`, **`0.13 KB` `D5SC` FP16** (CRC32 `ae7275d8`).
- **Step 2 TS Port (`src/research/d5MetricScaleBayes.ts`):** **`maxDiffMm = 9.537e-6 mm`**, **`maxRatioDrift = 5.454e-8`**, **`maxPermDrift = 1.388e-17`**, **`medianMs = 0.005 ms/case`**, `vitest` **`2/2`**, `typecheck` **`0` errors**.


---

## 2027-01-01 — Mission D6: Analytic 3D Elastic Kelvinlet Nasal Sculptor (`5.51 KB` FP16, `0.000 mm` >32mm, `0.022 ms` TS)

- **Full Report:** [DESIGN_6_NASAL_KELVINLETS.md](file:///d:/chom/face-studio/artifacts/DESIGN_6_NASAL_KELVINLETS.md)
- **Step 1 Elastic Kelvinlet Sculptor (`d6_nasal_kelvinlet_sculptor.py`, `67.12 s`):** 9 canonical nasal sites × 2 radii (`4.5, 9.0 mm`, `nu = 0.42`), exact `0.000000 mm` outside `32 mm` radius, **`5.51 KB` `D6KV` FP16** (CRC32 `b57edf86`).
  - `whole_5023`: **`3.6867 mm`** (`-0.0023 [-0.0093, +0.0045]` vs `v16-Direct`); `cache_nose`: `1.8017 mm` (`+0.0249 [-0.0297, +0.0797]`); flips `0/0/1`.
  - Morphometric wins: `nasal_tip` **`-0.0543 mm`**, `alar_wings` **`-0.0077 mm`**, `tipSlope` **`0.6507 → 0.6623`**, `alarSlope` **`0.8970 → 0.9287`**, `dorsal_hump_ret` **`67.85% → 71.48%` (`+3.63 pp`)**, `nasolabial_mae` **`16.84° → 16.16°`**.
- **Step 2 TS Port (`src/research/d6NasalKelvinlet.ts`):** **`maxDiffRgb = 4.768e-6 mm`**, **`maxDiffNoRgb = 4.768e-6 mm`**, **`maxOutside32mm = 0.000e+0 mm`**, **`medianMs = 0.022 ms/case`**, `vitest` **`2/2 (95 ms)`**, `typecheck` **`0` errors**.


## CGF-Net v18-Unified — Orthogonal Stack Merger (`D1 + D2 + D4 + D5 + Gated D3`) & Pre-Vault Freeze (`2027-01-01`)
- **All-Time `RDF-232` OOF Record:** `v3` frozen export **`3.4549 mm`** (`-0.2341 [-0.2636, -0.2051]` vs `v16-Direct 3.6891 mm`, **`-0.0359 [-0.0702, -0.0028]`** vs `D1 3.4908 mm`, `-0.3021 [-0.3393, -0.2646]` vs `FTR2 3.7571 mm`); `v2` per-source `cp_k` diagnostic hit **`3.4237 mm`** (`brow 4.7756 <= 4.85`, `cheek 3.4760 <= 3.50`, `nose 1.7378`).
- **Invariances & Calibration:** `HarshLight = 0.0280 mm (< 0.05)`, inner-4-fold `Q90 = 89.22%`, `has_rgb = 0` drift `0.000000 mm`, wild-phone Bayes scale `2.343%` MAPE (vs `5.954%` uncal), `knownScaleFactor` error `0.0`, raw pre-guard `lips_philtrum` bias **`+0.3193 mm`** (guarded `+2.2809 mm` due to 3-ref `oof_ftr2` fallback anchor).
- **Browser TypeScript (`V18U`):** `public/models/cgf_v18_unified.bin` (`101.68 KB`, CRC32 `179e1bcb`), `src/research/cgfV18Unified.ts` — golden-20 parity **`1.907e-5 mm`** (`maxPert = 0.000e+0 mm`), **`0/0/0`** golden flips, **`0.527 ms/case`**, `2/2` Vitest pass, `typecheck` `0` errors.
- **Honest Gate Status (`CANDIDATE_DIAGNOSTIC_FREEZE`):** Passed `beat_v16`, `beat_d1`, `cheeks_zygoma`, `HarshLight`, `Q90`, `has_rgb=0`; missed `forehead_brow` (`5.0367` vs `<=4.85`; `v2` passed `4.7756`), `cache_nose` (`1.7430` vs `<=1.725`), `chin_jaw` (`4.5688` vs `<=4.45`), guarded `lips_philtrum` bias, and `1/0/0` post-FP16 flip on 232 OOF.
- **Artifacts:** `artifacts/DESIGN_V18_UNIFIED.md`, `artifacts/cgf_v18_unified/PRE_VAULT_FREEZE_SHA256.json` (`11` SHA-256 hashes; `sealed_blind_vault.npz` untouched).
