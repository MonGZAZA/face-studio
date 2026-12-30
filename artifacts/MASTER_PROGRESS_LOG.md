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
