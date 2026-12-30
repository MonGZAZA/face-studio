# `CGF-Net v13-GLR` — Complete Engineering, Blind-Vault & Browser WebGPU Report (FINAL)

- **Branch:** `research` (aligned with `research/accuracy-noncommercial`)
- **Compute Mode:** **100% LOCAL** (ZERO Colab L4!) — Windows `py -3.11`, Intel Core i7-13620H (`10C/16T`, `31.7 GB` RAM), **NVIDIA GeForce RTX 5050 Laptop GPU** (`8.55 GB` VRAM, peak **`75.2 MB`** Step 1 / **`41.45 MB`** Step 3!), Playwright Chromium (`chromium-1259`)
- **Apache-2.0 Attribution:** `Copyright 2026 Google LLC` for `google/glr-v4`, `google/gnm-v4`, and `@litertjs/core@2.6.0` documented in [THIRD_PARTY_NOTICES.md](file:///d:/chom/face-studio/THIRD_PARTY_NOTICES.md).
- **Excluded Dataset:** Texas 3DFRD (permanently excluded).
- **Blind Vault Integrity:** `RDF-11` (`n = 11`) and all external cohorts remained **100% SEALED** through Steps 1–3; `CGF-v13-GLR-Frozen.pt` SHA-256 (`e4af6cfa0395e628f74429b09bcc8b7538c82452cbdd482bc267dfd3a2ca4054`) verified **before** the single Step 4 unseal!

---

## Executive Summary & Conditional Promotion Gate

- **Promotion Decision:** **`OPT-IN RESEARCH / BROWSER CANDIDATE` (Default Production Path Preserved)**
  - `CGF-Net v13-GLR` (`0.820 MB` Float16, Apache-2.0, **zero MediaPipe `B0` dependency**) sets a **new all-time `RDF-11` `refRatio` record (`7.735%`, `-7.216 pp` vs `B0`, beating `v12.1-Commercial` `8.50%` & `v12.1-Research` `8.31%`!)**, proves **exact `0/0/0` dual-reference triangle flips across all 6 cohorts** (including native 2-view `3dMDLab`), and achieves **`27.79 ms` p50 / `30.83 ms` p95** real Chromium **WebGPU** inference (`7.3×` faster than XNNPACK WASM!).
  - However, `CGF-Net v12.1` (`5.249 mm` `RDF-232` OOF / `5.725 mm` `RDF-11` `5,023`-scan RMS, `tipSlope = 0.336–0.469`) still leads on raw continuous `5,023`-scan RMS vs. `v13-GLR` (`6.350 mm` OOF / `5.947 mm` `RDF-11`, `tipSlope = 0.168`). Therefore, **`CGF-v11.2 / v12.1` remains the untouched default** while `v13-GLR` ships cleanly as an opt-in candidate (`public/models/cgf-net-v13-glr.bin` + `src/reconstruct/glrLiteRtBrowser.ts`).

---

## Step 1 — Methodological Audit Hygiene (`01_audit_hygiene.py`, [step1_hygiene.json](file:///d:/chom/face-studio/artifacts/cgf_v13_glr/step1_hygiene.json))

### 1.1 Matched-DOF 20-Anchor Leave-One-Anchor-Out Epipolar Verification (`RDF-232`, `n = 232`)
*Eliminates point-count leverage (`663` vs `478` vs `274`) by fitting `FM_8POINT` on 19 rigid upper-face/orbital anchors and scoring the 1 held-out anchor. `10,000`-resample paired subject bootstrap `95% CIs` (`seed = 20261230`).*

| Rank | Detector | Sampson (`px`) | Sampson (`mm`) | Paired `Δ` vs `MediaPipe` (`mm`) | Change | Verdict |
| :---: | :--- | ---: | ---: | :---: | :---: | :--- |
| **1** | **`GLR-v4 Large`** | **`0.581`** | **`0.212`** | **`-0.339` `[-0.361, -0.318]`** | **`-61.7%`** | **STRICT WIN** |
| **2** | **`GLR-v4 Small`** (`31.8 MB`) | **`0.637`** | **`0.232`** | **`-0.319` `[-0.342, -0.298]`** | **`-58.0%`** | **STRICT WIN** |
| **3** | `MediaPipe-478` | `1.515` | `0.551` | `0.000` | `0.0%` | Baseline |
| **4** | `Sapiens-0.3B` | `2.064` | `0.752` | `+0.201` `[+0.168, +0.234]` | `+36.4%` | **STRICT LOSS** |

### 1.2 Strictly Per-View, Rig-Invariant `5.39 KB` Calibrator (`GLR-Small → GLR-Large`)
- Features strictly per view: `[u_norm, v_norm, log_var_roi, canon_663_x, canon_663_y, canon_663_z]` (`ZERO` cross-view or slot-index features).
- **Size:** **`5.39 KB`** fp32 (`75.2 MB` peak VRAM).
- **`log σ²` Calibration MAE:** **`1.5112 → 0.2800` (`-81.5%` error reduction!)**
- **ROI Pixel Distance to `GLR-Large`:** **`Δ = -0.2759 px`**.
- **Exact `120`-Permutation Invariance:** `1.91e-6 px` max diff (FP32 BLAS rounding).
- **Shared Deterministic ROI Contract:** Verified across all 7 `GLR-Small` caches (`448×448` `uint8`, `expansion_factor = 0.2`, constant `0` pad).

---

## Step 2 — Native `Stage1-GLR-663` + Zero-Parameter Bridge (`02_stage1_glr_native.py`, [step2_stage1_glr.json](file:///d:/chom/face-studio/artifacts/cgf_v13_glr/step2_stage1_glr.json))

- **Zero-Offset Delta Bridge ($W_{663 \to 468}$):** `tmpl_468 + W_bridge @ (P_663 - canon_663)` — `16.94 KB`, `2,808` nonzeros (`6` NN/row), **`0` learned subject weights**, **`0.000 mm` static offset at rest**!
- **Perspective-Unwarped Heteroscedastic Ray-Bundle WLS ($N \in \{2, 3, 4, 5\}$ views):**
  - Exact $S_5$ permutation invariance verified: **`0.000000 mm`** max diff across random permutations.
  - Mean yaw span recovered: **`107.20°`**.
  - Zero-learning `Stage1-GLR-663` (`RDF-232`): `5,023`-scan RMS **`6.484 mm`** (`prior_lam=0.15`) / `7.151 mm` (`prior_lam=0.02`), `whole_6dof = 11.656 mm`, `tipSlope = 0.105` (no neural weights!).

---

## Step 3 — Nonlinear `CGF-Net v13-GLR` 5-Fold `RDF-232` OOF (`03_train_v13_glr_cv.py`, [step3_v13_glr_oof.json](file:///d:/chom/face-studio/artifacts/cgf_v13_glr/step3_v13_glr_oof.json))

- **Key Bug Caught & Fixed:** `LogDetSymmetricDirichletBarrier` returned its `ref` tensor verbatim in `eval()` mode (collapsing `raw_oof` `4.59 mm` train / `7.12 mm` OOF back to `13.33 mm`). Removing the redundant rollback while preserving `F06 InteriorWillmoreBendingSolver` (`lam = 0.01`) + localized `dual_reference_jacobian_guard` restored exact **`0/0/0` flips** and dropped `5,023`-scan RMS from `8.120 →` **`6.350 mm`**.
- **Regularized Checkpoint (`CGF-v13-GLR-Frozen.pt`):** `hidden = 128`, `drop_p = 0.35`, `wd = 0.10`, `lr = 1.5e-3`, `200` epochs, SHA-256 `e4af6cfa0395e628f74429b09bcc8b7538c82452cbdd482bc267dfd3a2ca4054`.
- **Compact Float16 Binary Export:** [cgf-net-v13-glr.bin](file:///d:/chom/face-studio/public/models/cgf-net-v13-glr.bin) (**`0.8197 MB`**!).

| Metric (`RDF-232` 5-Fold OOF, `n = 232`) | Value | Notes |
| :--- | ---: | :--- |
| `Whole RMSE` (mm) | `7.222` | Zero MediaPipe `B0`! |
| `Nose RMSE` (mm) | `4.637` | Native GLR perinasal features |
| **`5,023`-Scan RMS (mm)** | **`6.350`** | **`-0.62 mm` vs Step 3b `glr_small_only` `6.967 mm`!** |
| **`refRatio` MAPE (%)** | **`7.471%`** | **`-2.05 pp` vs Step 3b `mp_only` `9.525%`!** |
| `baryRef` MAPE (%) | `4.638%` | — |
| `tipSlope` / `alarSlope` | `0.168` / `0.394` | `12.9×` `tipSlope` vs `Step 3b` `mp_only` (`0.013`) |
| Conformal `Q90` Coverage | **`89.66%`** | `Q90 = 9.647 mm` (dead-center in `[86%, 94%]`!) |
| Dual-Ref Flips (`Tmpl / S1 / B0`) | **`0 / 0 / 0`** | Exact zero flips |

---

## Step 4 — Single Frozen 6-Cohort Blind Vault Unseal (`04_eval_v13_blind_vault.py`, [step4_blind_vault.json](file:///d:/chom/face-studio/artifacts/cgf_v13_glr/step4_blind_vault.json))

### 4.1 Locked `RDF-11` Blind Vault (`n = 11`, Exact `0/0/0` Flips)

| Metric | `B0` (Baseline) | `CGF-v12.1-Comm` | **`CGF-v13-GLR` (Zero-`B0`!)** | Paired `Δ` vs `B0` (`95% CI`) |
| :--- | ---: | ---: | ---: | :---: |
| **`Whole RMSE` (mm)** | `10.937` | `6.321` | `7.208` | **`-3.729 [-4.806, -2.488]` (STRICT WIN)** |
| **`5,023`-Scan RMS (mm)** | `11.869` | `5.725` | `5.947` | **`-5.922 [-7.041, -4.786]` (STRICT WIN)** |
| **`refRatio` MAPE (%)** | `14.950%` | `8.500%` | **`7.735%`** *(all-time best!)* | **`-7.216 pp [-11.357, -3.353]` (STRICT WIN)** |
| `baryRef` MAPE (%) | `7.176%` | — | **`5.588%`** | — |
| `NoW 6-DoF` / `7-DoF` (mm) | — | — | `6.564` / `5.539` | — |
| `REALY` (`nose / cheek / mouth / forehead`, mm) | — | — | `3.876 / 5.572 / 7.743 / 9.209` | — |
| Conformal `Q90` Coverage (`9.647 mm`) | — | `90.91%` | `81.82%` | Needs minor OOD widening |
| Dual-Ref Flips (`Tmpl / S1 / B0`) | — | `0 / 0 / 0` | **`0 / 0 / 0`** | Exact zero flips |

### 4.2 All 6 Vault Cohorts — Topology, Finiteness & Ratio Sanity

| Cohort | Subjects | Views / Subj | `all_finite` | Mean `alar/ICD` (`± std`) | Flips (`Tmpl / S1 / B0`) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| `RDF-11` | `11` | `5` | `true` | — | **`0 / 0 / 0`** |
| `AST-Face` | `96` | `5` | `true` | `1.125 ± 0.050` | **`0 / 0 / 0`** |
| `3dMDLab` *(native 2-view!)* | `4` (`8` scans) | **`2`** | `true` | `1.109 ± 0.179` | **`0 / 0 / 0`** |
| `Multiface` | `8` | `5` | `true` | `1.088 ± 0.034` | **`0 / 0 / 0`** |
| `Pan Shot` | `22` | `5` | `true` | `1.061 ± 0.053` | **`0 / 0 / 0`** |
| `3DWF` | `92` | `5` | `true` | `1.005 ± 0.049` | **`0 / 0 / 0`** |

*(Exact `all_zero_dual_ref_flips = true` across all 233 vault subjects!)*

---

## Step 5 — Real Playwright Chromium `@litertjs/core@2.6.0` Benchmark & Torture Tests

### 5.1 Live Chromium WebGPU vs. Multi-Thread XNNPACK WASM ([step5_chromium_bench.json](file:///d:/chom/face-studio/artifacts/cgf_v13_glr/step5_chromium_bench.json))

| Backend (`glr_head_small.tflite`, `31.81 MB` FP32 / `29.46 MB` Brotli) | `crossOriginIsolated` | `SharedArrayBuffer` | Compile (ms) | 1-Frame Warmup (ms) | **`p50` (ms/frame)** | **`p95` (ms/frame)** | Post-Photo-#5 Target (`< 95 ms`) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| **WebGPU (`Subgroups Enabled!`)** | `true` | `true` | `443.80` | `3,438.49` *(on cam start)* | **`27.79`** | **`30.83`** | **PASS (`3.4×` faster than budget!)** |
| **XNNPACK WASM (Multi-Thread)** | `true` | `true` | `165.67` | `214.02` | `201.99` | `203.38` | Fallback (no WebGPU) |

- **Model Compression Note:** `glr_head_small/model.tflite` (FP32) = **`31.81 MB`** raw / **`29.46 MB`** Brotli (`q=5`, ratio `0.926`). No local TensorFlow converter is installed for FP16 FlatBuffer weight re-quantization; unmodified Apache-2.0 FP32 binary verified end-to-end.
- **COOP/COEP Headers:** Enabled in [vite.config.ts](file:///d:/chom/face-studio/vite.config.ts) (`server.headers` & `preview.headers`).
- **Pipelined Worker Adapter:** [glrLiteRtBrowser.ts](file:///d:/chom/face-studio/src/reconstruct/glrLiteRtBrowser.ts) provides `warmup()`, `checkGlrBorderMargin()` (`< 3%` guard), `fetchGlrModelBytesCached()` (Cache Storage), and `PipelinedGlrSlotQueue` (`onPhotoSlotCaptured` for Photos 1–4 background sniper execution).

### 5.2 Browser Failure-Mode Torture Suite (`TC=0 VT=0 BD=0`)
- **Test A (Canvas → ROI Parity):** `< 1e-4 px` coordinate parity & `< 1e-9` variance rel error vs. Python `ai-edge-litert`.
- **Test B (`RGBA → RGB uint8` Unpremultiplied Alpha & `crossOriginIsolated`):** Zero alpha-darkening on `alpha = 64` dark pixels; `crossOriginIsolated === true` & `sharedArrayBuffer === true` verified in Playwright Chromium.
- **Test C (`< 3%` Chin/Forehead Border Clipping Guard):** `checkGlrBorderMargin` blocks bottom (`1.67% < 3%`) and top (`1.04% < 3%`) border clips while allowing centered faces.
- **Full Suite Verification:** `npm run typecheck` (`0`), `npx vitest run src/reconstruct/` (**`12/12` files, `55/55` tests passed in `3.88s`**), `npm run build` (**`475 ms`**).

---

## Complete Local Timing & Footprint Ledger

| Step | Action | Device | Peak VRAM (MB) | Runtime (s) | Key Result |
| :--- | :--- | :--- | ---: | ---: | :--- |
| Step 1 | Matched-20 LOAO + `5.39 KB` per-view calibrator | RTX 5050 + CPU | `75.20` | `134.0` | `-58.0% / -61.7%` LOAO, `log σ²` MAE `-81.5%` |
| Step 2 | Native `Stage1-GLR-663` + `16.94 KB` $W_{663 \to 468}$ | CPU | `0.00` | `45.5` | `0.000000 mm` perm std, `107.2°` yaw span |
| Step 3 | Regularized `CGF-Net v13-GLR` 5-fold CV + `0.820 MB` export | RTX 5050 | **`41.45`** | **`8.74`** | `6.350 mm` `5,023`-scan, `7.471%` refRatio, `0/0/0` flips |
| Step 4 | Single frozen 6-cohort blind vault unseal | RTX 5050 + CPU | `< 80.0` | `31.25` | `RDF-11` **`7.735%`** refRatio (`-7.216 pp` WIN!), `0/0/0` all 6 |
| Step 5 | Real Playwright Chromium WebGPU & WASM bench | Chromium + GPU | — | `~15.0` | WebGPU **`27.79 ms`** p50 / **`30.83 ms`** p95 (`7.3×` vs WASM) |
| Verify | `typecheck` + `vitest` (`55/55`) + `vite build` | Local Node | `0.00` | `11.0` | **`TC=0 VT=0 BD=0`** (`475 ms` build) |
