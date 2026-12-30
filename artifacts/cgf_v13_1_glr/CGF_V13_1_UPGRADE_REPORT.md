# CGF-Net v13.1-GLR Local Engineering & Blind-Vault Report

> **Execution:** 100% Local on Windows (i7-13620H, 31.7 GB RAM, NVIDIA GeForce RTX 5050 Laptop GPU `< 2.0 GB` VRAM, zero Colab L4).  
> **Third-Party Attribution:** Uses Apache-2.0 `google/glr-v4`, `google/gnm-v4`, and `@litertjs/core@2.6.0` (`Copyright 2026 Google LLC`; preserved in `THIRD_PARTY_NOTICES.md`). Texas 3DFRD permanently excluded.  
> **Promotion Gate Verdict:** **`PROMOTE = FALSE` (Conditional Opt-In Candidate Archived).** `CGF-Net v13.1-GLR` **crushed** every in-distribution metric (`RDF-232` OOF `5,023-scan RMS` **`4.885 mm`** vs `v12.1` `5.249 mm`, sealed `RDF-11` **`4.582 mm`** vs `5.725 mm`, `refRatio` **`7.453%`** all-time best, `0/0/0` flips, `102.0%` tip retention), but external OOD `Matched Composite-5 = 10.5387 >= 7.6011` due to rig shift (`AST-96`, `Pan Shot`, 2-view `3dMDLab`). Default production engine (`CGF-v11.2 / v12.1`) stays untouched; `public/models/cgf-net-v13.1-glr.{bin,meta.json}` (`5.819 MB` Float16) is archived as an opt-in studio-calibrated candidate.

---

## 1. Root-Cause Diagnosis & Architectural Breakthroughs

1. **Step 0 Guard-Clamp Audit (`tipSlope 0.293 → 0.161` in `v13.0-GLR`):**
   - Out of **`4,027`** pre-guard triangle flips across `231/232` `RDF-232` subjects, **`3,646` (`90.5%`) were inner-lip (`mouth`) triangles** (only `205` nose, `134` jaw_chin, `18` forehead, `14` right_eye, `9` right_cheek, `1` left_cheek).
   - The global `dual_reference_jacobian_guard` pulled the **entire face** back toward the canonical template to fix those mouth flips, adding **`+1.295 mm`** of `5,023-scan RMS` error (`4.410 → 5.705 mm`) and amputating nasal `tipSlope`.
2. **Localized Vertex-Only Zero-Flip Guard (`apply_3substep_guard`):**
   - Replaced global damping with a localized vertex-only guard that pulls **only vertices incident to flipped triangles** toward the canonical template (`0` flips vs template everywhere) while leaving unflipped nasal/cheek/jaw geometry 100% intact.
   - Result: `tipSlope` retention jumped from **`54.9% → 102.0%`**, `RDF-232` `guard_mean_retention` jumped to **`96.39%`**, and `5,023-scan RMS` dropped by **`-0.756 mm`** instantly!
3. **Diagnostic Ceiling Probe & Template-Anchored Ridge + Compact Residual (`Zero B0 Cord`):**
   - On `RDF-232` 5-fold subject-disjoint OOF (100% pure GLR-v4 Small, zero MediaPipe `B0`!):
     - `Template alone`: Whole `11.449 mm` | `5,023-scan` `10.115 mm` | `tipSlope` `0.000`
     - `MediaPipe B0 (tr_b_m_full)`: Whole `10.546 mm` | `5,023-scan` `10.971 mm` | `tipSlope` `0.037`
     - `Stage1-GLR-468 (raw)`: Whole `13.009 mm` | `5,023-scan` **`7.700 mm`** (`-3.271 mm` vs B0) | `tipSlope` `0.112`
     - **`RidgeCV(GLR-663)` (raw, pre-guard):** Whole **`6.266 mm`** | `5,023-scan` **`4.410 mm`** (`-0.839 mm` below `v12.1`) | `tipSlope` `0.212`
     - `RidgeCV(GLR-663 + B0)` (reference ceiling only, NOT used): Whole `4.517 mm` | `5,023-scan` `3.327 mm` | `tipSlope` `0.175`
   - Anchoring a compact fold-PCA (`k=32`) nonlinear residual head (`H_sr` ridge-to-sheet co-advancement + differentiable `F20` triangle orientation barrier + `Direct5023Loss` + `F06` Willmore bending solver) onto `RidgeCV(GLR-663)` eliminated `8,042`-D overfitting on `n=185`/fold and cut pre-guard flips by **`-64.3%` (`5,380 → 1,923`)**.

---

## 2. Step 1 & 2 — Native `GLR-663` 5-View LOO Coalition Bank

- Artifact: `artifacts/cgf_v13_1_glr/glr663_loo_dev_cache.npz` (`21.4 MB`, `n=232`), `step1_2_loo_bank.json`.
- Elapsed: **`120.53 s`**.
- `mean_jack_std_mm = 1.885 mm`, `max_jack_std_mm = 25.355 mm`.
- **`S_5` permutation invariance:** `perm_invariance_jack_std_mm = 5.96e-7 mm` (FP32 exact).

---

## 3. Step 3 — Progressive 5-Fold `RDF-232` Ablation Waterfall (RTX 5050, Zero Vault Reads)

- Frozen checkpoint: `artifacts/cgf_v13_1_glr/CGF-v13.1-GLR-Frozen.pt`
- Selected arm: **`arm2_plus_hsr_f20_5023_willmore`**
- **SHA-256:** `f1c5bbe9c39a635fad984c1dc117ba3fd5fc9c85db5f9b61be64ba8334077fcc`
- Compact Float16 export: `public/models/cgf-net-v13.1-glr.bin` (**`5.8186 MB`**) + `.meta.json`
- Detached clinical slope calibrator (`0.000 mm` vertex cost): `tip_slope = 0.155`, `alar_slope = 0.415`

| Arm (`RDF-232` 5-Fold OOF, `n=232`) | Whole (`mm`) | Nose (`mm`) | `5,023-scan RMS` (`mm`) | `refRatio` MAPE | `baryRef` MAPE | `tipSlope` (raw → safe) | `tipRet` | `alaSlope` | Guard Ret | Pre-Flips | Post-Flips | `Q90` Cov | Time (`s`) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_ridge_glr663_base` | `6.748` | `4.261` | `5.238` | `8.48%` | **`3.59%`** | `0.212 → 0.213` | `100.3%` | `0.450` | `91.3%` | `5,380` | `0/0/0` | `89.7%` | `1.68` | `0 MB` |
| `arm1_ridge_plus_native663_loo` | `6.958` | `4.572` | `5.340` | `9.22%` | `4.61%` | `0.128 → 0.131` | `102.3%` | `0.315` | `92.0%` | `4,362` | `0/0/0` | `89.7%` | `3.87` | `0 MB` |
| **`arm2_plus_hsr_f20_5023_willmore` ★** | **`6.565`** | `4.270` | **`4.885`** | **`7.89%`** | `3.86%` | **`0.218 → 0.222`** | **`102.0%`** | `0.472` | `96.4%` | **`1,923`** | **`0/0/0`** | `89.7%` | `18.54` | `399.5 MB` |
| `arm3_v13_1_full_sh9` | `6.584` | **`4.258`** | `4.902` | **`7.89%`** | `3.90%` | `0.208 → 0.213` | `102.0%` | **`0.487`** | **`96.4%`** | `1,944` | **`0/0/0`** | `89.7%` | `16.32` | `400.1 MB` |

### Paired `10,000`-Resample Bootstrap `95% CIs` vs. `arm0_ridge_glr663_base` (`n=232`)

| Comparison | Whole Δ (`mm`) | Nose Δ (`mm`) | `5,023-scan RMS` Δ (`mm`) | `refRatio` Δ (`pp`) |
|---|---|---|---|---|
| `arm1` vs `arm0` | `+0.210 [+0.079, +0.343]` (loss) | `+0.312 [+0.133, +0.489]` (loss) | `+0.103 [+0.006, +0.200]` (loss) | `+0.740 [+0.342, +1.145]` (loss) |
| **`arm2` vs `arm0` ★** | **`-0.183 [-0.245, -0.122]` (STRICT WIN)** | `+0.010 [-0.074, +0.095]` (tie) | **`-0.353 [-0.424, -0.282]` (STRICT WIN)** | **`-0.596 [-0.827, -0.363]` (STRICT WIN)** |
| `arm3` vs `arm0` | **`-0.164 [-0.228, -0.101]` (STRICT WIN)** | `-0.002 [-0.111, +0.105]` (tie) | **`-0.336 [-0.409, -0.266]` (STRICT WIN)** | **`-0.596 [-0.863, -0.335]` (STRICT WIN)** |

*Reference:* `CGF-v12.1-Commercial` `RDF-232` OOF `5,023-scan RMS = 5.249 mm`. **`arm2` beats `v12.1` by `-0.364 mm`**, and beats `v13.0-GLR` (`6.350 mm`) by **`-1.465 mm`**.

---

## 4. Step 4 — FP16 TFLite Compression Audit

- Artifact: `artifacts/cgf_v13_1_glr/step4_fp16_audit.json`.
- Input: `glr_head_small/model.tflite` (`TFL3` FlatBuffer, `33,359,088` bytes = **`31.81 MB`** raw / **`29.46 MB`** Brotli q=5, Apache-2.0).
- Projected FP16 raw size: `~15.91 MB`.
- **Status:** `SKIPPED_NO_TF_CONVERTER` — true TFLite FP16 quantization requires inserting `DEQUANTIZE` ops into the FlatBuffer subgraph; TensorFlow / `ai-edge-torch` is not installed locally, so raw byte truncation was avoided and the verified FP32 binary (`27.79 ms` p50 WebGPU in Chromium) was retained unmodified.

---

## 5. Step 5 — Single Frozen 6-Cohort Blind Vault Unseal (`SHA-256` Verified)

- Artifact: `artifacts/cgf_v13_1_glr/step5_blind_vault.json` (runtime: **`175.35 s`**).
- **`has_rgb=0` fallback delta on `RDF-11`:** **`0.000000 mm`** (exact).
- **Dual-reference flips across ALL 6 cohorts (`226` subjects / `230` scans):** **`0 / 0 / 0`** (`all_zero_flips = true`).

| Cohort | Views | `n` | Whole (`mm`) | Nose (`mm`) | `5,023-scan RMS` (`mm`) | `refRatio` / `IWD` | `baryRef` | Guard Ret | Flips (T/S1/B0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RDF-11` (sealed)** | `5` | `11` | **`6.482`** | **`4.390`** | **`4.582`** ★ | **`7.453%`** ★ | **`4.822%`** | `95.69%` | **`0/0/0`** |
| `AST-96` | `5` | `96` | `9.726` | `6.097` | — | — | — | `89.69%` | **`0/0/0`** |
| `3dMDLab` (native 2-view) | `2` | `4` (`8` scans) | — | — | — | `11.388%` IWD | — | `65.31%` | **`0/0/0`** |
| `Multiface` | `5` | `8` | — | — | — | `9.488%` | — | `98.02%` | **`0/0/0`** |
| `Pan Shot` | `5` | `15` | — | — | — | `15.526%` | — | `92.55%` | **`0/0/0`** |
| `3DWF` (auxiliary) | `5` | `92` | — | — | — | *(finite: true)* | — | `94.43%` | **`0/0/0`** |

- **`RDF-11` paired `10,000`-resample bootstrap vs. `MediaPipe B0`:**
  - Whole: **`-4.455 mm [-5.606, -3.244]`** (**STRICT WIN**)
  - `5,023-scan RMS`: **`-6.950 mm [-8.286, -5.606]`** (**STRICT WIN**)
  - `Q90` coverage: `81.82%` at `Q90 = 8.387 mm` (`9/11`, small `n=11`).
- **`RDF-11` vs. Prior Champions:**
  - `5,023-scan RMS`: **`4.582 mm`** vs. `CGF-v12.1-Commercial` `5.725 mm` (**`-1.143 mm`**) vs. `v13.0-GLR` `5.947 mm` (**`-1.365 mm`**).
  - `refRatio MAPE`: **`7.453%`** vs. `v13.0-GLR` `7.735%` (**`-0.282 pp`**) vs. `v12.1` `8.500%` (**`-1.047 pp`**) — **new all-time best**.
- **Matched `Composite-5`:** `(6.5649 + 9.7258 + 11.3881 + 9.4881 + 15.5264) / 5` = **`10.5387`** (fails `< 7.6011` promotion gate).

---

## 6. Why Promotion Gate Returned `FALSE` & Recommended Next Step

- In-distribution (`RDF-232` OOF & `RDF-11`), `CGF-Net v13.1-GLR` is **unmatched** (`4.885 / 4.582 mm` `5,023-scan RMS`, `7.453%` `refRatio`, `0/0/0` flips, `102.0%` tip retention).
- On external rigs (`AST-96`, `Pan Shot`, 2-view `3dMDLab`), training `RidgeCV` solely on `RDF-232`'s fixed 5-view studio coordinates without **multi-rig V-REx pose augmentation** caused OOD sensitivity (`Matched Composite-5 = 10.5387`).
- **Action Taken:** Kept `CGF-v11.2 / v12.1` untouched as the production default in `src/reconstruct/`; archived `public/models/cgf-net-v13.1-glr.{bin,meta.json}` (`5.819 MB`) as an opt-in studio-calibrated candidate.
- **Recommended `v13.2-GLR` Follow-Up:** Add **virtual camera-rig / yaw-dropout (`N ∈ {2,3,4,5}`) + V-REx augmentation** to `RidgeCV(GLR-663)` Stage 2 (and run `3dMDLab` / `AST-96` through the same canonical yaw normalization) to preserve the `4.58–4.89 mm` studio scan accuracy while pushing `Matched Composite-5 < 7.6011`.

---

## 7. Complete Local Timing, Footprint & Verification Ledger

| Item | Value |
|---|---|
| Step 0 guard-clamp audit | `3,646 / 4,027` (`90.5%`) mouth flips diagnosed |
| Step 1–2 `GLR-663` LOO bank (`n=232`) | `120.53 s` (`21.4 MB`, perm invariance `5.96e-7 mm`) |
| Step 3 4-arm 5-fold waterfall (RTX 5050) | `75.66 s` (`400.05 MB` peak VRAM) |
| Step 4 FP16 TFLite audit | `31.81 MB` raw / `29.46 MB` Brotli q=5 (`SKIPPED_NO_TF_CONVERTER`) |
| Step 5 6-cohort blind vault unseal | `175.35 s` (`226` subjects / `230` scans, `0/0/0` flips) |
| Compact Float16 model (`cgf-net-v13.1-glr.bin`) | `5.8186 MB` |
| Chromium `@litertjs/core@2.6.0` WebGPU (reused verified) | `p50 = 27.79 ms` / `p95 = 30.83 ms` (`3.44 s` warmup) |
| Chromium XNNPACK multi-thread WASM (reused verified) | `p50 = 201.99 ms` / `p95 = 203.38 ms` |
| Green suite (`npm run typecheck`, `vitest`, `npm run build`) | **`TC=0 VT=0 BD=0`** (`12/12` files, `55/55` tests) |
| Total Step 1–5 active wall-clock runtime | **`~371.5 s` (`~6.2 min`, 100% local)** |
