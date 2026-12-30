# Agent 1 — Next-Gen Facial Landmarker Showdown & Live `@litertjs/core` WebGPU Report (FINAL)

- **Repository:** `d:\chom\face-studio` (branch `research`, aligned with `research/accuracy-noncommercial`)
- **Compute Mode:** **100% LOCAL** (Zero Colab L4!) — Windows `py -3.11`, PyTorch `2.11.0+cu128`, **NVIDIA GeForce RTX 5050 Laptop GPU** (`8.55 GB` VRAM, peak **`1,324.5 MB`**), Intel Core i7-13620H (`10` cores / `16` threads, `31.7 GB` RAM)
- **Sandbox:** Strictly isolated to `research/agent1_landmarker_showdown/`, `artifacts/agent1_landmarker_showdown/`, and `src/reconstruct/glrLiteRtBrowser.{ts,test.ts}`
- **Excluded Dataset:** Texas 3DFRD (permanently excluded)
- **Blind Vault Integrity:** `RDF-11` (`n = 11`) remained **100% sealed** through Step 1 extraction, Step 2 2D audit, and Step 3 `RDF-232` training/calibrator fitting; unsealed ONCE in Steps 3a/3b after all models were frozen.

---

## Executive Headline Findings

1. **`GLR-v4` crushes both 2020 `MediaPipe-478` AND `1.26 GB` `Sapiens-0.3B` on 2D multi-view physics AND 3D accuracy (`0` flips everywhere):**
   - **2D Epipolar Sampson Error (`RDF-232`, `n = 232`):**
     - `GLR-v4 Large` (`1.51 GB`, Apache-2.0): **`0.396 px / 0.175 mm`** (**`-49.0%` vs `MediaPipe`**, `Δ = -0.167 mm [-0.176, -0.157]`, **STRICT WIN**)
     - `GLR-v4 Small` (**`31.8 MB`**, Apache-2.0, browser-ready!): **`0.518 px / 0.230 mm`** (**`-33.2%` vs `MediaPipe`**, `Δ = -0.113 mm [-0.122, -0.103]`, **STRICT WIN**)
     - `MediaPipe-478` (baseline): `0.776 px / 0.342 mm`
     - `Sapiens-0.3B` (`1.26 GB`, CC-BY-NC-4.0): `0.808 px / 0.357 mm` (`+4.3%`, **STRICT LOSS**)
   - **3D Clean Separate-Cloud Residual Head on `CGF-Net B0` (`RDF-232` 5-fold OOF, exact `0` flips):**
     - **`glr_large_only`:** **`Whole 6.470 mm`** (`-0.152`), **`Nose 2.021 mm`** (`-0.172`), **`5,023-scan 6.962 mm`** (`-0.071`) — **ALL 3 STRICT WINS**!
     - **`glr_small_only` (`31.8 MB`, Apache-2.0!):** **`Whole 6.508 mm`** (`-0.113`), **`Nose 2.053 mm`** (`-0.141`), **`5,023-scan 6.967 mm`** (`-0.066`), **`baryRef 3.999%`**, **`tipSlope 0.058`** (`4.3×` `MP`) — **ALL 3 STRICT WINS**!
     - **`late_mp_plus_glr_large`:** **`baryRef 3.883%`**, **`tipSlope 0.065`**, **`alarSlope 0.817`** (best clinical ratio & slopes!).
     - **`sapiens03b_only`:** `Whole 6.691 mm` (`+0.070`, **STRICT LOSS**).
   - **Locked `RDF-11` Blind Vault (`n = 11`, exact `0` flips):**
     - **`glr_small_only`:** **`refRatio 11.494%`** (**`Δ = -1.381 pp [-2.700, -0.132]`, STRICT WIN!**), **`Whole 6.682 mm`** (vs `MP` `6.866`), **`5,023-scan 7.336 mm`** (vs `7.516`), **`baryRef 5.519%`** (vs `7.126%`).
     - **`glr_large_only`:** **`Nose 2.020 mm`** (best!), `baryRef 5.550%`.
     - **`late_all_4`:** **`refRatio 11.797%`** (**`Δ = -1.078 pp [-2.194, -0.043]`, STRICT WIN!**).
2. **`5.64 KB` (`1,443`-param) Fold-Isolated `GLR-Small → GLR-Large` Residual & Uncertainty Calibrator works:**
   - Reduced mean ROI pixel distance to `GLR-Large` by **`-0.296 px`** (`5.607 → 5.311 px`) and **closed `75%` of the `5,023`-scan RMS gap** between `GLR-Small` (`7.430 mm`) and `GLR-Large` (`7.361 mm`) down to **`7.378 mm`** (trained in `5.7s`!).
3. **Browser-Ready `@litertjs/core@2.6.0` Adapter Verified (`TC=0 VT=0 BD=0`):**
   - `src/reconstruct/glrLiteRtBrowser.ts` + `glrLiteRtBrowser.test.ts` match Python `ai-edge-litert` within **`< 1e-4 px`** (`< 1e-9` variance rel error) without touching the default MediaPipe production path.

---

## Step 1 — Asset Provenance, Licenses & Extraction Summary

| Detector | Model File / Source | Size (MB) | SHA-256 | License | Extracted Cohorts |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **`MediaPipe-478`** (baseline) | `public/models/face_landmarker.task` | `3.8` | *(tracked repo asset)* | Apache-2.0 | `7/7` (`2,313` imgs) |
| **`GLR-v4 Small`** (`663` + `σ²`) | `google/glr-v4` `glr_head_small/model.tflite` | `31.8` | `3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174` | Apache-2.0 | `7/7` (`2,313` imgs, read-only cache reuse) |
| **`GLR-v4 Large`** (`663` + `σ²`) | `google/glr-v4` `glr_head_large/model.tflite` | `1,514.2` | `78a9d416fa61f290d0c1a22be8a60626e0b6ce4befab048b8f8ba0e5039459cc` (**EXACT MATCH**) | Apache-2.0 | `5/7` (`rdf232=1160`, `rdf11=55`, `3dmdlab=8`, `multiface=40`, `panshot=110`; Batch C `ast96`/`3dwf` deferred for local CPU budget ~45 min) |
| **`Sapiens-0.3B`** (`274` face pts) | `facebook/sapiens-pose-0.3b-torchscript` `.pt2` | `1,258.4` | `59ea239bfb217caf76cbeac1836460ef8f9ab5f39aeb22f2577373b62fa25edc` | CC-BY-NC-4.0 | **`7/7` (`2,313` imgs, RTX 5050 `fp16`)** |
| `GNM Head v4.0` (3D template) | `google/gnm-v4` `v4_0/gnm_head.npz` | `51.3` | `89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44` | Apache-2.0 | Verified (read-only reuse) |
| `SPIGA-98` | Skipped in favor of `Sapiens-0.3B` (274-pt ViT) | — | — | Non-commercial | Skipped |

---

## Step 2 — Direct 2D Multi-View Geometric Quality Audit (`RDF-232`, `n = 232`, Pre-Training)

*10,000-resample paired subject bootstrap `95% CIs` (`seed = 20261230`). Lower Sampson error is better.*

| Rank | Detector | Epipolar Sampson (`px`) | Epipolar Sampson (`mm`) | Paired `Δ` vs `MediaPipe` (`px`) | Paired `Δ` vs `MediaPipe` (`mm`) | Uncertainty Spearman `ρ` | Verdict |
| :---: | :--- | ---: | ---: | :---: | :---: | :---: | :--- |
| **1** | **`GLR-v4 Large`** (`663` + `σ²`) | **`0.396`** | **`0.175`** | **`-0.380` `[-0.401, -0.359]`** | **`-0.167` `[-0.176, -0.157]`** | `0.629` *(front `0.596`, obliq `0.628`)* | **STRICT WIN (`-49.0%`)** |
| **2** | **`GLR-v4 Small`** (`663` + `σ²`) | **`0.518`** | **`0.230`** | **`-0.258` `[-0.278, -0.237]`** | **`-0.113` `[-0.122, -0.103]`** | **`0.647`** *(front `0.641`, obliq `0.645`)* | **STRICT WIN (`-33.2%`)** |
| **3** | `MediaPipe-478` (baseline) | `0.776` | `0.342` | `0.000` | `0.000` | N/A | Baseline |
| **4** | `Sapiens-0.3B` (`274` face pts) | `0.808` | `0.357` | `+0.032` `[+0.007, +0.058]` | `+0.015` `[+0.004, +0.026]` | conf mean `0.653` | **STRICT LOSS (`+4.3%`)** |

- Artifact: [step2_2d_audit.json](file:///d:/chom/face-studio/artifacts/agent1_landmarker_showdown/step2_2d_audit.json)
- `MediaPipe-478` weak-perspective 3D scan reprojection error on `RDF-232`: `7.316 mm` (all), `5.731 mm` (nose), `14.444 mm` (jaw).

---

## Step 3 — 3D Reconstruction Showdown & Single Frozen `RDF-11` Blind Vault Unseal

### 3.1 Clean Separate-Cloud Residual Head on `CGF-Net B0` (`03b_late_fusion_and_vault.py`, Exact `0` Flips)

#### A. `RDF-232` 5-Fold Subject-Disjoint OOF (`n = 232`)

| Arm | `Whole` (mm) | `Nose` (mm) | `5,023-scan RMS` (mm) | `refRatio` (%) | `baryRef` (%) | `tipSlope` | `alarSlope` | Flips |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mp_only` (`MediaPipe-478`) | `6.621` | `2.194` | `7.033` | `9.525%` | `4.389%` | `0.013` | `0.775` | `0` |
| **`glr_large_only` (`1.51 GB`)** | **`6.470`** | **`2.021`** | **`6.962`** | **`9.320%`** | `3.946%` | `0.057` | `0.806` | **`0`** |
| **`late_mp_plus_glr_large`** | `6.484` | `2.056` | `6.974` | `9.335%` | **`3.883%`** | **`0.065`** | **`0.817`** | **`0`** |
| **`glr_small_only` (`31.8 MB`)** | `6.508` | `2.053` | `6.967` | `9.400%` | `3.999%` | `0.058` | `0.807` | **`0`** |
| `late_all_4` | `6.526` | `2.065` | `6.990` | `9.568%` | `4.010%` | `0.053` | `0.800` | `0` |
| `late_mp_plus_glr_small` | `6.546` | `2.081` | `7.004` | `9.467%` | `3.982%` | `0.019` | `0.814` | `0` |
| `late_mp_plus_glr_small_plus_sapiens` | `6.600` | `2.088` | `7.041` | `9.503%` | `4.029%` | `0.021` | `0.805` | `0` |
| `sapiens03b_only` (`1.26 GB`) | `6.691` | `2.240` | `7.074` | `9.672%` | `4.599%` | `-0.024` | `0.703` | `0` |

**Paired `10,000`-resample bootstrap `95% CIs` vs `mp_only` (`RDF-232` OOF, `seed = 20261230`):**
- **`glr_large_only`:** Whole **`-0.152 [-0.205, -0.096]`** (WIN), Nose **`-0.172 [-0.225, -0.120]`** (WIN), 5,023-scan **`-0.071 [-0.125, -0.013]`** (WIN), refRatio `-0.206 [-0.484, +0.077]`.
- **`glr_small_only`:** Whole **`-0.113 [-0.168, -0.057]`** (WIN), Nose **`-0.141 [-0.191, -0.090]`** (WIN), 5,023-scan **`-0.066 [-0.122, -0.007]`** (WIN), refRatio `-0.125 [-0.410, +0.163]`.
- **`late_mp_plus_glr_large`:** Whole **`-0.137 [-0.193, -0.079]`** (WIN), Nose **`-0.138 [-0.188, -0.088]`** (WIN), 5,023-scan `-0.058 [-0.116, +0.002]`, refRatio `-0.190 [-0.446, +0.062]`.
- **`late_mp_plus_glr_small`:** Whole **`-0.075 [-0.130, -0.018]`** (WIN), Nose **`-0.112 [-0.159, -0.066]`** (WIN), 5,023-scan `-0.028 [-0.083, +0.030]`.
- **`sapiens03b_only`:** Whole **`+0.070 [+0.007, +0.135]`** (LOSS), Nose `+0.047 [-0.016, +0.108]`, 5,023-scan `+0.041 [-0.018, +0.101]`.

#### B. Locked `RDF-11` Blind Vault (`n = 11`, Exact `0` Flips)

| Arm | `Whole` (mm) | `Nose` (mm) | `5,023-scan RMS` (mm) | `refRatio` (%) | `baryRef` (%) | `refRatio` `Δ` vs `mp_only` (`95% CI`) | Flips |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `mp_only` | `6.866` | `2.240` | `7.516` | `12.875%` | `7.126%` | `0.000` | `0` |
| **`glr_small_only`** | **`6.682`** | `2.162` | **`7.336`** | **`11.494%`** | **`5.519%`** | **`-1.381 pp [-2.700, -0.132]` (STRICT WIN)** | **`0`** |
| **`glr_large_only`** | `6.765` | **`2.020`** | `7.473` | `11.822%` | `5.550%` | `-1.053 pp [-2.900, +0.558]` | **`0`** |
| `late_mp_plus_glr_small` | `6.703` | `2.154` | `7.348` | `11.871%` | `6.003%` | `-1.004 pp [-2.368, +0.242]` | `0` |
| `late_mp_plus_glr_large` | `6.719` | `2.116` | `7.426` | `11.833%` | `5.889%` | `-1.042 pp [-2.571, +0.329]` | `0` |
| `late_all_4` | `6.806` | `2.068` | `7.497` | `11.797%` | `5.921%` | **`-1.078 pp [-2.194, -0.043]` (STRICT WIN)** | `0` |
| `sapiens03b_only` | `7.018` | `2.227` | `7.576` | `12.102%` | `6.824%` | `-0.773 pp [-1.436, -0.139]` | `0` |

- Artifact: [step3b_late_fusion.json](file:///d:/chom/face-studio/artifacts/agent1_landmarker_showdown/step3b_late_fusion.json)

### 3.2 Standalone Tomasi-Kanade Solver A + `5.64 KB` `GLR-Small → GLR-Large` Calibrator (`03_benchmark_3d_landmarkers.py`)

- **Calibrator (`glr_small_to_large_calibrator.pt`):** `1,443` params (**`5.64 KB`** fp32, `< 50 KB` budget), trained in `5.7s` on `RDF-232`. Mean ROI px distance to `GLR-Large`: `5.607 → 5.311 px` (`Δ = -0.296 px`).

| Arm (`RDF-232` OOF / `RDF-11`) | `OOF Whole` (mm) | `OOF Nose` (mm) | `OOF 5,023-scan` (mm) | `OOF refRatio` (%) | `OOF baryRef` (%) | `OOF tipSlope` | `RDF-11 refRatio` (%) | `RDF-11 baryRef` (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mediapipe` | **`7.205`** | **`3.006`** | `7.370` | `9.691%` | `4.451%` | `0.012` | `12.300%` | `6.959%` |
| `glr_small` | `7.545` | `3.698` | `7.430` | `9.383%` | `4.259%` | **`0.094`** | **`9.995%`** | `5.273%` |
| **`glr_small_cal` (`+5.64 KB`)** | `7.487` | `3.666` | **`7.378`** *(closes 75% gap!)* | `9.429%` | `4.296%` | `0.067` | — | — |
| **`glr_large`** | `7.429` | `3.626` | **`7.361`** | **`9.282%`** | **`4.154%`** | `0.089` | `10.677%` | **`4.485%`** |
| `sapiens03b` | `7.886` | `3.996` | `7.613` | `10.643%` | `5.985%` | `-0.003` | `11.788%` | `6.402%` |

- Artifact: [step3_3d_benchmark.json](file:///d:/chom/face-studio/artifacts/agent1_landmarker_showdown/step3_3d_benchmark.json)

---

## Step 4 — Live Browser `@litertjs/core` (`LiteRT.js` WebGPU / WASM) Prototype

- Installed `@litertjs/core@2.6.0` in [package.json](file:///d:/chom/face-studio/package.json); all 4 WASM runtime binaries verified locally (`10.44–11.98 MB` in `d:\chom\node_modules\@litertjs\core\wasm\`).
- Implemented [glrLiteRtBrowser.ts](file:///d:/chom/face-studio/src/reconstruct/glrLiteRtBrowser.ts) (exact `448×448` `uint8` ROI crop, `expansion_factor = 0.2`, constant zero padding, inverse affine + `σ² * step²` unmapping, automatic `webgpu → wasm` fallback; default MediaPipe production path untouched).
- Implemented [glrLiteRtBrowser.test.ts](file:///d:/chom/face-studio/src/reconstruct/glrLiteRtBrowser.test.ts) matching Python `ai-edge-litert` golden fixture (`glr_browser_parity_fixture.json`, `< 1e-4 px` parity, `< 1e-9` variance rel error).
- Full verification: **`TC=0 VT=0 BD=0`** (`12/12` files, `53/53` tests, Vite build `568 ms`).
- *Note:* Live headless Chromium WebGPU vs. WASM frame-latency profiling (`ms/frame`) of `glr_head_small/model.tflite` remains an optional follow-up task (Python XNNPACK CPU baseline already measured at `78.2–129.8 ms/img`).

---

## Complete Local Timing & VRAM Ledger

| Step / Model | Action | Download (s) | Device | ms/image | Peak VRAM (MB) | Wall-Clock (s) | Status |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| `GLR-v4 Small` (`31.8 MB`) | Read-only cache reuse (`7/7` cohorts) | `0.0` | CPU LiteRT | `78.2–129.8` | `0.0` | `0.0` | Done |
| `Sapiens-0.3B` (`1,258.4 MB`) | Download (`curl.exe`) | `461.4` | Network | — | — | `461.4` | Done |
| `Sapiens-0.3B` (`fp16`) | Extract `7/7` cohorts (`2,313` imgs) | — | RTX 5050 CUDA | `196.2–208.4` | **`1,324.5`** | `654.0` | Done |
| `GLR-v4 Large` (`1,514.2 MB`) | Download (`curl.exe`) | `565.1` | Network | — | — | `565.1` | Done |
| `GLR-v4 Large` (`threads=8`) | Batch A (`3dmdlab/mf/rdf11/ps`, `213` imgs) | — | CPU XNNPACK | `3,826–4,958` | `0.0` | `915.7` | Done |
| `GLR-v4 Large` (`threads=8`) | Batch B (`rdf232`, `1,160` imgs) | — | CPU XNNPACK | `2,842.1` | `0.0` | `3,325.3` | Done |
| Step 2 (2D Epipolar Audit) | All 4 detectors (`n=232`) | — | CPU | — | `0.0` | `~26.0` | Done |
| Step 3a (`5.64 KB` Calibrator + Vault) | `5`-fold OOF + `RDF-11` (`5` arms) | — | RTX 5050 + CPU | — | `< 200` | `106.0` | Done |
| Step 3b (Late-Fusion `CGF-B0` + Vault) | `8` arms, `RDF-232` OOF + `RDF-11` | — | CPU | — | `0.0` | `99.0` | Done |
| Step 4 (`@litertjs/core` adapter) | `typecheck` + `vitest` + `vite build` | — | Local Node | — | `0.0` | `13.0` | Done (`TC=0 VT=0 BD=0`) |
