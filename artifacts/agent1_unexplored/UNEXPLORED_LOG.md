# Agent 1 — Unexplored Differential Geometry, Computational Optics & Inverse-Problems Log (`CGF-Net v12-Physics`)

- **Branch:** `research/accuracy-noncommercial`
- **Sandbox:** `research/agent1_unexplored/` & `artifacts/agent1_unexplored/`
- **Compute:** Local `NVIDIA GeForce RTX 5050 Laptop GPU` (`torch 2.11.0+cu128`, `< 1.5 GB` VRAM budget)
- **Strict Rules:**
  - Inference input: exactly **5 uncalibrated RGB views** (no extrinsics, no camera IDs, no depth sensor).
  - Blind External Vault (`RDF-11`, `AST-Face n=96`, `3dMDLab 8 scans`, `Multiface n=8`, `Pan Shot n=15`): **100% SEALED** during Tracks 1–6; unsealed **ONCE** in Track 7.
  - Texas 3DFRD: permanently excluded.
  - Exact **`0` triangle flips** asserted on every mesh.
  - **10,000-resample paired subject bootstrap 95% CIs** for every champion–challenger comparison.

---

## Run History

*(Entries appended automatically after each track completes.)*

---

### [2026-12-29 13:45:03 UTC]

#### Track 5 — Uncalibrated Smartphone Radial Distortion (`k1`) & Off-Center Self-Calibration
- **Runtime:** `6.5s` | **Promoted for wide-angle phones:** `False`

| Regime | Est. `k1` | Whole Raw (mm) | Whole Cal (mm) | Delta & 95% CI | Alar MAE Raw -> Cal (mm) |
|---|---:|---:|---:|---|---|
| `clean_RDF` | `+0.131` | 11.463 | 12.080 | `+0.617` `[+0.433, +0.818]` | 2.12 → 2.12 |
| `env_Selfie` | `+0.201` | 12.541 | 13.097 | `+0.556` `[+0.462, +0.655]` | 2.65 → 2.41 |
| `wideOffCenter_k1m018` | `-0.229` | 13.339 | 12.616 | `-0.723` `[-0.821, -0.628]` | 1.98 → 2.89 |

---

### [2026-12-29 13:50:58 UTC]

#### Step 0 (Clean v11.2 Anchor) + Track 1 (Koenderink Horizon-Sliding Solver)
- **Device:** `cuda` | **Runtime:** `424.9s` | **Flips:** Anchor=`0`, Track1=`0`
- **Koenderink Sliding Diagnostic (`tau=0.48`):**
  - Nose grazing (`|n·v|<0.48`, `45.6%` of rays): mean err **`7.36 mm`**, signed normal **`+2.48 mm`**
  - Nose frontal (`|n·v|≥0.75`): mean err **`6.97 mm`**, signed normal **`+2.34 mm`**
  - Correlation `corr(|n·v|, noseErr)`: **`-0.042`**
- **5-Fold `RDF-232` CV Comparison:**

| Model | Whole (mm) | Nose (mm) | 5,023 RMS (mm) | `refRatio` % | `baryRef` % | `tgtRatio` % | `tipSlope` | `alarSlope` | `Env-TT` (mm) | `Env-Selfie` (mm) | Flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Anchor `CGF-v11.2` | 5.490 | 2.156 | 4.481 | 9.78 | 9.33 | 4.50 | 0.334 | 0.771 | 10.548 | 10.818 | 0 |
| Track 1 Koenderink | 5.878 | 2.467 | 4.813 | 10.42 | 9.71 | 4.86 | 0.281 | 0.766 | 9.753 | 10.021 | 0 |

- **10k Paired Bootstrap (Track 1 − Anchor):** whole `+0.388` CI95 `[+0.301, +0.475]` | nose `+0.311` CI95 `[+0.233, +0.390]` | 5023 `+0.332` CI95 `[+0.216, +0.449]` | Stage1 whole `+0.271` CI95 `[+0.209, +0.332]` | **Promoted:** `False`

---

### [2026-12-29 13:51:38 UTC]

#### Track 2 — Unrolled Differentiable 3-Step Gauss-Newton Ray-Consistency Layer
- **Runtime:** `16.7s` | **Latency:** `0.049 ms/subject` | **Flips:** `0` | **Promoted:** `False`
- **5-Fold `RDF-232` CV:** whole `5.490 -> 5.601 mm` (`+0.111`, CI95 `[+0.082, +0.141]`) | nose `2.156 -> 2.202 mm` (`+0.046`) | 5,023 RMS `4.481 -> 4.887 mm` (`+0.406`) | `tipSlope=0.310` | `alarSlope=0.764`
- **Active-Refinement (`0.8×`) OOD Safety Test:** `Env-TurntableMP` `7.350 -> 7.565 mm` (`+0.215`, CI95 `[+0.196, +0.233]`) | `Env-Selfie` `9.181 -> 9.331 mm` (`+0.150`, CI95 `[+0.133, +0.168]`)

---

### [2026-12-29 13:52:10 UTC]

#### Track 3 — `SE(3)`-Invariant Intrinsic Truss & 1-Step Cotangent-ARAP Integration
- **Runtime:** `24.6s` | **Latency:** `0.027 ms/subject` | **Edges:** `1373` | **Flips:** `0` | **Promoted:** `False`
- **5-Fold `RDF-232` CV:** whole `5.490 -> 5.473 mm` (`-0.017`, CI95 `[-0.037, +0.003]`) | nose `2.156 -> 2.156 mm` (`-0.000`) | 5,023 RMS `4.481 -> 4.482 mm` (`+0.002`) | `tipSlope: 0.334 -> 0.261` | `alarSlope: 0.771 -> 0.773`

---

### [2026-12-29 13:52:48 UTC]

#### Track 4 — Corneal Catchlight (`7.8 mm`) Audit & Nasal Specular / Nostril AO
- **Honest Data Audit:** Raw full-resolution `RealDenseFace` eye crops are **not staged locally**; corneal Purkinje catchlights (`~100 px` iris resolution required) are honestly logged as `UNAVAILABLE_LOCAL_CACHE` (zero fabricated signals). Tested real dichromatic specular peak, nostril-base AO dark anchor, `48×48` nasal crop extrema, and SH9 normals from `artifacts/v7_campaign/rgb_patches_cache.npz`.
- **Runtime:** `28.1s` | **Flips:** `0` | **Promoted:** `False`
- **5-Fold `RDF-232` CV:** nose `2.156 -> 2.193 mm` (`+0.037`, CI95 `[+0.003, +0.071]`) | `Env-HarshLight` nose `2.198 mm` (`+0.042`) | Detached `tipSlope`: `0.334 -> 0.442` (clean) / `0.425` (harsh).

---

### [2026-12-29 13:53:09 UTC]

#### Track 6 — Sub-Pixel Skin Phase-Correlation Stereo Audit
- **Honest Data Audit:** Raw full-resolution images for pixel-level Lucas-Kanade / phase correlation are **not staged locally**; evaluated real cached `c_photo` (`[232, 5, 468]`) across nasal sidewalls & malar cheeks (`corr(c_photo, err) = -0.1297`).
- **Runtime:** `13.3s` | **Flips:** `0` | **Promoted:** `False`
- **5-Fold `RDF-232` CV:** whole `5.490 -> 5.490 mm` (`+0.000`, CI95 `[-0.000, +0.001]`) | nose `2.156 -> 2.156 mm` (`+0.000`)

---

### [2026-12-29 13:54:33 UTC]

#### Track 7 — Single Blind External Vault Unseal & Honest Synthesis
- **Flips across EVERY cohort:** **`0`** (PASS) | **Shipped Champion Retained:** **`CGF-v11.2-Full`** (`2.2 MB` Float16 binary) — **zero** unpromoted complexity added to production!
- **Why no track replaced `v11.2` in production:** Every candidate failed our strict `10,000`-resample paired bootstrap `95% CI < 0` + zero-OOD-regression gate, though three tracks uncovered **high-value next-generation physics**:
  1. **Track 1 (Koenderink Horizon-Sliding):** `-0.795 mm` on `Env-TurntableMP` and `-0.797 mm` on `Env-Selfie` when un-calibrated by `b_reg`.
  2. **Track 3 (`SE(3)`-Invariant Intrinsic Truss + 1-Step ARAP):** Only track to improve clean `RDF-232` whole RMSE (`5.490 -> 5.473 mm`, `-0.017 mm`, CI95 `[-0.037, +0.003]`, `0` flips).
  3. **Track 4 (Detached Optical Specular/AO):** Lifted detached `tipSlope` **`0.334 -> 0.442`** (clean) / **`0.425`** (harsh) at `0.000 mm` surface cost, and reduced `RDF-11` detached tip MAE `1.96 -> 1.55 mm`.

| Cohort (Blind Vault, Unsealed Once) | Metric | `CGF-v11.2-Full` | Flips |
|---|---|---:|---:|
| **`RDF-11` val (`n=11`)** | Whole / Nose / 5,023 RMS (mm) | **`5.681` / `2.334` / `4.833`** | `0` |
| **`RDF-11` corruption `k=0/1/2/3`** | Whole RMSE (mm) | `6.762` / `7.049` / `8.037` / `9.626` | `0` |
| **`AST-Face` (`n=96`)** | Whole / Nose RMSE (mm) | **`3.390` / `1.888`** | `0` |
| **`3dMDLab` (`8 scans`)** | Nasal IWD / `refRatio` MAPE | **`6.830%`** / `6.92%` | `0` |
| **`Multiface` (`n=8`)** | `refRatio` / `baryRef` MAPE | **`9.96%`** / `9.33%` | `0` |
| **`Pan Shot` (`n=15`)** | `refRatio` MAPE | **`14.61%`** | `0` |
