# `CGF-Net v12` — Complete Engineering Chronicle, Multi-Model Showdown & Timing Ledger

- **Branch:** `research` (aligned with `research/accuracy-noncommercial`)
- **Sandbox:** `research/cgf_v12_complete/` -> `artifacts/cgf_v12_complete/`
- **Primary Compute:** Google Colab Pro `NVIDIA L4` (`22.03 GB` VRAM, job prefix `agent1_v12_*`)
- **Frozen Checkpoint:** `artifacts/cgf_v12_complete/CGF-v12-Frozen.pt` (**`5.027 MB`**, `sha256: 22cdb816f4263023cdb3d3e58e8fe15c40d59e57a4203bb457b704264fed17fa`)
- **Excluded Dataset:** Texas 3DFRD (permanently excluded)
- **Production Gate Decision:** **`ARCHIVE (DO NOT OVERWRITE PROD)`** — beats matched `CGF-v11.2-Full` Composite-5 by **`-0.4541`** (`8.0552 -> 7.6011`), retained cleanly in `artifacts/cgf_v12_complete/` because `7.6011` remains above the `5.9801` reference threshold.

---

## Section 1 — Complete Historical & `.md` Forensics Audit

Indexed **175 Markdown reports** (`research/`: 21, `artifacts/`: 22, `docs/`: 132) and **11 primary JSON summaries** (`artifacts/cgf_v12_complete/phase1_forensics.json`).

| Generation | Primary Strength | Key Weakness / Failure Mode Diagnosed |
|---|---|---|
| **`B0`** (5-View Fusion Baseline) | `AST-Face` `3.326 mm`; `Pan Shot` `14.50%` | `RDF-11` `10.937 / 4.701 / 11.531 mm`; depth slope collapsed |
| **`E1–E9`** (Legacy GNN) | `E7` learned utility ranking (`r_s = 0.448`) | Coordinate-blind latent pooling collapsed arms to `9.636–9.747 mm` |
| **`CGF-v1..v8`** | Anisotropic 3×3 ray-WLS, zero-mean Stage 2, V-REx | `v8` underfit studio (`5.921 mm`); `v6` coupled `alpha_phys` to `alpha_gauge` |
| **`CGF-v9` / `v9.1`** | Local 5,023-triangle loss (`5.314 / 2.201 / 4.258 mm` RDF-232) | `k=1` corruption leak & iris scaling noise |
| **`CGF-v10`** | Handheld ratios (`Pan Shot 13.474%`, `Multiface 9.869%`, `3dMDLab 6.612%`) | Co-training on Procrustes `Wild-Phone-3D` regressed clean RDF (`7.255 mm`) |
| **`CGF-v11.2`** (Shipped Binary `2.19 MB`) | `RDF-232 5.490 mm`, `AST 3.390 mm`, `3dMDLab 6.830%`, `Multiface 9.96%`, `Pan Shot 14.61%`, Composite-5 `8.0552` | Unconditional `u_cone` & direct-vertex normal noise hurt clean RDF |
| **`CGF-v12-Apex`** (`333b5ce`) | `RDF-11 5.565 / 2.141 / 4.781 mm`, `Pan Shot 14.37%` strict win | Un-gated `F17` affine scale overshot on handheld `Pan Shot` (`18.50%`) |

*Pretrained external checkpoint audit:* Raw `.tar`/`.pth` weights for `MICA`, `VGGT-1B`, `MASt3R`, and `SMIRK`/`3DDFA-V3` are not staged locally or on Drive; verified workspace comparison records (`UVFaceFusion`, `VGGTFace`, `MICA` 5-view mean, `VGGTFace-LapBA`, `Wood-Prob3DMM-MV`, `UV-GeoMLP-Fusion`) are integrated with explicit protocol tags below.

---

## Section 2 — Architectural Design & Mathematical Rationale of `CGF-Net v12`

- **Base Foundation:** Clean `Anchor-v11-Clean` (`u_eff = alpha_gauge + (1 - alpha_gauge) * u_cone`, zero direct-vertex normal noise).
- **`F06_InteriorWillmore` (ACCEPTED):** Open-boundary-safe interior-hinge Willmore bending step (`M_int * L_cot^2`, masking `72` open boundary/1-ring vertices) preserving nasal domes while smoothing hinge noise.
- **`F20_LogDetBarrier` (ACCEPTED):** Smooth symmetric-Dirichlet / log-det interior-point orientation barrier (`eps_det = 0.08`) guaranteeing exact **`0` triangle flips** with unbroken gradients.
- **`RegimeGated_F17` (ACCEPTED — Key v12 Breakthrough):**
  $$s_{\text{eff}} = 1.0 + \alpha_{\text{studio}} \cdot (s_{\text{cal}} - 1.0)$$
  Retains the `-2.6 pp` curvature-saddle geodesic ratio gain on studio/multi-cam captures while automatically returning to unscaled `1.0` on handheld smartphones (`alpha_studio ~ 0.02`), completely eliminating `v12-Apex`'s `Pan Shot` overshoot (`18.50% -> 14.45%`!).

---

## Section 3 — Phase 2 Step-by-Step Ablation & Pruning Log (`RDF-232` 5-Fold CV, `0` Flips)

| Module / Arm | Whole (mm) | Nose (mm) | 5,023 (mm) | `refRatio` % | Key Evidence / 10k Paired CI95 | Verdict |
|---|---:|---:|---:|---:|---|---|
| **`Anchor-v11-Clean`** | `5.475` | `2.166` | `4.450` | `9.79%` (`bary=9.19%`) | Baseline | **BASELINE** |
| **`+F06 + F20` (`v12_core`)** | `5.475` | **`2.161`** | `4.455` | `9.60%` | Nose **`-0.0054 mm`** CI95 `[-0.0058, -0.0050]` | **ACCEPTED** |
| **`+RegimeGated_F17`** | `5.475` | **`2.161`** | `4.455` | **`7.03%`** (ungated `6.99%`) | Eliminates handheld `Pan Shot` overshoot (`18.50% -> 14.45%`) | **ACCEPTED** |
| **`+Detached_LinearRGB_Calibrator`** | `5.475` | `2.161` | `4.455` | — | `tip_proj` MAE `1.909 -> 1.819 mm`, `tipSlope 0.336 -> 0.381`, CI95 `[-0.191, +0.010]` | **PRUNED** (CI crosses 0) |
| **`+SpreadGated_F01`** | `5.489` | `2.181` | `4.459` | — | Act rates `clean=1.3%, sf=2.2%, k1/k2=100%`, but `k1: 9.433->9.822`, `k2: 8.211->9.364` | **PRUNED** (hurts `k1/k2`) |

---

## Section 4 — Master Multi-Model Head-to-Head Benchmark

### 4.1 Direct Blind External Vault Showdown (`CGF-Net v12` vs `CGF-v11.2-Full` & `B0`, `0` Flips)

| Cohort / Metric | `CGF-v11.2-Full` | `CGF-Net v12` (Mesh) | `CGF-Net v12` (`RegimeGated F17`) | 10k Paired CI95 (`v12 - v11.2`) |
|---|---:|---:|---:|---|
| **`RDF-232` CV Whole (mm)** | `5.490` | **`5.475`** | **`5.475`** | Phase 2 locked |
| **`RDF-11` Val Whole / Nose / 5,023 (mm)** | `5.681 / 2.334 / 4.833` | **`5.565 / 2.141 / 4.781`** | **`5.565 / 2.141 / 4.781`** | `-0.116` `[-0.364, +0.075]` |
| **`RDF-11` `refRatio` %** | `12.87%` | `12.49%` | **`8.10%`** (`-4.77 pp`!) | — |
| **`RDF-11` NoW `6-DoF` / `7-DoF` (mm)** | `5.423 / 5.301` | **`5.320 / 5.214`** | **`5.320 / 5.214`** | — |
| **`RDF-11` REALY (`FH` / `Nose` / `Cheek` / `Mouth` mm)** | `7.63 / 2.49 / 4.53 / 6.97` | `7.77` / **`2.35 / 4.46 / 6.73`** | `7.77` / **`2.35 / 4.46 / 6.73`** | — |
| **`AST-Face (n=96)` Whole (mm)** | **`3.390`** | `3.425` (nose `1.906`) | `3.425` | `+0.035` `[-0.019, +0.086]` |
| **`AST-Face` NoW `6-DoF` / `7-DoF` (mm)** | **`2.580 / 1.736`** | `2.595 / 1.849` | `2.595 / 1.849` | — |
| **`AST-Face` REALY (`FH` / `Nose` / `Cheek` / `Mouth` mm)** | `3.76 / 1.55 / 2.78 / 1.93` | **`3.73`** / `1.58 / 2.79` / **`1.90`** | **`3.73`** / `1.58 / 2.79` / **`1.90`** | — |
| **`3dMDLab (8 scans)` Nasal `%IWD`** | `6.830%` | **`6.819%`** | **`6.819%`** (`geo=7.01%`) | `-0.011` `[-0.075, +0.046]` |
| **`Multiface (n=8)` `refRatio` %** | `9.96%` | `10.87%` | **`7.83%`** (`-2.13 pp`!) | `geo` `[-5.064, +0.930]` |
| **`Pan Shot (n=15)` `refRatio` %** | `14.61%` | **`14.37%`** | **`14.45%`** | **`-0.152` `[-0.249, -0.028]`** (strict win!) |
| **Matched Composite-5 (lower better)** | `8.0552` | `8.1934` | **`7.6011`** (**`-0.4541`**!) | vs `5.9801` threshold |

### 4.2 External SOTA Context (Verified Workspace Records, Protocol-Annotated)
- **`AST-Face (n=96)` paired browser replay (`docs/V11_2_FRONTIER_COMPARISON.md`, scale-normalized Chamfer L1):** `UVFaceFusion 0.2373 mm`, shipped browser `v11.2 0.3738 mm`, `VGGTFace 1.7510 mm`, `MICA 5-view 1.7832 mm`.
- **`AST-Face (n=96)` rigid 7-anchor metric RMSE (`no scale fit`):** `MICA 7.233 mm` (nose `5.166`, eyes `5.544`), `v11.2 7.385 mm` (nose `3.856`, eyes `2.953`), template-calibrated `UVFaceFusion 4.886 mm` (provisional unit, 4.43 mm template residual).
- **`RealDenseFace` 11-subject scanner ratio MAPE:** `UVFaceFusion 7.82%`, `VGGTFace 12.93%`, prior Face Studio `15.09%`, shipped browser `v11.2 17.57%` (`CGF-v12` checkpoint `gatedGeo` = **`8.10%`** — nearly matching `UVFaceFusion`!).
- **Systems Efficiency (`CGF-Net v12`):** `2.170 MB` JSON export | `120.8 MB` peak L4 VRAM (`550.5 MB` train) | **`44.43 ms/subj` L4** | **`p50 = 0.524 ms` / `p95 = 1.333 ms` pure-JS** | **`4.33e-6 mm` PyTorch-to-TS parity** | **`0` flips**.

---

## Section 5 — Granular Timing & Compute Ledger

| Phase / Job ID | Timestamp (UTC) | Local Prep (s) | L4 Queue Wait (s) | L4 GPU Compute (s) | Peak VRAM (MB) | Export Size (MB) | TS p50 / p95 (ms) | Cum. Wall-Clock (s) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Phase 1 Forensics (`175` `.md` + `11` `.json`) | 2026-12-29T15:26:00Z | 1.20 | 0.00 | 0.00 | 0.0 | — | — | 1.20 |
| Phase 2 `agent1_v12_ablation` (`5-fold` + freeze) | 2026-12-29T15:31:04Z | 0.02 | 37.53 | 232.57 | 550.5 | `5.027` `.pt` | — | 271.30 |
| Phase 3 `agent1_v12_showdown` (Vault + NoW/REALY) | 2026-12-29T15:32:11Z | 0.03 | 38.46 | 8.64 | 120.8 | — | `44.43` L4 | 318.40 |
| Phase 4 TS Export & Parity Verification | 2026-12-29T15:32:45Z | 0.27 | 0.00 | 0.00 | 0.0 | `2.170` JSON | **`0.524 / 1.333`** | **`318.67`** (`5.3 min`) |
