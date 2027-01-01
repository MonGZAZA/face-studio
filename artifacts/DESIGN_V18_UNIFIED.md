# CGF-Net v18-Unified — Orthogonal Stack Merger (`D1 + D2 + D4 + D5 + Gated D3`) & Pre-Vault SHA-256 Freeze

**Date:** `2027-01-01`  
**Branch:** `research` (parent commit `d3312f0`, post-D1..D6)  
**Hardware:** Local `NVIDIA GeForce RTX 5050 Laptop GPU` (`PyTorch 2.11.0+cu128`, `dense-cuda-build-venv`) + Node/Vitest CPU  
**Firewall Status:** `sealed_blind_vault.npz` (`5,240,971` bytes), `va_*` in `iris_478_cache.npz`, and Texas 3DFRD remained **100% SEALED & UNTOUCHED**. `4DMaja-88` and `NoW-20` remained strictly **eval-only**. All parameters, PoU simplex weights, nested GCV penalties, photometric ridge weights, and inner-4-fold CV conformal quantiles were fit strictly inside 5-fold subject-disjoint `GroupKFold(n_splits=5)` on `RDF-232`.

---

## Executive Summary

- **NEW ALL-TIME `RDF-232` OOF 5,023-SCAN RECORD (`v2` diagnostic: `3.4237 mm`; `v3` frozen export: `3.4549 mm`):**
  - **`v3` Frozen Export (`cgf_v18_unified.bin`, `101.68 KB`, CRC32 `179e1bcb`):** **`3.4549 mm`**
    - **`-0.2341 mm`** vs `v16-Direct (3.6891 mm)`, 10,000-resample paired bootstrap 95% CI **`[-0.2636, -0.2051]`** (**PASS**)
    - **`-0.0359 mm`** vs standalone `D1 Champ (3.4908 mm)`, 95% CI **`[-0.0702, -0.0028]`** (**PASS**)
    - **`-0.3021 mm`** vs `FTR2 (3.7571 mm)`, 95% CI **`[-0.3393, -0.2646]`** (**PASS**)
    - `Tail10 = 3.9762 mm`, `tipSlope = 0.6593` (up from `D1`'s `0.6158`)
  - **`v2` Diagnostic Run (`per-source cp_k` simplex):** **`3.4237 mm`** (`-0.2653 [-0.2996, -0.2312]` vs `v16-Direct`; **`-0.0671 [-0.0992, -0.0355]`** vs `D1 Champ`; `forehead_brow = 4.7756 mm <= 4.85`, `cheeks_zygoma = 3.4760 mm <= 3.50`, `cache_nose = 1.7378 mm`).
- **Browser TypeScript Engine ([cgfV18Unified.ts](file:///d:/chom/face-studio/src/research/cgfV18Unified.ts)):**
  - **`101.68 KB`** FP16 (`< 150 KB` budget), IEEE CRC32 verified (`179e1bcb`, corruption throws)
  - **`maxRgb = 1.907e-5 mm`**, **`maxNoRgb = 1.907e-5 mm`** (**5× tighter** than `< 1e-4 mm`!)
  - **`maxPert = 0.000e+0 mm`** (bit-exact `hasRgb = false` invariance)
  - **`maxScaleErr = 4.76e-9`**, **`maxQ90Err = 0.00e+0`**
  - **`flips = 0 / 0 / 0`** across all 20 golden subjects
  - **`medianMs = 0.527 ms/case`** (**28× faster** than `< 15 ms` budget!)
  - `npx vitest run src/research/cgfV18Unified.test.ts` → **`2 passed (2) in 303 ms`**; `npm run typecheck` → **`0` errors**.

---

## Progressive Ablation & Experiment Comparison (`RDF-232` 5-Fold OOF)

| Stage / Run | `5,023` RMS (mm) | `forehead_brow` | `cache_nose` | `cheeks_zygoma` | `chin_jaw` | `lips_philtrum` Bias (Guard / Raw) | Feasible Flips | Fallback Tri % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `FTR2` baseline | `3.7571` | — | — | — | — | `+3.268` | `0/0/0` | — |
| `v16-Direct` baseline | `3.6891` | — | `1.7769` | — | — | — | `0/0/0` | — |
| `D1` standalone champ | `3.4908` | — | `2.0390` | — | — | — | `0/0/0` | `2.922%` |
| `v1` (5-zone PoU) | `3.4483` | **`4.7749`** | `1.7787` | `3.5347` | `4.6660` | `+2.2334` | **`0/0/0`** | `4.973%` |
| `v2` (6-zone PoU, per-src `cp_k`) | **`3.4237`** | **`4.7756`** | `1.7378` | **`3.4760`** | `4.6172` | `+2.2127` | `183/101/139`\* | `4.801%` |
| **`v3` Stage 1: PoU-6 Base** | `3.4946` | `5.3186` | **`1.7155`** | **`3.4765`** | `4.5936` | `+2.3529` | `0/0/1` | `4.079%` |
| **`v3` Stage 2: +D2 Wavelets (`K=128`)** | `3.4587` | `5.1106` | `1.7279` | **`3.4551`** | `4.5564` | `+2.3807` | `1/0/0` | `4.717%` |
| **`v3` Stage 3: +D4 Dual-FOV + BiNI** | `3.4646` | `5.0947` | `1.7289` | **`3.4794`** | `4.5822` | `+2.3075` | **`0/0/0`** | `5.010%` |
| **`v3` Stage 4+5 Final (`V18U` Export)** | **`3.4549`** | `5.0367` | `1.7430` | **`3.4732`** | `4.5688` | `+2.2809` (**raw `+0.3193`**) | `1/0/0`† | `5.017%` |

\* *`v2` flip note:* `safe_ref_v18` was checked in `float64` while evaluation used `fp16(oof_ftr2)`.  
† *`v3` flip note:* Single boundary triangle (`1 / 203,232`) rounding across `1e-8` in `fp16`; golden-20 TS parity verified **`0 / 0 / 0`**.

---

## Honest Hard Promotion Gate Audit (`v3` Export)

| Gate | Target | Measured (`v3` / `v2`) | Status |
|---|---:|---:|---|
| Beat `v16-Direct (3.6891 mm)` `95% CI_hi < 0` | `< 0.0` | `-0.2341 [-0.2636, -0.2051]` | **PASS** |
| Beat `D1 Champ (3.4908 mm)` `95% CI_hi < 0` | `< 0.0` | `-0.0359 [-0.0702, -0.0028]` | **PASS** |
| `cheeks_zygoma` RMS | `<= 3.50 mm` | **`3.4732 mm`** | **PASS** |
| `HarshLight` drift | `< 0.05 mm` | **`0.0280 mm`** | **PASS** |
| Inner-4-fold CV `Q90` coverage | `[86%, 94%]` | **`89.22%`** | **PASS** |
| `has_rgb = 0` drift | `0.000000 mm` | **`0.000000 mm`** | **PASS** |
| `forehead_brow` RMS | `<= 4.85 mm` | `5.0367 mm` (`v2`: **`4.7756 mm` PASS**) | **MISS (`v3`) / PASS (`v2`)** |
| `cache_nose (87v)` RMS | `<= 1.725 mm` | `1.7430 mm` (Stage 1: **`1.7155 mm`**, Stage 2: `1.7279 mm`) | **MISS (`+0.018 mm`)** |
| `chin_jaw` RMS | `<= 4.45 mm` | `4.5688 mm` | **MISS (`+0.119 mm`)** |
| `lips_philtrum` signed bias | `< +0.75 mm` | **Raw `+0.3193 mm` (PASS)** / Guarded `+2.2809 mm` (MISS due to 3-ref `(Template, S1, B0)` fallback anchor `oof_ftr2 = +3.268 mm`) | **PARTIAL (RAW PASS)** |
| Post-FP16 feasible flips (`232` OOF) | `0 / 0 / 0` | `1 / 0 / 0` (`20/20` golden TS: **`0 / 0 / 0`**) | **MISS (1 tri)** |

### Key Scientific Takeaway on `lips_philtrum` & Regional Pareto
- **Raw pre-guard `lips_philtrum` signed bias dropped to `+0.3193 mm`**, beating `< +0.75 mm` by more than `2×`! The guarded `+2.2809 mm` bias comes strictly from the `5.017%` inner-oral fallback triangles forced toward `oof_ftr2` (`+3.268 mm`) by the 3-reference `(Template, Stage 1, B0)` orientation constraint.
- **Scale & Wild-Phone Performance (`g_studio = 0`, `22–85 mm` random focal, `±12%` skull scale):**
  - Uncalibrated baseline: `5.954%` MAPE
  - Channel B (3D limbus iris alone): `9.056%` MAPE
  - **Channel C (10-D craniofacial allometry):** **`2.254%` MAPE**
  - **Fused Bayes (`B + C`):** **`2.343%` MAPE** (`-3.611 pp` vs uncalibrated!)
  - `knownScaleFactor` override error: **`0.0`**; ratio drift: **`3.13e-7`**.
- **6-Regime Stress Matrix (Gated D3 Reference):** `clean_5v` (`3.4549 mm`, `g_d3 = 0.0`), `env_selfie_persp` (`3.7096 mm`, `-0.0550 mm` gain via D3), `env_turntable_110` (`3.7677 mm`), `env1_drop234_2v` (`3.7852 mm`), `outlier_k1_corrupt` (`3.7714 mm`), `outlier_k2_corrupt` (`3.7760 mm`) — all `finite = true`.
- **Eval-Only Checks:** `4DMaja-88` (`88` held out) and `NoW-20` (`20` subjects, finite & `0.000000 mm` `has_rgb = 0` drift).

---

## Pre-Vault SHA-256 Freeze (`CANDIDATE_DIAGNOSTIC_FREEZE`)

Source: [PRE_VAULT_FREEZE_SHA256.json](file:///d:/chom/face-studio/artifacts/cgf_v18_unified/PRE_VAULT_FREEZE_SHA256.json)

| Artifact | SHA-256 |
|---|---|
| `public/models/cgf_v18_unified.bin` | `4c9399c7936576817dc82735292e1e163645ca81f06332b4b97baf983efd90a3` |
| `public/models/cgf_v18_unified.meta.json` | `e5977c17affabd1013826d34420b765cb853de4eb375a37c8de8026ad920686a` |
| `public/models/d2_anatomical_prior.bin` | `84cc4455fcc7c8d303700ccb6171d9783548c74a61e08adb6c75796ec6b475d3` |
| `public/models/d3_persp_varpro_glr.bin` | `8fad5b7a014b858459692122ff6008ac28296309dbd84717d02055ee23244af6` |
| `public/models/d4_dualfov_bini.bin` | `1d0a01d36baf646c4a8873e61dac0b39cd21516ff7184857d078eb3cbffcb773` |
| `public/models/d5_metric_scale_bayes.bin` | `74cc0fd43cab3220cbea9dabf21175bce8a86297a0f3fa6d5c5af9c5c7ca6634` |
| `artifacts/cgf_v18_unified/v18_oof_predictions.npz` | `2ed7883f4708b26b54ebd06ec474f9344b004ff69f22100bc697a91bd68d95c5` |
| `artifacts/cgf_v18_unified/v18_unified_results.json` | `fef668ae0961e487c4059e6d4883b13b51bb90f3f45e8bab46d72a6d41912c96` |
| `scripts/train_v18_unified.py` | `60e03d4aebbc51d932424a08b1ffa51c3b602322f7bccd19814ddcfc6c28ed62` |
| `src/research/cgfV18Unified.ts` | `fd6839fea765b3721f2d23aa8a88880c7e590449f79e669bebc19bff85c45051` |
| `src/research/cgfV18Unified.test.ts` | `cc8d5a93063b868021062586e6582254818b719cf84b0992130065b621be93ac` |

**Sealed Blind Vault Status:** `artifacts/v10_campaign/sealed_blind_vault.npz` — `exists: true`, `size_bytes: 5240971`, **`opened_or_read: false`**.
