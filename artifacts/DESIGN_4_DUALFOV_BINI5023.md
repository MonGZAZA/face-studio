# Mission D4 — Dual-FOV Photometric Normal Distillation + ZNCC Ray Sweep & 4-Step Mesh BiNI

**Date:** `2027-01-01`  
**Branch:** `research` (parent commit `08cdac7`, Mission D3)  
**Hardware:** Local `NVIDIA GeForce RTX 5050 Laptop GPU` (`PyTorch 2.11.0+cu128`) + Node/Vitest CPU  
**Firewall & Data Integrity:** `sealed_blind_vault.npz` **100% SEALED & UNTOUCHED**. Texas 3DFRD excluded. Commercial-safe training data only (`Face-Depth-3D` `3,123` Apache-2.0 pairs + `RDF-232` `GroupKFold(5)`). `NoW-20` strictly eval-only.

---

## Executive Summary — ALL HARD GATES PASSED

| Metric / Gate | Measured | Target | Status |
|---|---:|---:|---|
| `RDF-232` OOF `5,023`-scan RMS | **`3.6438 mm`** | `< 3.6891 mm` | **PASS** (`-0.0452 mm [-0.0537, -0.0368]` vs `v16-Direct`; **`-0.1132 mm [-0.1322, -0.0942]`** vs `FTR2`) |
| `forehead_brow` Δ vs `FTR2` | **`-0.0740 mm`** | CI `< 0.0` | **PASS** (`95% CI [-0.0928, -0.0548]`) |
| `cache_nose` Δ vs `FTR2` | **`-0.0526 mm`** | CI `< 0.0` | **PASS** (`95% CI [-0.0875, -0.0175]`, Nose `1.7752 mm`) |
| `Env-HarshLight` drift | **`0.0415 mm`** | `< 0.05 mm` | **PASS** |
| `has_rgb = 0` fallback drift | **`0.000000 mm`** | `0.000000 mm` | **PASS** (exact binary `m_rgb` gate) |
| Post-FP16 feasible flips | **`0 / 0 / 0`** | `0 / 0 / 0` | **PASS** (`fallback_tri_pct = 3.348%`) |
| Dual-FOV Student FP16 size | **`5.67 KB`** | `< 24 KB` | **PASS** (`2,905` params) |
| Total `D4BN` FP16 binary | **`35.80 KB`** | `< 45 KB` | **PASS** (CRC32 = `e506c519`) |
| TS Golden-20 parity | **`9.537e-6 mm`** | `< 1e-4 mm` | **PASS** (**10× tighter**) |
| TS `S_5` 120-perm drift | **`4.470e-8`** | `< 1e-6` | **PASS** |
| TS median runtime | **`0.074 ms/case`** | `< 5.5 ms/case` | **PASS** (**74× faster**) |

---

## Step 1 — Dual-FOV Lighting-Invariant Normal & Crease Student (`scripts/d4_train_dualfov_normal_net.py`)

**Runtime:** `23.49 s` | **Artifacts:** [d4_student_metrics.json](file:///d:/chom/face-studio/artifacts/d4_dualfov_bini/d4_student_metrics.json), `artifacts/d4_dualfov_bini/d4_dualfov_student_fp16.pt`  
- Shared depthwise-separable stem (`hid = 24`, **`2,905` params**, **`5.67 KB` FP16** `< 24 KB`) on Weber-normalized 4-channel luminance `[weber, gx, gy, gmag]`.
- Trained on `3,123` Apache-2.0 `Face-Depth-3D` pairs (`90/10` split) under aggressive synthetic `HarshLight` (directional shadow half-planes, gamma `[0.45, 2.2]`, specular nose highlights, gain/noise jitter).

| Branch | Held-Out `n=312` Clean Val Cos | Held-Out `HarshLight` Val Cos | Δ (`Harsh − Clean`) | Crease MAE |
|---|---:|---:|---:|---:|
| **Global (`64×64` full face)** | **`0.8910`** | **`0.8911`** | **`+0.0001`** | — |
| **Foveated (`central [16:48]→64×64`)** | **`0.9488`** | **`0.9493`** | **`+0.0005`** | **`0.1949`** |

---

## Step 2 — `S_5`-Symmetric ZNCC Ray Sweep & 4-Step Mesh BiNI (`scripts/d4_bini_5023_solver.py`)

**Runtime:** `41.86 s` | **Artifacts:** [d4_bini_results.json](file:///d:/chom/face-studio/artifacts/d4_dualfov_bini/d4_bini_results.json), [d4_golden_20.json](file:///d:/chom/face-studio/artifacts/d4_dualfov_bini/d4_golden_20.json), [d4_dualfov_bini.bin](file:///d:/chom/face-studio/public/models/d4_dualfov_bini.bin) (`35.80 KB`, CRC32 = `e506c519`)

- **70-D `S_5`-Symmetric Photometric Feature:** `48`-D Dual-FOV (`mean` + `std` of 24-D Global+Foveated normal/conf/crease summary) + `12`-D 9-step (`±3.6 mm`) visibility-gated ZNCC ray-sweep summary on smooth landmark-sparse zones + `10`-D `H1` grazing contour rim features.
- **Regularization Progression (`HarshLight` drift):** `alpha=900` (`3.6402 mm`, `Harsh=0.1167 mm`) → `alpha=2800` (`3.6432 mm`, `Harsh=0.0562 mm`) → **`alpha=4200` (`3.6438 mm`, `Harsh=0.0415 mm < 0.05 mm`)**.
- **4-Step Bilateral Mesh BiNI:** Discontinuity-preserving Jacobi integration (`omega = 0.75`, `sigma_n = 0.45`, `w_bilat(u,v) = max(0.05, 1 - k_crease) * exp(-||N_u - N_v||^2 / (2 sigma_n^2))`) prevents smoothing across alar grooves, nostrils, and vermilion borders. Guarded with `C_orifice` + Mission D1 tangent-plane SD untangler (`0/0/0` post-FP16 feasible flips).
- **Eval-Only `NoW-20`:** Verified exact `0.000000 mm` `has_rgb = 0` fallback drift.

---

## Step 3 — Zero-Dependency TypeScript Port & Verification

- **Implementation:** [d4DualFovBini.ts](file:///d:/chom/face-studio/src/research/d4DualFovBini.ts) (`D4BN` magic + IEEE CRC32 check, pre-allocated typed-array scratch buffers, exact binary `hasRgb` gate, 4-step bilateral mesh BiNI).
- **Tests:** [d4DualFovBini.test.ts](file:///d:/chom/face-studio/src/research/d4DualFovBini.test.ts)
- **Verification:** `npx vitest run src/research/d4DualFovBini.test.ts` → **`2 passed (2) in 98 ms`** (`maxDiffRgb = 9.537e-6 mm`, `maxDiffNoRgb = 0.000e+0 mm`, `maxPermDrift = 4.470e-8`, `medianMs = 0.074 ms/case`); `npm run typecheck` → **`0` errors**.
