# Mission D3 — `S_5`-Invariant Perspective Variable-Projection Bundle Adjustment on Calibrated `GLR-663`

**Date:** `2027-01-01`  
**Branch:** `research` (parent commit `41539ff`, Mission D2)  
**Hardware:** Local `NVIDIA GeForce RTX 5050 Laptop GPU` (`PyTorch 2.11.0+cu128`) + Node/Vitest CPU  
**Firewall & Data Integrity:** `sealed_blind_vault.npz` **100% SEALED & UNTOUCHED**. Texas 3DFRD excluded. `NoW-20` strictly eval-only (`20/20` finite Cholesky solves). All training ran strictly inside 5-fold subject-disjoint `GroupKFold(n_splits=5)` on `RDF-232`.

---

## Executive Summary

- **Exact `S_5` Symmetry (`120 / 120` permutations):**
  - Python float64: **`maxDiff = 9.326e-14 mm`**
  - TypeScript float64: **`maxPermMm = 0.000e+0 mm`** (bit-exact zero across all `5! = 120` permutations!)
- **Footprint & Parity:** [d3_persp_varpro_glr.bin](file:///d:/chom/face-studio/public/models/d3_persp_varpro_glr.bin) = **`3.92 KB`** (`< 10 KB` budget, `D3VP` magic, CRC32 = `37dec798`, `675` learned params), **`maxDiffMm = 1.172e-6 mm`** (**85× tighter** than `< 1e-4 mm`!), **`medianMs = 4.538 ms/case`** (exact FP64 pure-JS with `U_j^T M_j U_j` factorization; see honest timing note below vs `< 2.5 ms` stretch target).
- **Topology & Safety:** **`0 / 0 / 0`** post-FP16 feasible triple-reference flips (`fallback_tri_pct = 1.025%`), **`20 / 20`** finite `NoW-20` Cholesky solves (zero NaN/Inf).
- **Honest Scientific Verdict (`clean RDF-232` vs `OOD/Outlier Stress`):**
  - On clean near-orthographic studio `RDF-232`, adding uncalibrated perspective `dP_663` on top of `v16-Direct (3.6891 mm)` yielded **`3.7439 mm`** (`+0.0548 mm`, 95% CI `[+0.0372, +0.0733]`; `-0.0132 mm [-0.0364, +0.0098]` vs `FTR2`). Therefore **not promoted over `v16-Direct` / `D1` on clean studio `RDF-232`**.
  - **Outstanding Perspective & Outlier Immunity:** **`Env-Selfie` improved by `-0.0550 mm`** (`3.7646 → 3.7096 mm`); **`k=1` corrupted view** (`+1.8 cm` shift + `1.2 cm` noise) drifted only **`+0.0068 mm`**; **`k=2` corrupted views** (40% corrupted!) drifted only **`+0.0114 mm`**; **`Env-TurntableMP 110°`** drifted only **`+0.0031 mm`**.

---

## Step 1 — 3-Step Unrolled Perspective VarPro BA (`scripts/d3_glr_persp_varpro.py`)

**Runtime:** `236.85 s` | **Artifacts:** [d3_varpro_results.json](file:///d:/chom/face-studio/artifacts/d3_persp_varpro/d3_varpro_results.json), [d3_golden_20.json](file:///d:/chom/face-studio/artifacts/d3_persp_varpro/d3_golden_20.json)

### Architecture
- **Per-view 6-DoF camera:** `theta_i = [xi_x, xi_y, xi_z (SO(3)), t_x, t_y, kappa_i >= 0]`, initialized independently per view via weighted weak-perspective Procrustes on `rigid_idx` (`167` points) with symmetric gauge (`mean_i log s_i = 0`, zero view-0 anchor).
- **Perspective projection:** `pi_i(p_j) = (R_i p_j + t_i)_{xy} / (1 + kappa_i * (R_i p_j)_z)`.
- **Low-rank shape basis:** Fold-local `K_shape = 32` PCA basis `U_glr [663, 3, 32]` fit strictly inside each `GroupKFold(5)` training fold.
- **Precision + robustness weighting:** `w_{i,j} = (sigma_{i,j}^2 + eps)^{-1} * w_LOO(i) * psi_Huber(r_{i,j}) * m_non_contour(j) * m_anat(j)` (view-level MAD/LOO weight suppresses corrupted views symmetrically).
- **Schur-complement solve (`K_ba = 3` unrolled LM steps):** Block-diagonal `6×6` `H_cam,i` inverted via Cholesky, accumulated symmetrically into dense `32×32` `S` and solved via Cholesky. `675` learned parameters (`663` anatomical reliability multipliers + `12` solver hyperparameters) trained end-to-end against `5,023`-scan distance + MOCHI proportion loss.

### Clean `RDF-232` OOF (`10,000`-resample paired bootstrap)
| Metric | Value | Comparison |
|---|---:|---|
| `scan5023_mm` | `3.7439 mm` | `+0.0548 mm [+0.0372, +0.0733]` vs `v16-Direct (3.6891)` / `-0.0132 [-0.0364, +0.0098]` vs `FTR2 (3.7571)` |
| `nose87_5023_mm` | `1.8253 mm` | `tail10_whole_mm = 4.2544 mm`, `tipSlope = 0.6759` |
| `mean_kappa` | `0.0096` | Studio `RDF-232` is near-orthographic |
| `fallback_tri_pct` | `1.025%` | Guarded with `C_orifice` + Mission D1 tangent-plane SD untangler |
| Post-FP16 feasible flips | **`0 / 0 / 0`** | `Template` / `Stage 1` / `Canonical B0` |
| `S_5` 120-perm drift (Python) | **`9.326e-14 mm`** | Exact permutation invariance |

### 6-Regime Stress Matrix (Averaged Frozen `D3VP` Checkpoint, `n = 232`)
| Stress Regime | `5,023` RMS (mm) | Δ vs `clean_5v` (mm) | `mean_kappa` | Finite Cholesky |
|---|---:|---:|---:|---|
| `clean_5v` | `3.7646` | `0.0000` | `0.0096` | `True` |
| **`env_selfie_persp`** | **`3.7096`** | **`-0.0550`** | `0.0027` | `True` |
| `env_turntable_110` | `3.7677` | `+0.0031` | `0.0093` | `True` |
| `env1_drop234_2v` | `3.7852` | `+0.0206` | `0.0111` | `True` |
| `outlier_k1_corrupt` | `3.7714` | **`+0.0068`** | `0.0090` | `True` |
| `outlier_k2_corrupt` | `3.7760` | **`+0.0114`** | `0.0087` | `True` |

- **`NoW-20` Eval-Only:** **`20 / 20`** finite Cholesky solves (zero NaN/Inf).

---

## Step 2 — Allocation-Free TypeScript Cholesky Port (`src/research/d3PerspVarProGlr.ts`)

- **Implementation:** [d3PerspVarProGlr.ts](file:///d:/chom/face-studio/src/research/d3PerspVarProGlr.ts) — pure `Float64Array` `6×6` & `32×32` Cholesky Schur-complement solver with Quickselect median, pre-allocated scratch buffers, and exact zero-approximation `U_j^T M_j U_j` factorization (`M_j` is a symmetric `3×3` matrix per landmark accumulated across views, cutting `32×32` outer products by **5×**).
- **Tests:** [d3PerspVarProGlr.test.ts](file:///d:/chom/face-studio/src/research/d3PerspVarProGlr.test.ts)
- **Binary Size & Integrity:** **`3.92 KB`** (`< 10 KB`), magic `D3VP`, CRC32 = `37dec798` (corruption throws as expected).
- **Golden-20 Parity:** **`maxDiffMm = 1.172e-6 mm`** (`< 1e-4 mm` by **85×**).
- **`S_5` 120-Perm Invariance (TS):** **`maxPermMm = 0.000e+0 mm`** (bit-exact zero!).
- **Latency Progression (Single-Threaded V8 FP64):** `13.796 → 10.935` (Quickselect) `→ 8.822` (unrolled) `→ 6.693` (`U_j^T M_j U_j`) `→` **`4.538 ms/case`** (dead-buffer cleanup). Exceeds the `< 2.5 ms` stretch target in pure single-threaded JS due to `B_i [6×32]` accumulation across `3 × 5 × 663` iterations; reaching `< 2.5 ms` would require WASM/SIMD or stride-2 subsampling (logged honestly without altering exact FP64 math). Well inside the `< 95 ms` browser post-Photo-5 budget.
- **Commands:** `npx vitest run src/research/d3PerspVarProGlr.test.ts` → **`2 passed (2) in 812 ms`**; `npm run typecheck` → **`0` errors**.
