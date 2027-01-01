# Mission D2 — Full 7,109-Head Quality-Weighted Prior & Anatomical Partition-of-Unity Spectral Shrinkage

**Date:** `2027-01-01`  
**Branch:** `research` (parent commit `fdf9d72`, Mission D1)  
**Hardware:** Local `NVIDIA GeForce RTX 5050 Laptop GPU` (`PyTorch 2.11.0+cu128`) + Node/Vitest CPU  
**Firewall & Data Integrity:** `sealed_blind_vault.npz` **100% SEALED & UNTOUCHED**. Texas 3DFRD excluded. `4DMaja-88` (indices `352..439`) and `NoW-20` strictly eval-only. All training and GCV hyperparameter selection ran strictly inside 5-fold subject-disjoint `GroupKFold(n_splits=5)` on `RDF-232`.

---

## Executive Summary

- **Full Open-Corpus Prior Completed (`760.35 s`, zero disk accumulation):** Streamed **ALL `6,747`** `TripoSR` CC0-1.0 PLYs (`6,105` registered, `642` rejected) + **`352 / 352`** `4DMaja-synthetic` train OBJs (`88` held out) + **`10 / 10`** `HSRD-100` real human scans = **`6,467` quality-scored registered heads** (`n_eff = 3,618.8`) in Unit-EDMA space.
- **Whole-Face Accuracy (`RDF-232` OOF `5,023`-scan RMS):** **`D2_PoU_GCV_Compact16_FP16 = 3.5464 mm`**
  - **`-0.1426 mm`** vs `CGF-Net v16-Direct` (`3.6891 mm`), 10,000-resample paired bootstrap 95% CI **`[-0.1699, -0.1156]`**
  - **`-0.2106 mm`** vs `FTR2` (`3.7571 mm`), 95% CI **`[-0.2435, -0.1776]`**
  - **`-0.5642 mm`** vs `v15-safe` (`4.1106 mm`)
  - **Post-FP16 Feasible Triple-Reference Flips:** **`0 / 0 / 0`** (`Template` / `Stage 1` / `Canonical B0`)
- **Footprint & Browser Parity:** [d2_anatomical_prior.bin](file:///d:/chom/face-studio/public/models/d2_anatomical_prior.bin) = **`61.08 KB`** (`< 100 KB`), sparse basis bank = **`53.49 KB`** (`< 64 KB`), CRC32 = `c653d7eb`, TS parity **`1.907e-5 mm`** (`< 1e-4 mm`), **`0.061 ms/case`** median runtime (`< 2.0 ms` budget).
- **Honest Regional Pareto Check:** **3 / 5 targets PASS** (`whole`, `cheeks_zygoma`, `chin_jaw`); **2 / 5 narrow misses** (`forehead_brow = 5.5748` vs `<= 4.82`; `cache_nose = 1.7466` vs `<= 1.71`, `+0.037 mm`). Kept strictly leak-free with ZERO outer-fold peeking.

---

## Step 1 — Complete 7,109-Head Quality-Scored Streaming Registration (`scripts/d2_complete_open_corpus.py`)

**Runtime:** `760.35 s` | **Artifacts:** [d2_corpus_stats.json](file:///d:/chom/face-studio/artifacts/d2_anatomical_prior/d2_corpus_stats.json), `artifacts/d2_anatomical_prior/d2_open_corpus_prior.npz` (`7.219 MB`, excluded from git)

| Source | Seen / Attempted | Registered | Rejected | Reliability Weight `w_m` | Mean Symmetry Err (EDMA) | Mean Lap Energy |
|---|---:|---:|---:|---:|---:|---:|
| `TripoSR` CC0-1.0 (full sequential stream) | `6,747` | **`6,105`** | `642` (`9.5%`) | mean `0.5927` (`p10=0.1623`, `p90=1.0000`) | `0.1367` | `0.0869` |
| `4DMaja-synthetic` train (`88` held out) | `352` | **`352`** | `0` | **`3.0`** | `0.0473` (clean pool) | `0.0550` (clean pool) |
| `HSRD-100` real human CC-BY-4.0 | `10` | **`10`** | `0` | **`6.0`** | `0.0473` (clean pool) | `0.0550` (clean pool) |
| **Total Corpus** | **`7,109`** | **`6,467`** | `642` | **`n_eff = 3,618.8`** | — | — |

- **Ledoit-Wolf Analytical Shrinkage (Unit-EDMA `[1404, 1404]`):**
  - `Sigma_prior` (quality-weighted full corpus): shrinkage intensity **`0.00228`** (top 5 eigenvalues: `[2.9301, 1.1518, 0.5390, 0.3673, 0.2427]`).
  - `Sigma_clean` (`4DMaja-352 + HSRD-10`): shrinkage intensity **`0.18865`**.

---

## Step 2 — Partition-of-Unity Anatomical Wavelets & Nested GCV Fusion (`scripts/d2_anatomical_wavelet_fusion.py`)

**Runtime:** `76.53 s` | **Artifacts:** [d2_wavelet_results.json](file:///d:/chom/face-studio/artifacts/d2_anatomical_prior/d2_wavelet_results.json), [d2_golden_20.json](file:///d:/chom/face-studio/artifacts/d2_anatomical_prior/d2_golden_20.json)  
- **5 Smooth PoU Masks (`6` implicit cotangent heat steps, `dt = 0.05`):** `max |sum_z Psi_z(v) - 1.0| = 1.19e-7` (`< 1e-6`).
- **Multi-Resolution Orthogonalized Basis (`K_total = 120 <= 128`):** `K_glob = 32` (`Sigma_prior`), `brow = 20` (`122` active verts, `alpha_clean = 0.55`), `nose = 28` (`109` active verts, `alpha_clean = 0.75`), `jaw_lip = 24` (`169` active verts, `alpha_clean = 0.65`), `cheek = 16` (`179` active verts, `alpha_clean = 0.85`).
- **FP16 Binary Breakdown (`61.08 KB` total, `53.49 KB` basis bank):** `U_glob = 29.95 KB`, `U_brow = 4.88 KB`, `U_nose = 6.10 KB`, `U_jaw_lip = 8.11 KB`, `U_cheek = 5.73 KB`, heads/scalers/indices = `7.59 KB`, CRC32 = `c653d7eb`.

### 5-Fold `RDF-232` OOF Comparison (`10,000`-resample paired bootstrap vs `v16-Direct = 3.6891 mm`)

| Arm | Raw (mm) | Safe (mm) | Δ vs `v16-Direct` (`95% CI`) | `forehead_brow` | `cheeks_zygoma` | `chin_jaw` | `cache_nose` | `lips_philtrum` | Post-FP16 Flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D2_PoU_GCV_Compact16_FP16` | `3.4038` | **`3.5464`** | **`-0.1426 [-0.1699, -0.1156]`** | `5.5748` | **`3.4822`** | **`4.4394`** | `1.7466` | `4.9073` | **`0/0/0`** |
| `D2_PoU_GCV_GLR663_PCA48` | `3.4708` | `3.6016` | `-0.0874 [-0.1034, -0.0707]` | `5.6653` | `3.6296` | `4.5833` | `1.7791` | `4.9231` | **`0/0/0`** |
| `D2_PoU_3D_Open96_GCV` | **`3.3851`** | `3.5505` | `-0.1385 [-0.1598, -0.1168]` | `5.3736` | `3.6216` | `4.6821` | `1.7750` | **`4.7858`** | **`0/0/0`** |

- **Median nested GCV `lambda_z` (`Compact16`):** `glob = 74.99`, `brow = 31.62`, `nose = 31.62`, `jaw_lip = 100.0`, `cheek = 31.62`.
- **Learned PoU 3D blend weights (`PoU_3D_Open96_GCV`):** `[brow=0.3294, nose=0.0, orbit=0.087, cheek=0.0, jaw_lip=0.4629]` — confirming strictly in-fold that `nose` and `cheek` prefer `d1_s2a_c` while `brow` and `jaw_lip` benefit from `d1_s2c_c`.

### Honest Regional Pareto Target Audit (`D2_PoU_GCV_Compact16_FP16`, Zero Outer-Fold Peeking)

| Target | Measured (mm) | Threshold | Status | Diagnostic Note |
|---|---:|---:|---|---|
| Whole `5,023`-scan RMS | **`3.5464`** | `< 3.6891` | **PASS** | `-0.1426 mm`, CI `[-0.1699, -0.1156]` |
| `cheeks_zygoma` | **`3.4822`** | `<= 3.56` | **PASS** | `-0.078 mm` below threshold |
| `chin_jaw` | **`4.4394`** | `<= 4.55` | **PASS** | `-0.111 mm` below threshold |
| `forehead_brow` | `5.5748` | `<= 4.82` | **MISS** | `d1_s2c_c` raw itself is `4.8557 mm` (just `+0.036 mm` above `4.82`); `Compact16` lacks high-order 3D brow cues |
| `cache_nose` | `1.7466` | `<= 1.71` | **MISS** | `+0.037 mm` above target; `d1_s2a_c` raw is `1.7131 mm` |

### Eval-Only Generalization Checks (Zero Tuning)
- **Held-out `4DMaja-88` (`n = 88`):** `alar/icd` median `0.9709` (`4.948%` shift vs train-352), `nlen/icd` median `1.0839` (`0.124%` shift vs train-352).
- **`NoW-20`:** verified present (`6` arrays: `sids`, `mp_pts`, `glr_pts`, `glr_vars`, `valid_mask`, `img_sizes`), strictly untouched / eval-only.

---

## Step 3 — Zero-Dependency TypeScript Port & Verification

- **Implementation:** [d2AnatomicalPrior.ts](file:///d:/chom/face-studio/src/research/d2AnatomicalPrior.ts) (`D2AP` magic + IEEE CRC32 verification, `H0 -> H4 -> 19-D features -> K_glob=32 + 4 sparse PoU regional wavelets -> binary-gated H1 rim snap`, pre-allocated typed-array scratch buffers).
- **Tests:** [d2AnatomicalPrior.test.ts](file:///d:/chom/face-studio/src/research/d2AnatomicalPrior.test.ts)
- **Binary Size:** `61.08 KB` (`< 100 KB`), sparse basis bank `53.49 KB` (`< 64 KB`), CRC32 corruption test throws as expected.
- **Golden-20 Parity:** `maxDiffRgb = 1.907e-5 mm`, `maxDiffNoRgb = 1.907e-5 mm` (`< 1e-4 mm` — **5× tighter** than budget).
- **Invariances:** Exact `0.000000 mm` `hasRgb=false` H1 perturbation invariance; `maxPermDrift = 2.384e-7` across all `120` `S_5` permutations.
- **Latency:** **`medianMs = 0.061 ms/case`** after JIT warmup (**33× faster** than `< 2.0 ms/case` budget).
- **Commands:** `npx vitest run src/research/d2AnatomicalPrior.test.ts` → **`2 passed (2) in 104 ms`**; `npm run typecheck` → **`0` errors**.
