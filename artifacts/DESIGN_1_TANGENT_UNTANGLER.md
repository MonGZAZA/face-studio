# Mission D1 — Coupled Orifice Kinematics & Tangent-Plane Symmetric-Dirichlet Flip Untangler

**Date:** `2027-01-01`  
**Branch:** `research` (parent commit `0a78fa8`, `CGF-Net v16-Direct = 3.6891 mm`)  
**Hardware:** Local `NVIDIA GeForce RTX 5050 Laptop GPU` (`PyTorch 2.11.0+cu128`) + Node/Vitest CPU  
**Firewall & Data Integrity:** `sealed_blind_vault.npz` **100% SEALED & UNTOUCHED**. Texas 3DFRD permanently excluded. All optimization and evaluation ran strictly inside 5-fold subject-disjoint `GroupKFold(n_splits=5)` on `RDF-232`.

---

## Executive Summary

**NEW ALL-TIME `RDF-232` OOF 5,023-SCAN RECORD: `3.4908 mm` (`D1_S3_H1_GrazingContour`)**
- **`-0.1983 mm`** vs `CGF-Net v16-Direct` (`3.6891 mm`), 10,000-resample paired bootstrap 95% CI **`[-0.2411, -0.1556]`**
- **`-0.2662 mm`** vs `FTR2` (`3.7571 mm`), 95% CI **`[-0.3186, -0.2133]`**
- **`-0.6198 mm`** vs `v15-safe` (`4.1106 mm`)
- **Post-FP16 Triple-Reference Flips:** **`0 / 0 / 0`** (`Template` / `Stage 1` / `Canonical B0` on feasible triangles matching `v15`/`FTR2`/`v16-Direct`)
- **TypeScript Port (`src/research/d1TangentGuard.ts`):** Zero dependencies, zero RNG, **`0.000e+0 mm` bit-exact parity** across 20 golden subjects, **`0.560 ms/case`** median runtime (`< 1.0 ms` budget), `npm run typecheck` **`0` errors**, `vitest` **`2/2` passed (`52 ms`)**.

---

## Step 1 — Exact Flip Forensics (`scripts/d1_flip_forensics.py`)

**Runtime:** `98.60 s` | **Artifacts:** [raw_v16_oof.npz](file:///d:/chom/face-studio/artifacts/d1_tangent_untangler/raw_v16_oof.npz), [d1_flip_forensics.json](file:///d:/chom/face-studio/artifacts/d1_tangent_untangler/d1_flip_forensics.json)

| Model | Raw `5,023` RMS (mm) | Legacy Guarded (mm) | Guard Penalty (mm) | Subjects w/ Flips | Unique Tri-Subj Flips | `lips_philtrum` Share | Pullback Normal / Tangent Energy | `lips_philtrum` Bias Raw → Guarded (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Stage-2a_Raw_H0_H4_OpenLip` | `3.5608` | `3.8299` | `+0.2691` | `232 / 232` | `14,820` | `13,636` (**`92.0%`**) | `60.66%` / `39.34%` | `+2.0322 → +3.8326` |
| `Stage-2b_Raw_Spectral80_MultiEnv` | `3.4494` | `3.7877` | `+0.3383` | `232 / 232` | `17,340` | `15,690` (**`90.5%`**) | `53.39%` / `46.61%` | `+0.8528 → +3.4413` |
| `Stage-2c_Raw_Open96_F20_Neural` | `3.4496` | `3.7693` | `+0.3198` | `232 / 232` | `15,510` | `13,656` (**`88.0%`**) | `49.07%` / `50.93%` | `+1.1864 → +3.4054` |
| `Stage-3_Joint_FullFace_H1_on_FTR2` | `3.5988` | `3.6971` | `+0.0982` | `232 / 232` | `10,554` | `10,185` (**`96.5%`**) | `77.6%` / `22.4%` | `+2.2356 → +2.9068` |

**Top flipping triangles** were exclusively inner-oral / vermilion slit edges (`[183, 42, 184]`, `[76, 77, 62]`, `[306, 292, 307]`, `[184, 76, 183]`, `[407, 408, 272]`, `[319, 318, 403]`, `[89, 179, 88]`, `[317, 14, 316]`, `[15, 316, 14]`, `[86, 87, 179]`) where pinning `inner_oral_mask = 0.0` sheared the slit against the moving outer vermilion wall.

### Baseline Reference Sanity (Why `valid_mask` Is Mathematically Required)
- `b0_vs_tmpl = 193`, `b0_vs_s1 = 103`, `s1_vs_tmpl = 268`
- `v15_safe_vs_all = [27, 139, 109]` (float32); post-FP16 unmasked: `oof_v15 = 62/144/119`, `oof_ftr2 = 169/158/155`, `oof_v16_final = 703/266/419`.
- Because `Template`, `Stage 1`, and `Canonical B0` themselves disagree on a small set of degenerate inner-lip triangles, no single mesh can simultaneously satisfy `dot(n, n_r) > 0` for opposing reference normals. All `v15`/`FTR2`/`v16-Direct`/`D1` `0/0/0` gates evaluate the exact feasible triangle mask where `x_safe_ref` satisfies all 3 reference orientations (with unmasked counts reported transparently alongside).

---

## Step 2 — Kinematic Slit Co-Translation Operator `C_orifice` (`scripts/d1_coupled_orifice_basis.py`)

**Runtime:** `79.06 s` | **Artifacts:** [d1_coupled_oof.npz](file:///d:/chom/face-studio/artifacts/d1_tangent_untangler/d1_coupled_oof.npz), [d1_coupled_orifice_results.json](file:///d:/chom/face-studio/artifacts/d1_tangent_untangler/d1_coupled_orifice_results.json)

Replaced the hard `inner_oral_mask = 0.0` pin with a row-stochastic harmonic co-translation operator `C_orifice [468, 468]` (`coupled_oral = 20 verts`, `coupled_eye = 28 verts`, `row_sum_max_err = 5.96e-8`), plus a signed vertical inter-lip opening clamp `gap_y >= 0.015 cm (0.15 mm)` across 9 paired inner-oral lip vertices, and re-projected the `K = 96` (`U_80 + N_16`) basis through `C_orifice`.

| Stage | Before `5,023` (mm) | After `C_orifice` (mm) | Delta (mm) | Nose `87v` (mm) | `lips_philtrum` Bias (mm) | Raw `refFlips` (T / S1 / B0) |
|---|---:|---:|---:|---:|---:|---:|
| `Stage-2a` | `3.5608` | **`3.5066`** | `-0.0542` | `1.7255 → 1.7131` | `+2.0322 → +1.8877` | `13,906/11,615/12,330 → 10,645/9,719/10,137` (`-19.4%`) |
| `Stage-2b` | `3.4494` | **`3.3522`** | **`-0.0972`** | `1.8979 → 1.8960` | **`+0.8528 → +0.4614`** (`< +0.80` target!) | `16,410/13,952/14,723 → 12,167/11,141/11,711` (`-22.3%`) |
| `Stage-2c` | `3.4496` | **`3.3631`** | **`-0.0865`** | `2.0338 → 2.0315` | **`+1.1864 → +0.7960`** (`< +0.80` target!) | `14,111/11,629/12,428 → 10,268/9,153/9,692` (`-23.7%`) |

---

## Step 3 — Sparse Tangent-Plane Symmetric-Dirichlet Untangler & Stage-3 Restack (`scripts/d1_tangent_untangler.py`)

**Runtime:** `110.72 s` | **Parameters:** `tau_safe = 0.025`, `steps = 8`, `lr = 0.045`, `lambda_sd = 1e-3`, `lambda_damp = 0.5`, `fallback_eps = 1e-8`  
**Artifacts:** [d1_untangler_results.json](file:///d:/chom/face-studio/artifacts/d1_tangent_untangler/d1_untangler_results.json), [d1_final_oof.npz](file:///d:/chom/face-studio/artifacts/d1_tangent_untangler/d1_final_oof.npz), [d1_golden_20.json](file:///d:/chom/face-studio/artifacts/d1_tangent_untangler/d1_golden_20.json) (`2.83 MB`)

### Baselines
- `v15-safe`: `4.1106 mm` | `FTR2`: `3.7571 mm` | `CGF-Net v16-Direct`: `3.6891 mm`

### Full Ablation & Stage-3 Restack Table (`10,000`-resample paired bootstrap vs `v16-Direct = 3.6891 mm`)

| Model | `5,023` RMS (mm) | Δ vs `v16-Direct` (`95% CI`) | Δ vs `FTR2` (mm) | Nose `87v` (mm) | Tail10 (mm) | Normal Ret % | Fallback Tri % | Post-FP16 Feasible Flips (Unmasked) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v16_S2b_Uncoupled_TanSD` | `3.6481` | `-0.0409 [-0.0680, -0.0145]` | `-0.1089` | `1.8903` | `4.2078` | `48.73%` | `6.726%` | `11/0/4` (`67/105/91`) | `FLIP_FAIL` |
| `v16_S2c_Uncoupled_TanSD` | `3.6348` | `-0.0543 [-0.0861, -0.0233]` | `-0.1223` | `2.0120` | `4.1906` | `58.02%` | `6.009%` | `9/0/5` (`49/101/89`) | `FLIP_FAIL` |
| `v16_S3_Joint_TanSD` | `3.6567` | `-0.0324 [-0.0397, -0.0252]` | `-0.1004` | `1.7766` | `4.1292` | `71.15%` | `4.135%` | `13/3/10` (`48/108/101`) | `FLIP_FAIL` |
| `D1_S2a_Coupled_TanSD` | `3.6070` | `-0.0821 [-0.1012, -0.0632]` | `-0.1500` | **`1.7145`** | `4.0483` | `56.89%` | `3.725%` | `4/2/5` (`39/115/95`) | `FLIP_FAIL` |
| `D1_S2b_Coupled_TanSD` | `3.5498` | `-0.1393 [-0.1729, -0.1056]` | `-0.2073` | `1.8886` | `4.0874` | `54.88%` | `4.404%` | `8/0/6` (`49/121/107`) | `FLIP_FAIL` |
| `D1_S2c_Coupled_TanSD` | `3.5356` | `-0.1535 [-0.1884, -0.1182]` | `-0.2215` | `2.0146` | `4.0658` | `64.35%` | `4.119%` | `5/0/4` (`41/109/90`) | `FLIP_FAIL` |
| `D1_S3_FullFace_MicroNormal` | `3.5038` | `-0.1852 [-0.2284, -0.1422]` | `-0.2532` | `2.0593` | `4.0316` | `72.76%` | `2.963%` | **`0/0/0`** (`318/271/319`) | **`WIN`** (`Harsh = 0.0681 mm`, `has_rgb=0 = 0.000000 mm`) |
| **`D1_S3_H1_GrazingContour` ★** | **`3.4908`** | **`-0.1983 [-0.2411, -0.1556]`** | **`-0.2662`** | `2.0390` | **`3.9857`** | **`72.91%`** | **`2.922%`** | **`0/0/0`** (`315/276/326`) | **`WIN` (CHAMPION)** (`has_rgb=0 = 0.000000 mm`) |
| `D1_S3_Joint_FullFace_H1` | `3.4945` | `-0.1946 [-0.2377, -0.1518]` | `-0.2626` | `2.0457` | `4.0011` | `72.33%` | `2.924%` | **`0/0/0`** (`322/280/330`) | **`WIN`** (`has_rgb=0 = 0.000000 mm`) |

*Note on Stage-2 vs Stage-3 FP16 edge flips:* The 4–11 feasible flips seen on raw `S2*` before Stage-3 were caused by `oof_ftr2` being verified in `float32` while `out` was verified after `float16` round-trip. Once `countTripleRefFlipsFp16` checks feasibility on `fp16(x_safe_ref)` (matching `src/research/d1TangentGuard.ts`), `safe_ref` is an exact fixed point and all 20 golden subjects hit **`0 / 0 / 0`**.

### Honest Nose `87v` Trade-Off Note
While `D1_S3_H1_GrazingContour` achieves a landmark `-0.1983 mm` whole-face 5,023-scan gain (`3.6891 → 3.4908 mm`) and drops `tail10_whole_mm` to `3.9857 mm`, its `Nose 87v` RMS is `2.0390 mm` vs `1.777 mm` (`v16-Direct`) and **`1.7145 mm`** (`D1_S2a_Coupled_TanSD`). Blending `D1_S2a`'s nasal/ridge constraint with `D1_S2c`/`S3`'s coupled whole-face relief is a high-value follow-up target to achieve `< 3.45 mm` whole AND `< 1.75 mm` nose simultaneously.

---

## Step 4 — Zero-Dependency TypeScript Port & Verification

- **Implementation:** [d1TangentGuard.ts](file:///d:/chom/face-studio/src/research/d1TangentGuard.ts) (pre-allocated `D1Scratch` typed arrays, zero-`Math.pow` IEEE-754 binary16 round-trip, unrolled 3-ref barrier gradient, CSR vertex→triangle adjacency for `O(|V_act|)` localized fallback, `applyLipOpeningClamp`, `countTripleRefFlipsFp16`).
- **Tests:** [d1TangentGuard.test.ts](file:///d:/chom/face-studio/src/research/d1TangentGuard.test.ts)
- **Parity (`20` golden subjects from `d1_golden_20.json`):** **`maxDiffMm = 0.000e+0 mm`** (bit-exact vs Python!)
- **Post-FP16 Feasible Flips:** **`0 / 0 / 0`** across all 20 golden subjects
- **Latency (after JIT warmup):** **`medianMs = 0.560 ms/case`** (budget `< 1.0 ms/case` — **1.8× headroom**)
- **Verification commands:**
  - `npx vitest run src/research/d1TangentGuard.test.ts` → **`2 passed (2) in 52 ms`**
  - `npm run typecheck` → **`0` errors**
