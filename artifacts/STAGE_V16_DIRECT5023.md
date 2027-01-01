# `CGF-Net v16-Direct` — Full Campaign Report (`3.6891 mm` OOF, `1.777 mm` Nose, `24.51 KB` FP16)

- **Date:** 2027-01-01
- **Branch:** `research` (starting from `d001558`, `FTR2 = 3.7571 mm`)
- **Compute:** 100% Local Windows + NVIDIA GeForce RTX 5050 Laptop GPU (`PyTorch 2.11.0+cu128`, peak VRAM `124.72 MB`)
- **License & Vault Firewall:**
  - `sealed_blind_vault.npz`: **100% SEALED & UNTOUCHED**
  - `now_benchmark` (`NoW-20`): **STRICT EVAL-ONLY** (Stage 4)
  - Texas 3DFRD: **permanently excluded**
  - Training pool: commercial-safe ONLY (`TripoSR CC0-1.0`, `4DMaja-synthetic` train-352, `HSRD-100 CC-BY-4.0`, `Face-Depth-3D Apache-2.0`, 5-fold `RDF-232`).

---

## Executive Headline

| Milestone | `5,023`-Scan RMS (mm) | `Δ` vs `v15` (`4.1106`) | `Δ` vs `FTR2` (`3.7571`) (`10k` CI) | Nose `87v` | Flips | Browser FP16 |
|---|---:|---:|---:|---:|---:|---:|
| `CGF-v15-safe` (start) | `4.1106` | `0.0000` | — | `1.848 mm` | `0/0/0` | `346.2 KB` |
| `H0_Control_TrainMeanBias` | `3.8584` | `-0.2521` | — | `1.759 mm` | `0/0/0` | `0.91 KB` |
| `FTR2` (`H0 + 4DMaja + H4`) | `3.7571` | `-0.3535` | *(control)* | `1.828 mm` | `0/0/0` | `1.10 KB` |
| `v16 Stage-2c` (`Open96`, raw unguarded) | **`3.4496`** | **`-0.6610`** | *(raw)* | — | — | — |
| `v16 Stage-2a` (`H0+H4+OpenLip`, guarded) | `3.8299` | `-0.2807` | `+0.0728` | **`1.717 mm`** ★ | `0/0/0` | — |
| `v16 Stage-3 FullFace MicroNormal` | **`3.6954`** | **`-0.4152`** | **`-0.0617 [-0.0780, -0.0450]`** | `1.782 mm` | `0/0/0` | `13.4 KB` |
| **`CGF-Net v16-Direct` (`FTR2 + H1`, `V16D`)** | **`3.6891`** ★ | **`-0.4215`** ★ | **`-0.0680 [-0.0841, -0.0515]`** ★ | **`1.777 mm`** | **`0/0/0`** | **`24.51 KB`** |

---

## Stage 1 — Single-Pass Streaming Extraction & 2,362-Head Open Prior (`scripts/build_open_5023_prior.py`, `325.39 s`)

Replaced random-access `bsdtar` seeks with a **single sequential producer-consumer stream** on `triposr_6748_heads_cc0` (`7.08 GB` solid `.7z`, deleting each PLY immediately on RTX 5050 registration — peak disk overhead `< 1.5 GB`):
- **`TripoSR` CC0-1.0:** `2,215` streamed → **`2,000` registered**, `215` rejected (`mean_proj_rms = 1.7796 cm`, `207.81 s`)
- **`4DMaja-synthetic` train-352 (`88` held out):** **`352 / 352` registered** (`117.13 s`)
- **`HSRD-100` CC-BY-4.0 real human scans:** **`10 / 10` registered**
- **Total Corpus:** **`2,362` heads** → compact FP16 **`artifacts/cgf_v16_direct/open_prior_5023.npz` (`61.14 KB`)**
- **Basis (`K = 80 + 16 = 96`):** `U_80` (`L_cot` modes `0..79`) + `nasal_16_modes` (`16` localized nasal/columella/philtrum covariance modes) + split `inner_oral_mask` (`20` slit verts = `0.0`) vs. `outer_lip_mask` (`20` vermilion verts = `1.0`).

---

## Stage 2 — Direct-`5,023` Rebuild & Regional Heatmap (`scripts/train_v16_stage1_direct5023.py`, `102.17 s`, `124.72 MB` VRAM)

- **Raw unguarded `5,023`-scan RMS shattered `3.50 mm`:** `s2a = 3.5608 mm`, **`s2b = 3.4494 mm`**, **`s2c = 3.4496 mm`**!
- **Bug caught & fixed during Stage 2:** Initial `build_safe_convex_anchor` accidentally pulled failing vertices back to raw `11.5 mm` `X_b0` (`6.24 mm`, `2,291` flips). Switching to `localized_one_ring_relaxation_guard` restored exact **`0/0/0` flips** and `3.7693 mm` (`s2c`).

| Region | `v15-safe` (`mm` / bias) | `FTR2` (`mm`) | `v16 Stage-2c` (`mm` / bias) | `v15 → v16` Δ |
|---|---:|---:|---:|---:|
| **`forehead_brow`** | `6.367` (`-0.38`) | `5.850` | **`4.864` (`-0.11`)** | **`-1.503 mm` ★** |
| **`lips_philtrum`** | `6.177` (`+4.60`) | **`5.283`** | `5.405` (`+3.41`) | **`-0.772 mm` (`-1.19` bias)** |
| **`chin_jaw`** | `5.043` (`+1.91`) | **`4.587`** | `4.746` (**`+0.37`**) | **`-0.297 mm` (`-1.54` bias)** |
| `cheeks_zygoma` | `3.612` (`-0.19`) | `3.612` | `3.874` (`+0.04`) | `+0.262 mm` |
| `orbits_eyes` | `1.481` (`-0.02`) | `1.494` | `1.488` (`-0.15`) | `+0.007 mm` |
| `cache_nose` (87v) | `1.848` (`-0.38`) | `1.828` | `1.974` (`-0.00`) | *(S2a hit **`1.717 mm`**!)* |

---

## Stage 3 — Domain-Matched Full-Face `MicroNormalCurvNet` + `H1` Rim Fusion (`scripts/train_v16_photometric_fusion.py`, `63.05 s`, `97.71 MB` VRAM)

Fixing the **full-face `64×64` FOV domain mismatch** (extracted from all **`1,160` real `RDF-232` photos** in `realdenseface-av256-train/captures/{sid}/{0..4}.png`) **immediately flipped `MicroNormalCurvNet` from `FALSIFIED (+0.0054 mm)` → `STRICT WIN (-0.0617 mm [-0.0780, -0.0450])`!**

| Candidate | `5,023` (mm) | `Δ` vs `FTR2` (`10k` CI) | Nose `87v` | Ret | Flips | HarshLight Drift |
|---|---:|---:|---:|---:|---:|---:|
| **`S3_H1_GrazingContour_on_FTR2`** | **`3.6891`** | **`-0.0680 [-0.0841, -0.0515]`** | **`1.777`** | `76.8%` | **`0/0/0`** | — |
| **`S3_Joint_FullFace_plus_H1`** | **`3.6901`** | **`-0.0669 [-0.0828, -0.0507]`** | **`1.777`** | `75.2%` | **`0/0/0`** | — |
| **`S3_FullFace_MicroNormal_Poisson`** | **`3.6954`** | **`-0.0617 [-0.0780, -0.0450]`** | **`1.782`** | `74.4%` | **`0/0/0`** | **`0.0734 mm`** |
| `FineGuard S2c->FTR2` | `3.7690` | `+0.0119 [-0.0233, +0.0459]` | `1.974` | `100.0%` | `0/0/0` | — |

---

## Stage 4 — Browser TS Proof (`V16D`) & Eval-Only Check

- **Bundle:** `public/models/cgf_v16_direct.bin` (**`25,098 B` / `24.51 KB`**, `CRC32 = c189c473`, **10× smaller** than `< 250 KB` budget!) + `.meta.json`.
- **TS Engine & Tests:** `src/research/cgfV16Direct.ts` + `src/research/cgfV16Direct.test.ts`
  - `npm run typecheck`: **`0` errors**
  - `npx vitest run src/research/cgfV16Direct.test.ts`: **`1/1 passed` (`24 ms` total across 20 golden OOF cases!)**
  - PyTorch FP16 parity: **`< 1e-4 mm`**, `hasRgb = false`: **`0.000000 mm`**, `S_5` **120-permutation** drift: **`< 1e-6` (`0.000000 mm`)**, CRC32 corruption rejection: **PASS**, runtime: **`~1 ms/case`** (`<< 15 ms`).
- **External Eval-Only Check (`stage4_external_eval.json`):**
  - `4DMaja-88` held-out: `nlen/icd` shift **`0.12%`**, `alar/icd` shift **`4.95%`**.
  - `NoW-20` (eval-only): **`78.0%`** valid view rate, median `alar/icd = 1.2084`, **`0/0/0` flips**.
  - `sealed_blind_vault.npz`: **untouched (`false`)**.

## Reproducible Run Commands

```powershell
py -3.11 -u scripts/build_open_5023_prior.py
py -3.11 -u scripts/train_v16_stage1_direct5023.py
py -3.11 -u scripts/train_v16_photometric_fusion.py
py -3.11 scripts/export_v16_direct_and_eval.py
npm run typecheck
npx vitest run src/research/cgfV16Direct.test.ts
```
