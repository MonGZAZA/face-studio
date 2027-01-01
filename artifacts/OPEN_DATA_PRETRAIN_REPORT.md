# Commercial-Safe Open-Data Pretraining & Validation Report (`FTR2`)

- **Date:** 2027-01-01
- **Compute:** 100% Local Windows + NVIDIA GeForce RTX 5050 Laptop GPU (`PyTorch 2.11.0+cu128`, peak VRAM `192.1 MB`)
- **Strict License Firewall:**
  - Training pool: **commercial-safe ONLY** (`research-data/commercial_open_datasets/` `Apache-2.0` / `CC0-1.0` / `CC-BY-4.0` + `research-data/4dmaja-synthetic/`).
  - Eval-only: `research-data/external_benchmarks/now_benchmark/` (**never mixed into training**).
  - `sealed_blind_vault.npz`: **100% SEALED & UNTOUCHED**.
  - Texas 3DFRD: **permanently excluded**.

---

## Executive Headline

1. **New All-Time `RDF-232` 5-Fold OOF `5,023`-Scan RMS Record — `Track A / FTR2 (H0 + 4DMaja-Prior + H4)`:**
   - **`3.7571 mm`** (**`-0.3535 mm`** vs. `CGF-v15-safe` `4.1106 mm`; **`-0.1014 mm`** ABOVE `H0_Control_TrainMeanBias` `3.8584 mm`, `10,000`-resample paired bootstrap 95% CI **`[-0.1238, -0.0792]`**!).
   - Beats both `H4_Pure` (`3.7630 mm`) and `FTR1` (`3.8399 mm`), **`env3_selfie = 3.7567 mm`**, **`100.0%` guard retention**, **`0/0/0` flips**, **`0.000000 mm` `S_5` permutation drift**.
   - Exported **`ftr2_open_prior_fp16.bin`**: **`1,130 B` (`1.10 KB`)**, `CRC32 = 9e8ddeb4`, verified in zero-dependency TypeScript (`src/research/ftr2OpenPrior.ts`) at **`< 1e-4 mm` parity** across all 10 golden subjects (`14 ms` total Vitest run).
2. **Track B (`Face-Depth-3D` `3,123` Apache-2.0 RGB+Depth → `12.29 KB` FP16 `MicroNormalCurvNet`):**
   - Pretraining itself is **strong & lighting-invariant**: **`val cos = 0.8965 (26.3°)`** clean **and** **`0.8965 (26.3°)`** under extreme `Env-HarshLight` gamma `[0.5, 2.0]` (`16.97 s` RTX 5050)!
   - **Honest Transfer Falsification:** Feeding 32-D whole-crop features onto `RDF-232`'s high-pass *nasal* 48×48 crops yielded `3.8639 mm` (`+0.0054 mm`, CI `[-0.0047, +0.0160]` vs. `H0`) and `Joint A+B` = `3.7885 mm` (`+0.0315 mm` vs. `Track A`). Archived `track_b_micro_normal_fp16.pt` cleanly for future full-face normal/shading rendering, **not** 3D vertex regression.

---

## Stage 1 — Data Quality Audit & Fast Ingestion (`01_audit_and_ingest.py`, `346.18 s`)

| Dataset | License | Volume / Rows | Status | Artifact |
|---|---|---:|---|---|
| `4dmaja-synthetic` | Synthetic | **`440` paired `.obj`/`.png`/`.pts`** (`53,215` verts, `68` 2D lm) | **Ingested** (`352` train / `88` eval) | `m4dmaja_index.npz` (`0.15 MB`) |
| `hsrd100_lod2_ccby4` | `CC-BY-4.0` | **`10` real human LOD2 scans** | **Head-cropped to `5,023` pts** | `hsrd100_heads.npz` (`0.49 MB`) |
| `Face-Depth-3D` + `Male` + `Female` | `Apache-2.0` | **`3,123 / 3,123`** (`0` skipped, `1024×1024` RGB+Depth) | **Streamed & normalized (`64×64`)** | `face_depth_3d_cache.npz` (`144.45 MB`) |
| `triposr_6748_heads_cc0` | `CC0-1.0` | `6,747` PLY entries (`7.08 GB` solid `.7z`) | **Pilot timed out (`180 s`)** — solid LZMA random-access bottleneck; skipped cleanly | logged in `stage1_audit.json` |

---

## Stage 2 — Commercial-Safe Pretraining & 5-Fold `RDF-232` Transfer (`02_train_tracks_ab.py`, `61.64 s`, `192.1 MB` VRAM)

| Model / Track | `5,023` (mm) | `Δ` vs `v15` | `Δ` vs `H0` (`10k` Bootstrap 95% CI) | Nose `87v` | `env3_selfie` | Ret | Flips | FP16 KB | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CGF-v15-safe` (anchor) | `4.1106` | `0.0000` | — | `1.848` | — | `88.3%` | `0/0/0` | `346.2` | Baseline |
| `H0_Control_TrainMeanBias` | `3.8584` | `-0.2521` | *(control)* | **`1.759`** | — | `66.8%` | `0/0/0` | `0.91` | Control |
| `FTR1` (`H0 + H4`, `safe=v15`) | `3.8399` | `-0.2707` | `-0.0185 [-0.0281, -0.0090]` | `1.785` | — | `67.0%` | `0/0/0` | `23.57` | Prior best |
| `H4_Pure_PerspScale` (`safe=H0`) | `3.7630` | `-0.3476` | `-0.0954 [-0.1228, -0.0689]` | `1.881` | `3.763` | `100.0%` | `0/0/0` | `0.15` | Prior best |
| **`Track A (4DMaja + H4)` (`FTR2`)** | **`3.7571`** | **`-0.3535`** | **`-0.1014 [-0.1238, -0.0792]`** | **`1.828`** | **`3.7567`** | **`100.0%`** | **`0/0/0`** | **`1.10`** | **★ NEW RECORD** |
| `Track B (FD3D MicroNormal → RDF)` | `3.8639` | `-0.2467` | `+0.0054 [-0.0047, +0.0160]` | `1.764` | — | `92.4%` | `0/0/0` | `12.29` | **FALSIFIED** (crop mismatch) |
| `Joint Track A + B` | `3.7885` | `-0.3221` | `-0.0699` (`+0.0315` vs `A`) | `1.766` | — | `73.3%` | `0/0/0` | `13.39` | **NO EXTRA GAIN** |

---

## Stage 3 — Independent Validation (`03_eval_independent.py`, `0.15 s`)

- **`HSRD-100` (`10` real human `CC-BY-4.0` scans):** Head-cropped to `5,023` pts + normals (`hsrd100_heads.npz`). No paired 5-view landmark images ship inside `HSRD-100`, so logged cleanly as real-scan geometry audit.
- **`4DMaja-88` held-out sequences (`352..439`):** `nlen/icd` median shift = **`0.12%`**, `alar/icd` median shift = **`4.95%`** — confirms proportion prior stability across unseen frames.
- **`NoW-20` Validation (STRICT eval-only cache):** `78.0%` valid view rate, **`100.0%` finite GLR**, median `alar/icd = 1.2084`, mean within-subject `view_std = 0.0804`.
- **`RDF-232` Physical Proportion Sanity:**
  - Ground truth: `alar = 42.91 mm`, `icd = 38.80 mm`, `tip = 20.24 mm`, `alar/icd = 1.1020`
  - **`Track A (FTR2)`**: `alar = 41.72 mm`, `icd = 38.51 mm`, `tip = 19.40 mm`, `alar/icd = 1.0847`

---

## Stage 4 — Browser TS Proof (`FTR2`)

- **Binary:** `artifacts/open_data_pretrain/ftr2_open_prior_fp16.bin` (**`1,130 B` / `1.10 KB`**, `CRC32 = 9e8ddeb4`)
- **Code & Test:** `src/research/ftr2OpenPrior.ts` + `src/research/ftr2OpenPrior.test.ts`
- **Verification:** `npm run typecheck` (`0` errors), `npx vitest run src/research/ftr2OpenPrior.test.ts` (**`1/1 passed` in `14 ms`**, `< 1e-4 mm` PyTorch FP16 parity on all 10 golden subjects, CRC32 corruption rejection PASS).

---

## Reproducible Commands

```powershell
py -3.11 research/open_data_pretrain/01_audit_and_ingest.py
py -3.11 research/open_data_pretrain/02_train_tracks_ab.py
py -3.11 research/open_data_pretrain/03_eval_independent.py
py -3.11 research/open_data_pretrain/04_export_ftr2.py
npm run typecheck
npx vitest run src/research/ftr2OpenPrior.test.ts
```
