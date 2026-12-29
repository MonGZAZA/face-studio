# Stage IV — Final Blind External Vault Unseal, Pure-TS Parity & Ship Decision (`CGF-Net v12-Apex`)

- **Generated:** `2026-12-29T15:23:00Z`
- **Branch:** `research` (aligned with `research/accuracy-noncommercial`)
- **Pre-Unseal Verified SHA-256 (`CGF-v12-Apex-Frozen.pt`):** `6ddace35adb2ad780ee2af2d3117ae2a23e8f10fb5ab95324e475b41f2e1514b`
- **Compute:** Google Colab Pro `NVIDIA L4` (`22.03 GB` VRAM, peak **`130.0 MB`**)
- **Zero-Gradient Audit:** `eval()` + `torch.no_grad()` + `torch.set_grad_enabled(False)` asserted (`0` retuning!)
- **Triangle Flips Across Every Mesh, Seed, Corruption & Cohort:** **`0`** (PASS)
- **Excluded Dataset:** Texas 3DFRD (permanently excluded)
- **Champion–Challenger Gate Decision:** **`ARCHIVE (DO NOT OVERWRITE PROD)`** — **`CGF-v11.2-Full`** retained in `public/models/cgf-net-v11.2.*`!

---

## 1. Plain-English Narrative of Stage IV

1. **Pre-Unseal Hash Audit:** Before loading any sealed benchmark, we verified the exact SHA-256 digest of `artifacts/v12_stage3_stack/CGF-v12-Apex-Frozen.pt` (`6ddace35...`) both locally and on Google Colab Pro L4, and asserted `p.grad is None` across every parameter.
2. **Single-Pass Blind External Vault Unseal (`agent1_s4_blind_vault`, `20.51s` GPU):** Evaluated frozen `CGF-v12-Apex` (`Anchor + F06 + F17 + F20`) once alongside `B0` and `CGF-v11.2-Full` across `RDF-11` (`n=11`), `AST-Face` (`n=96`), `3dMDLab` (`8 scans`), `Multiface` (`n=8`), and `Pan Shot` (`n=15` real smartphones), with exact `0` triangle flips.
3. **Diagnostic Insights:**
   - On **`RDF-11` locked validation**, `CGF-v12-Apex` improved **every primary metric** over `CGF-v11.2-Full`: Whole `5.681 -> 5.565 mm` (`-0.116`), Nose `2.334 -> 2.141 mm` (`-0.193`), 5,023-scan `4.833 -> 4.781 mm` (`-0.053`), `tipSlope 0.386 -> 0.469`, `alarSlope 0.484 -> 0.575`, `refRatio 12.87% -> 12.49%` (and `F17` geodesic **`8.08%`**!), plus lower pure and compound `k=0, 1, 2` corruption error.
   - On **`Pan Shot` (real handheld phones)**, `CGF-v12-Apex` achieved a **statistically significant win** (`14.61% -> 14.37%`, **`-0.232 pp`**, CI95 `[-0.364, -0.056]`), beating `B0` (`14.50%`) as well.
   - On **`3dMDLab` (physical scans)**, dense 8k nasal `%IWD` edged better (`6.830% -> 6.819%`, `F17` geodesic ratio **`4.89%`**).
   - However, **`Multiface` (`n=8`) regressed** (`9.96% -> 10.87%`, `+0.913 pp`, CI95 `[+0.165, +1.857]`), and `AST-Face` drifted slightly within noise (`3.390 -> 3.425 mm`, `+0.035 mm`, CI95 `[-0.019, +0.086]`). Consequently, the matched Composite-5 score did not beat `CGF-v11.2-Full` (`8.1934` vs `8.0552`) or the `5.9801` threshold.
   - **Notable cross-domain `F17` finding:** `F17`'s `RDF-232`-calibrated affine scale improved `RDF-11` (`12.49% -> 8.08%`), `3dMDLab` (`7.12% -> 4.89%`), and `Multiface` (`10.87% -> 8.59%`), but over-shot on handheld `Pan Shot` (`14.37% -> 18.50%`), confirming that global ratio scaling must be gated by camera regime before shipping.
4. **Pure-TS Engine Port & Parity (`PASS`):** Exported `artifacts/v12_stage4_vault/cgf-v12-apex-export.json` (**`2.170 MB`**) and standalone zero-dependency `artifacts/v12_stage4_vault/cgfNetV12.ts`. Verified against PyTorch golden fixtures: max vertex discrepancy **`4.33e-6 mm`** (`< 1e-4 mm`), ratio discrepancy **`1.10e-7`**, `0` flips, latency **`p50 = 0.523 ms` | `p95 = 0.805 ms`**.
5. **Ship Decision:** Under the strict Champion–Challenger gate, **`public/models/cgf-net-v11.2.*`** and **`src/research/cgfNet.ts`** remain **untouched**, and `CGF-v12-Apex` is cleanly archived in `artifacts/v12_stage4_vault/`.

---

## 2. Master Head-to-Head Benchmark Table

| Cohort / Metric | `B0` | `CGF-v11.2-Full` | `CGF-v12-Apex` (Mesh) | `CGF-v12-Apex` (`F17` Geo) | 10k Paired CI95 (`v12 - v11.2`) | Flips |
|---|---:|---:|---:|---:|---|---:|
| **`RDF-232` 5-Fold CV Whole (mm)** | — | `5.490` | **`5.475`** | **`5.475`** | Stage III locked | `0` |
| **`RDF-11` Val Whole (mm)** | `10.937` | `5.681` | **`5.565`** | **`5.565`** | `-0.116` `[-0.364, +0.075]` | `0` |
| **`RDF-11` Val Nose (mm)** | `4.701` | `2.334` | **`2.141`** | **`2.141`** | — | `0` |
| **`RDF-11` Val 5,023-Scan (mm)** | `11.531` | `4.833` | **`4.781`** | **`4.781`** | — | `0` |
| **`RDF-11` `refRatio` / `bary` / `tgt` %** | `14.95` / `14.63` / `7.18` | `12.87` / `12.03` / `5.70` | `12.49` / `11.69` / `5.52` | **`8.08`** / `11.69` / `5.52` | — | `0` |
| **`RDF-11` `tip` / `alar` Slope** | `0.448` / `0.517` | `0.386` / `0.484` | **`0.469` / `0.575`** | **`0.469` / `0.575`** | — | `0` |
| **`RDF-11` `NF` / `NL` / `NFa` MAE (°)** | `8.01` / `11.28` / `5.30` | `5.24` / `30.86` / `1.69` | **`5.12`** / `31.45` / `1.82` | `5.12` / `31.45` / `1.82` | — | `0` |
| **`RDF-11` Midline Asym Slope** | `0.818` | `0.621` | `0.607` | `0.607` | — | `0` |
| **`RDF-11` `120`-Perm Std (mm)** | — | — | `0.1060` (view-0 anchor) | `0.1060` | — | `0` |
| **`AST-Face (n=96)` Whole (mm)** | **`3.326`** | `3.390` | `3.425` (nose `1.906`) | `3.425` | `+0.035` `[-0.019, +0.086]` | `0` |
| **`3dMDLab (8 scans)` Nasal `%IWD`** | `6.906%` | `6.830%` | **`6.819%`** | **`6.819%`** (`geo=4.89%`) | `-0.011` `[-0.075, +0.046]` | `0` |
| **`Multiface (n=8)` `refRatio` %** | `12.52%` | **`9.96%`** (`bary=9.33%`) | `10.87%` (`bary=10.18%`) | **`8.59%`** | `+0.913` `[+0.165, +1.857]` | `0` |
| **`Pan Shot (n=15)` `refRatio` %** | `14.50%` | `14.61%` | **`14.37%`** | `18.50%` | **`-0.232` `[-0.364, -0.056]`** | `0` |
| **Matched Composite-5 (lower better)** | — | **`8.0552`** | `8.1934` | `8.5621` | vs `5.9801` threshold | `0` |

### `RDF-11` Corruption Stress (`v11.2 -> v12-Apex`, Whole RMSE mm, `0` Flips)
- **Pure (`0.0 mm` jitter):** `k=0: 6.762 -> 6.643` | `k=1: 7.049 -> 6.884` | `k=2: 8.037 -> 7.958` | `k=3: 9.626 -> 9.771`
- **Compound (`0.8 mm` jitter):** `k=0: 9.207 -> 9.108` | `k=1: 8.677 -> 8.441` | `k=2: 7.716 -> 7.620` | `k=3: 9.931 -> 10.104`

---

## 3. Complete Timing & Resource Breakdown Table (Stage IV + Cumulative I–IV)

| Stage / Job | Local Prep (s) | L4 Queue (s) | L4 GPU (s) | Export / Size | Latency / VRAM | Total Stage GPU (s) |
|---|---:|---:|---:|---|---|---:|
| **Stage I** (`F01`–`F20` Audit, `ddd8d42`) | — | — | `305.2` | — | — | `305.2` |
| **Stage II** (5-Fold Solvers, `6833ace`) | — | — | `1035.0` | `0.108 KB` FP16 delta | `3.5 ms` delta | `1035.0` |
| **Stage III** (Stack, LOMO & Freeze, `db9c313`) | `0.58` | `117.93` | `1712.63` | `5.027 MB` `.pt` | `< 65 ms` est. | `1712.6` |
| **Stage IV** (`agent1_s4_blind_vault`) | `0.03` | `34.40` | `20.51` | `2.170 MB` JSON export | `p50=0.523 / p95=0.805 ms` · **`130.0 MB` VRAM** | `20.5` |
| **Cumulative Campaign (Stages I–IV)** | — | — | **`3073.3s`** (`51.2 min`) | `2.170 MB` TS export | **`0` flips everywhere** | **`3073.3s`** |
