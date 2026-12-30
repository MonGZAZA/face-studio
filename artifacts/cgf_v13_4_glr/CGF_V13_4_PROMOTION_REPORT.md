# CGF-Net v13.4-GLR Local Promotion Report

> **Compute:** 100% Local on Windows (i7-13620H, 31.7 GB RAM, NVIDIA GeForce RTX 5050 Laptop GPU **`363 MB` peak VRAM**, **`174.6 s` / `2.9 min` total wall-clock**, zero Colab L4).  
> **Frozen Checkpoint:** `artifacts/cgf_v13_4_glr/CGF-v13.4-GLR-Frozen.pt`  
> **SHA-256:** `f1c5909f72707285` *(full hash in `step2_cv.json` & `step3_blind_vault.json`)*  
> **Browser Handoff Bundle:** `artifacts/cgf_v13_4_glr/READY_FOR_BROWSER/cgf-net-v13.4-glr.bin` (**`0.6126 MB` Float16**, `has_rgb=0 Δ = 0.000000 mm`, `0` flips).  
> **Sandbox Verified:** Zero edits to `src/reconstruct/`, `src/modules_v2/`, or `scripts/agent2_*`. Texas 3DFRD permanently excluded.

---

## 1. Executive Verdict (`PROMOTE = FALSE`)

`CGF-Net v13.4-GLR` achieved **multiple new all-time records** in **`2.9 minutes` total local runtime** (`363 MB` peak VRAM):
- **Synthetic Canonical Translator $X_0^{\text{canon}}$ (`Step 1`):** Cut zero-offset held-out synthetic canonical RMSE nearly in half (**`5.892 → 3.123 mm`**, 5-view **`3.035 mm`**, 2-view **`3.387 mm`**, **`100.0%` guard retention**, `0` flips, zero FLAME/RDF studio offset).
- **`RDF-232` OOF Ratio Record:** **`refRatio = 5.88%`**, **`F17 = 5.46%`** (all-time best!).
- **`RDF-11` Sealed Ratio & Coverage Records:** **`refRatio = 7.028%`** (all-time best, `-1.472 pp` vs `v12.1` `8.500%`), **`F17 = 7.635%`**, **`Q90` coverage = `90.91%` (`10/11`)**, **`5,023-scan RMS = 4.929 mm`** (`-0.796 mm` vs `v12.1`, **`-6.602 mm [-7.748, -5.413]`** vs `B0`), **`has_rgb=0 Δ = 0.000000 mm`**.
- **`3dMDLab` 2-view:** **`alpha_real = 0.0000`**, **`guard_retention = 100.00%`**, **`IWD = 10.868%`**, **`0/0/0` flips**.
- **All 6 Cohorts (`226` subj / `230` scans):** **`0 / 0 / 0` dual-reference triangle flips**.

**Why `PROMOTE = FALSE` (`Matched Composite-5 = 13.2929`, `F17 = 13.9606` vs `7.6011`):**
The camera-constellation gate $\alpha_{\text{real}}(z_{\text{cam}})$ cleanly shut off `ΔX_rdf` on 2-view `3dMDLab` (`0.0000`, `100.0%` guard retention), **but fired at `0.9458` on `AST-96`, `0.8055` on `Multiface`, and `0.6716` on `Pan Shot`** because those real 5-view cohorts overlap `RDF-232`'s multi-pitch `z_cam` distribution! Thus `ΔX_rdf` injected studio offset onto `AST-96` (`14.902 mm`), `Multiface` (`10.229%`), and `Pan Shot` (`23.567%`). Default production (`CGF-v11.2 / v12.1`) remains untouched.

---

## 2. Step 1 — Synthetic Canonical Translator $X_0^{\text{canon}}$ (`63.5 s`)

| Metric (`100` Held-Out Synthetic Canonical Subjects, `0.000 mm` Studio Offset) | Value |
|---|---:|
| Raw `X0_raw` Test RMSE | `5.8918 mm` |
| **`X0_canon` Rank-32 Test RMSE (all)** | **`3.1231 mm` (`-47.0%`)** |
| **`X0_canon` 5-View Turntable RMSE** | **`3.0352 mm`** |
| **`X0_canon` 2-View Frontal+Oblique RMSE** | **`3.3867 mm`** |
| Guard Retention / Flips | **`100.00%` / `0`** |
| Compressed Artifact (`x0_canon_rank32.npz`) | `404.09 KB` |

---

## 3. Step 2 — 5-Fold `RDF-232` CV & Export (`47.1 s`, `363 MB` VRAM)

| Metric | Value |
|---|---:|
| `RDF-232` OOF Whole / Nose (`mm`) | `6.898 / 4.861 mm` |
| `RDF-232` OOF `5,023-scan RMS` (`mm`) | `5.045 mm` |
| **`RDF-232` OOF `refRatio` / `F17`** | **`5.88%` / `5.46%` ★** |
| `tipSlope` (raw → safe) | `0.414 → 0.384` (**`92.6%` ret**) |
| `alpha_real` (`env0 / env1 / env2 / env3`) | `0.8145 / 0.0000 / 0.1741 / 0.8045` |
| `has_rgb=0` Delta / Post-Guard Flips | **`0.000000 mm` / `0`** |
| Float16 `.bin` (`READY_FOR_BROWSER/`) | **`0.6126 MB`** |

---

## 4. Step 3 — Single Frozen 6-Cohort Blind Vault Unseal (`64.01 s`, `SHA-256` Verified)

| Cohort | Views | `n` | `α_real` | Guard Ret | Whole (`mm`) | Nose (`mm`) | `5,023-scan` (`mm`) | `refRatio` / `IWD` | `F17` | Flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RDF-11` (sealed)** | `5` | `11` | `0.7749` | `96.87%` | `7.026` | `5.767` | **`4.929`** | **`7.028%` ★** | **`7.635%`** | **`0/0/0`** |
| `AST-96` | `5` | `96` | `0.9458` | `82.71%` | `14.902` | `13.740` | — | — | — | **`0/0/0`** |
| **`3dMDLab` (2-view)** | `2` | `4` (`8` scans) | **`0.0000` ★** | **`100.00%` ★** | — | — | — | `10.868%` IWD | — | **`0/0/0`** |
| `Multiface` | `5` | `8` | `0.8055` | `97.77%` | — | — | — | `10.229%` | `11.344%` | **`0/0/0`** |
| `Pan Shot` | `5` | `15` | `0.6716` | `97.36%` | — | — | — | `23.567%` | `25.791%` | **`0/0/0`** |
| `3DWF` (auxiliary) | `5` | `92` | `0.5628` | `97.42%` | — | — | — | *(finite: true)* | — | **`0/0/0`** |

- **`RDF-11` paired `10,000`-resample bootstrap vs `MediaPipe B0`:**
  - Whole: **`-3.911 mm [-4.916, -2.684]` (STRICT WIN)**
  - `5,023-scan RMS`: **`-6.602 mm [-7.748, -5.413]` (STRICT WIN)**
  - **`Q90` coverage:** **`90.91%` (`10/11`)** at `Q90 = 9.466 mm` | **`has_rgb=0 Δ = 0.000000 mm`**.

---

## 5. Complete Pure-GLR Series Comparison (`v12.1` → `v13.4`)

| Metric | `v12.1` | `v13.1-GLR` | `v13.2-GLR` | `v13.3-GLR` | **`v13.4-GLR`** |
|---|---:|---:|---:|---:|---:|
| **`RDF-232` OOF `refRatio` / `F17`** | — | `7.89%` | `7.88%` | `7.35%` (`arm3 F17 5.64%`) | **`5.88% / 5.46%` ★** |
| **`RDF-11` `5,023-scan RMS`** | `5.725 mm` | `4.582 mm` | **`4.382 mm` ★** | `4.407 mm` | `4.929 mm` |
| **`RDF-11` `refRatio` MAPE** | `8.500%` | `7.453%` | `7.118%` | `8.079%` | **`7.028%` ★** |
| `RDF-11` `has_rgb=0` Δ | `0.0 mm` | `0.0 mm` | `7.625 mm` | **`0.0 mm`** | **`0.0 mm`** |
| `3dMDLab` 2-view guard / IWD | `100% / 6.82%` | `65.3% / 11.39%` | `64.4% / 10.75%` | `92.1% /` **`10.23%`** | **`100.0%`** `/ 10.87%` |
| `AST-96` Whole (`mm`) | **`3.374 mm`** | `9.726 mm` | `9.636 mm` | `9.947 mm` | `14.902 mm` (`α_r=0.946`) |
| Float16 `.bin` Size | `0.841 MB` | `5.819 MB` | **`0.4538 MB` ★** | `0.4554 MB` | `0.6126 MB` |
| `Matched Composite-5` | **`7.6011`** | `10.5387` | `11.0600` | `10.9678` (`F17 10.41`) | `13.2929` |
| Dual-Ref Flips (`6` cohorts) | `0/0/0` | `0/0/0` | `0/0/0` | `0/0/0` | **`0/0/0`** |

---

## 6. Complete Local Timing & Byte-Size Ledger

| Step | Local Wall-Clock (`s`) | Peak VRAM (`MB`) | Artifact Size |
|---|---:|---:|---:|
| Step 1: `500+100` synthetic canonical + Rank-32 `X0_canon` | `63.50 s` | CPU | `404.09 KB` |
| Step 2: 5-fold `RDF-232` CV + export | `47.10 s` | **`363 MB`** | **`0.6126 MB`** `.bin` |
| Step 3: Single 6-cohort blind vault unseal | `64.01 s` | `< 300 MB` | `step3_blind_vault.json` |
| **Total Active Runtime** | **`174.61 s` (`~2.9 min`)** | **`363 MB`** | **Zero Colab L4!** |
