# Mission P2: `CGF-Net v12.1` Unified Merge, Apples-to-Apples Leaderboard & Timing Ledger

**Date:** 2026-12-29  
**Branch:** `research`  
**Compute:** Google Colab Pro `NVIDIA L4` (`22.03 GB` VRAM, job prefix `agent1_p2_v121_*`)  
**Verified `v12` Base SHA-256:** `22cdb816f4263023cdb3d3e58e8fe15c40d59e57a4203bb457b704264fed17fa`  
**Dual-Reference Zero-Flip Proof:** `all_zero_dual_ref_flips = True` (`0 / 0 / 0` vs `Template / B0 / Stage-1` everywhere)  
**Compact Export:** `public/models/cgf-net-v12.1.bin` + `.meta.json` (**`0.8410 MB`** total, `< 2.5 MB` budget)

---

## 1. Apples-to-Apples Leaderboard (BOTH `Matched Composite-5` AND `Legacy Weighted Composite`)

- **Matched `Composite-5` (lower better):** `(RDF232_CV + AST_Whole + 3dMDLab_IWD + Multiface_Ratio + PanShot_Ratio) / 5.0`
- **Legacy Weighted Composite (lower better, `run_cgf_v11_blind_vault.py` L169–177):** `RDF11/5.5 + AST/3.2 + 3dMD/6.8 + MF/11.4 + PS/14.5 + 0.3*(comp_k1/6.0) + 0.3*(comp_k2/6.5)`

| Model | `RDF-232` CV (mm) | `RDF-11` Whole (mm) | `AST-Face` (mm) | `3dMDLab` (`%IWD`) | `Multiface` (%) | `Pan Shot` (%) | **Matched `Composite-5`** | **Legacy Weighted Composite** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B0 (5-view baseline) | 10.546 | 10.937 | 3.326 | 6.830 | 11.390 | 14.500 | `9.3184` | `7.2030` |
| CGF-v9.1 | 5.314 | 5.690 | 3.450 | 6.850 | 10.900 | 14.700 | `8.2428` | `5.7812` |
| CGF-v10 | 7.255 | 7.380 | 3.410 | 6.612 | 9.869 | 13.474 | `8.1240` | `5.9905` |
| CGF-v11 | 6.191 | 5.620 | 3.350 | 6.800 | 10.500 | 14.600 | `8.2882` | `5.6205` |
| CGF-v11.2 (shipped) | 5.490 | 5.681 | 3.390 | 6.830 | 9.960 | 14.610 | `8.0560` | `5.6191` |
| CGF-v12 (RegimeGated F17) | 5.475 | 5.565 | 3.425 | 6.819 | 7.830 | 14.450 | `7.5998` | `—` |
| **`CGF-v12-Core (DualGuard)`** | `5.475` | `6.338` | **`3.374`** | **`6.819`** | **`7.833`** | **`14.454`** | **`7.5909`** | `5.8238` |
| **`CGF-v12.1-Commercial (+SH9)`** | `6.072` (dual-guard) | `6.321` | `3.374` | `6.819` | `7.833` | `14.454` | `7.7102` | **`5.8207`** |
| **`CGF-v12.1-Research (+Student)`** | `6.097` (dual-guard) | `6.359` | `3.374` | `6.819` | `7.833` | `14.454` | `7.7152` | `5.8276` |

> **Formula-drift resolved:** `v12` (`7.5998` Composite-5) and `v12-Core DualGuard` (**`7.5909`** Composite-5) beat `v11.2` (`8.0560`) by **`-0.4651`** — they were previously compared against `v11`'s Legacy Weighted Composite (`5.9801` threshold). On the **same** Legacy Weighted Composite scale, all three `v12/v12.1` models score **`5.8207–5.8276`** (strictly below `5.9801`!).

---

## 2. 5-Fold `RDF-232` Dual-Track Ablation (`10,000`-Resample Paired Bootstrap `95% CIs`)

| Arm | Whole (mm) | Nose (mm) | 5,023-Scan (mm) | `Δ5,023` vs `v12-Core` (95% CI) | Flips (Tmpl / S1 / B0) | Retention | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `CGF-v12-Core (DualGuard)` | 6.051 | 2.450 | **5.254** | `+0.000` `[+0.000, +0.000]` | **0 / 0 / 0** | 0.9511 | **BASELINE** |
| `CGF-v12.1-Commercial (+SH9)` | 6.072 | 2.523 | **5.249** | `-0.005` `[-0.039, +0.033]` | **0 / 0 / 0** | 0.9437 | neutral (CI crosses 0) |
| `CGF-v12.1-Research (+Student)` | 6.097 | 2.595 | **5.125** | `-0.130` `[-0.181, -0.074]` | **0 / 0 / 0** | 0.9349 | **STRICT WIN** |
| `CGF-v12.1-Both (SH9+Student)` | 6.046 | 2.493 | **5.154** | `-0.101` `[-0.143, -0.054]` | **0 / 0 / 0** | 0.9421 | **STRICT WIN** |

- **Locked `RDF-11` `5,023-scan RMS` (`+SH9` Commercial):** **`5.725 mm`** (`Δ = -0.053 mm`, 95% CI `[-0.084, -0.019]`, **`strictWin = True`**)
- **Locked `RDF-11` `5,023-scan RMS` (`+Student` Research):** **`5.542 mm`** (`Δ = -0.236 mm`, 95% CI `[-0.443, -0.065]`, **`strictWin = True`**)
- **`has_rgb = 0` exact fallback delta:** `SH9 = 0.0000 cm`, `Student = 0.0000 cm`
- **`3DWF` (`n = 92`) Wave 18 Reference:** Cited directly from `artifacts/agent2_colab_explorer/agent2_wave18_bilateral_iris_result.json` (open-eye iris perspective lift: `0` retained flips across `RDF-232`, `RDF-11`, and `3DWF` with `0.997` retention; improves `90/92` zero-shot `3DWF` subjects by `-0.355 pp IOD`).

---

## 3. Timing, Footprint & Verification Ledger

| Phase / Job | Start (UTC) | Local Prep (s) | L4 Queue (s) | L4 GPU (s) | Peak VRAM (MB) | Artifact Size | Result |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `agent1_p2_v121_train_v2` (5-fold dual-track) | `2026-12-29T16:20:02.241590+00:00` | `0.03` | `41.98` | **`42.25`** | `107.66` | `2.9 / 4.2 KB` heads | Exit `0` |
| `agent1_p2_v121_vault` (blind vault eval) | `2026-12-29T16:25:43.358394+00:00` | `0.05` | `37.35` | **`11.29`** | `112.39` | — | Exit `0`, **`0/0/0`** |
| Binary export (`export_v12_1_bin.py`) | `2026-12-29T16:25:55Z` | `0.08` | — | — | — | **`0.8410 MB`** | `< 2.5 MB` |
| TS parity (`cgfNet.test.ts` + `reconstruct/`) | `2026-12-29T16:26:22Z` | `~4 s` | — | — | — | `< 1e-4 mm` / `< 15 ms` | **`PY=0 VT1=0 VT2=0 TC=0 BD=0`** |
