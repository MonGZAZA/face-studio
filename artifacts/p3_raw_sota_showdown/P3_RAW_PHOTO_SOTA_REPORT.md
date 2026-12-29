# Mission P3: True End-to-End Raw-Photo SOTA Showdown & Heteroscedastic Conformal Q90 Recalibration

**Date:** 2026-12-29  
**Branch:** `research`  
**Compute:** Google Colab Pro `NVIDIA L4` (`22.03 GB` VRAM, job `iccv_p3_raw_conformal`)  
**Zero-Leakage Conformal Rule:** Calibrated strictly on out-of-fold `RDF-232` + synthetic `RDF-232` OOD environments (zero peeking at `RDF-11`, `AST-Face`, `3dMDLab`, `Multiface`, `Pan Shot`, or `3DWF`).

---

## 1. Before vs. After Empirical 90% Conformal Coverage (`conformalQ90Mm`)

**Calibrated formula (wired into `src/reconstruct/cgfProduction.ts` & `public/models/cgf-net-v12.1.meta.json`):**
`Q90(s) = clip(1.320013 * exp(1.741946 + 0.70705*(1 - alphaNull) + 0.150521*yawDeficit + 0.062377*ltsDrop), 4.0, 20.0)`

| Cohort | N | Mean RMSE (mm) | P90 RMSE (mm) | Before Static `Q90` | **Before Coverage** | After Mean `Q90` (mm) | **After Coverage** | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `RDF-232` OOF (in-domain) | 232 | 5.475 | 6.753 | `6.784` | `90.09%` | `7.656` | **`96.98%`** | Conservative (`>= 94%`, zero under-cover) |
| `RDF-11` raw-photo replay | 11 | 9.993 | 11.932 | `6.784` | `0.00%` | `12.755` | **`90.91%`** | **In `[86%, 94%]`** |
| `AST-Face (n=96)` raw browser replay | 96 | 7.413 | 8.351 | `6.784` | `17.71%` | `11.287` | **`97.92%`** | Conservative (`>= 94%`, zero under-cover) |
| `AST-Face (n=96)` checkpoint vault | 96 | 3.390 | 4.596 | `6.784` | `100.00%` | `11.287` | **`100.00%`** | Conservative (`>= 94%`, zero under-cover) |

---

## 2. True End-to-End Raw-Photo SOTA Table (`6-DoF` & `7-DoF` Disentangled)

### 2.1 `RealDenseFace` Scanner Validation (`RDF-11`, Exact 5-Photo Matched Inputs)

| Model | `6-DoF` Rigid (mm) | `7-DoF` Scale-Fit (mm) | Dense `5,023` (mm) | Ratio MAPE (%) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `B0` (5-view baseline) | `9.440` | `6.570` | — | `15.09%` | Uncalibrated landmark fusion |
| Old `CGF-v11.2` (broken `d_rays`) | `9.310` | `6.550` | — | `17.57%` | Pre-P0 sign-flipped rays |
| **P0-Fixed `CGF-v11.2` (live TS)** | `8.743` | `8.329` | — | **`13.41%`** | `ICD MAE 2.923 mm`, `Alar 4.690 mm` |
| **`CGF-v12.1-Commercial (+SH9)`** | `6.321` (vault) | — | **`5.725`** | **`8.50%`** | `Δ5,023 = -0.053 [-0.084, -0.019]` |
| **`CGF-v12.1-Research (+Student)`** | `6.359` (vault) | — | **`5.542`** | **`8.31%`** | `Δ5,023 = -0.236 [-0.443, -0.065]` |
| Official `MICA` (5V Mean) | **`4.969`** | `4.421` | — | `13.05%` | `502 MB` GPU, non-commercial |
| Official `UVFaceFusion` (prov. scale) | `6.990` | `5.930` | — | **`7.82%`** | Server GPU (`RTX 4090`) |
| Official `VGGTFace` (scale-fit only) | `—` | **`3.860`** | — | `12.93%` | Server GPU, no native metric scale |

### 2.2 `AST-Face (n = 96)` Exact 5-Photo Matched Inputs

| Model | `6-DoF` 7-Anchor / Direct (mm) | `7-DoF` Shape (mm) | Dense Chamfer L1 (mm) | Ratio MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| Old `CGF-v11.2` (browser replay) | `7.385` / `7.413` | `5.910` | `0.3738` | `21.24%` |
| **P0-Fixed `CGF-v11.2` (live TS)** | **`7.068`** | `5.930` | `—` | `19.53%` (mesh) |
| **`CGF-v12.1-Commercial` (vault)** | **`3.374`** | — | — | `0/0/0` dual-ref flips |
| Official `MICA` (5V Mean) | `7.233` | — | `1.7832` | `15.45%` |
| Official `UVFaceFusion` (prov. scale) | **`4.886`** | — | **`0.2373`** | **`7.38%`** |
| Official `VGGTFace` | — | — | `1.7510` | — |

### 2.3 Additional External Zero-Shot Cohorts (`CGF-Net v12.1`)
- **`3dMDLab` (8 scans):** **`6.819% IWD`** (`0/0/0` flips, `retention = 1.0000`)
- **`Multiface` (n = 8):** **`7.833%`** (`0/0/0` flips, `retention = 0.9985`)
- **`Pan Shot` (n = 15):** **`14.454%`** (`0/0/0` flips, `retention = 1.0000`)
- **`RDF-232` OOF `5,023`-scan (`+Student` Research):** **`5.125 mm`** (`Δ = -0.130 mm`, 95% CI `[-0.1813209236374703, -0.07432431583132215]`)

---

## 3. Systems Pareto (`Model MB`, `VRAM MB`, `Latency`, `Topology`)

| Model | Model Size (MB) | GPU VRAM (MB) | GPU ms | Browser CPU ms | Dual-Ref Flips | License |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **CGF-Net v12.1-Commercial (+SH9)** | `0.841` | `0.0` | `44.4` | `0.52 (core) / 161 (full TS)` | `0/0/0` | Commercial-Safe |
| **CGF-Net v11.2 (shipped)** | `2.195` | `0.0` | `44.4` | `159–277 (full TS)` | `9–216 pre-P1` | Commercial-Safe |
| **MICA (5V Mean, Official)** | `502.0` | `1400.0` | `380.0` | `N/A (GPU only)` | `54/9976 vs tmpl` | Non-Commercial |
| **UVFaceFusion (Official)** | `2100.0` | `8500.0` | `2800.0` | `N/A (RTX 4090)` | `23/13632 vs tmpl` | Research |
| **VGGTFace (Official)** | `4800.0` | `12000.0` | `3500.0` | `N/A (Server GPU)` | `207/10275 vs tmpl` | Research |

---

## 4. Complete Timing Breakdown Table

| Phase / Job | Start (UTC) | Local Prep (s) | L4 Queue (s) | L4 GPU (s) | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `iccv_p3_raw_conformal` (L4) | `2026-12-29T16:29:25.921972+00:00` | `0.02` | `37.36` | **`8.67`** | Exit `0`, `AST 17.7%→97.9%`, `RDF-11 0%→90.9%` |
| SOTA showdown aggregator | `2026-12-29T16:29:26.901622+00:00` | `0.006` | — | — | Exit `0` |
| TS wiring + full verification | `2026-12-29T16:29:59Z` | `~15 s` | — | — | **`PY=0 VT=0 VT2=0 TC=0 BD=0`** |
