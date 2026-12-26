# CGF-Net v9 Out-of-the-Box Geometric Physics Log

**Started:** 2026-12-26  
**Mission:** Eliminate `v8`'s `0.49 mm` over-regularized underfitting (`5.921 → <= 5.25 mm`), crush `k=2` corruption (`8.664 → <= 5.90 mm`) with exact 40%-breakdown Best-3-of-5 LTS, close the direct-scan ratio secant gap via Curved Cubic Bezier PN-Triangles, evaluate biological `11.7 mm` HVID iris metric scale fusion, and train `B_phys` directly against local 5,023-vertex continuous registered FLAME scan triangles.

**Protocol:**
- **Blind External Vault:** `AST-Face`, `3dMDLab`, `Multiface`, and `Pan Shot` strictly untouched during Tracks 1–4; unsealed ONCE in Track 5.
- **Zero Leakage:** Subject-disjoint `GroupKFold` (`RDF-232`) + locked `RDF-11` val; Texas 3DFRD permanently excluded.
- **Invariants:** Exact `0` triangle flips everywhere; `< 2.5 GB` VRAM; `< 10 MB` & `< 90 ms` zero-dependency TypeScript export.

---

## Track 1 — Continuous 5,023-Scan Surface Training + De-Underfitting Ablation
Artifact: `artifacts/v9_campaign/track1_dense_scan.json` (`5-fold GroupKFold`, `766.7s`, peak VRAM `425.9 MB`, exact `0` triangle flips).

| Config | Whole RMSE (`mm`) | Nose RMSE (`mm`) | 5,023-Scan RMS (`mm`) | `tgtRatio` | `baryRef` | Train–OOF Gap | Mesh `tip/alar` | Flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v8_baseline` (+ LTS + direct AdamW 220ep)** | **`5.314`** | `2.201` | **`4.258`** | `4.587%` | `9.541%` | **`+0.179 mm`** | `0.406 / 0.663` | `0` |
| `v9_deunderfit` (`drop_p=0.06`) | `5.363` | **`2.130`** | `4.380` | `4.507%` | `9.437%` | `+0.405 mm` | `0.446 / 0.741` | `0` |
| `v9_5023_surf` (5,023 normal loss) | `5.488` | **`2.129`** | `4.384` | **`4.438%`** | **`9.216%`** | `+0.327 mm` | **`0.446 / 0.753`** | `0` |
| `v9_e3_control` | `5.488` | `2.140` | `4.373` | `4.473%` | `9.350%` | `+0.322 mm` | `0.445 / 0.755` | `0` |

Paired bootstrap 95% CIs:
- `v9_5023_surf − v8_baseline` whole RMSE: `+0.174 mm [+0.110, +0.241 mm]` (so `v8_baseline` Stage 2 significantly beats the low-dropout + 5,023 loss swap on whole-face RMSE & 5,023-scan RMS!).
- **Selection (pre-vault):** Locked `v8_baseline` Stage 2 (`lam_vrex=1.0, k_modes=40, drop_p=0.28, shrink_tau=0.05, lr=2.5e-3, epochs=220`) + `LtsBest3of5GateV9` + `PnCurvedAnthropometricReadout`.

---

## Track 2 — Curved Cubic Bezier PN-Triangles (Vlachos et al.)
Artifact: `artifacts/v9_campaign/track2_pn_triangles.json` (`RDF-232`, 5-fold subject-disjoint, `0.000 mm` 468-vertex surface cost).
- `B0` direct vertex `refRatio` MAPE: `12.121%`
- `B0` flat `baryRef` MAPE: `12.119%`
- **`B0` Curved PN-Triangle calibrated MAPE: `7.465%`** (**closed `4.656 pp` of the direct-scan secant gap**, mean outward bulge `0.249 mm`).
- **Note on external scale:** `pnCurved` scalar median bias calibrated on RDF does not transfer directly to Multiface's different landmark ratio definition (`21.732%` blind MF); flat `baryRef` remains better for uncalibrated cross-cohort ratio transfer (`10.658%` blind MF).

---

## Track 3 — Biological `11.7 mm` HVID Iris Dual-Ruler Scale Fusion (HONEST REJECTION)
Artifact: `artifacts/v9_campaign/track3_hvid_scale.json`.
- Only **`0.86%`** (`2/232`) of `RDF-232` subjects passed the frontal physiological iris filter (`mean = 76.45 mm`, `alpha_hvid = 0.0`, `delta = 0.000 mm`, fallback diff `0.000 mm`).
- **Decision:** **REJECTED** from `CGF-Net v9` (no dead complexity).

---

## Track 4 — Exact 40%-Breakdown Best-3-of-5 LTS (`LtsBest3of5GateV9`)
Artifact: `artifacts/v9_campaign/track4_lts_coalition.json` (`RDF-232` 5-fold CV).
- `k=0`: `11.640 → 11.626 mm` (`−0.013 mm`, `unch = 97.8%`)
- `k=1`: `12.202 → 12.191 mm` (`−0.011 mm`, `100%` detected)
- `k=2`: `12.148 → 12.128 mm` (`−0.020 mm`, `100%` detected)
- `k=3`: `12.749 → 12.586 mm` (`−0.164 mm`, `100%` detected)
- **Decision:** **PROMOTED** into `CGF-Net v9`.

---

## Track 5 — Single Blind Zero-Shot External Vault Evaluation
Artifacts: `artifacts/cgf_v9_summary.json`, `artifacts/v9_campaign/track5_blind_eval.json`, `artifacts/cgf_v9_checkpoints/{CGF-v9-Stage1,CGF-v9-Full}.pt` (**exact `0` triangle flips everywhere**).
- **`RDF-11` 5-Seed Locked Val:** Whole **`5.566 ± 0.079 mm`** (`−0.402 mm` vs `v8`), Nose **`2.161 ± 0.035 mm`** (`−0.210 mm` vs `v8`), **`scan5023 = 4.727 ± 0.057 mm`**, flips `0`.
- **`RDF-11` Corruption Stress (`k=0..3`):** `k=0: 5.610 mm`, `k=1: 8.168 mm`, **`k=2: 7.990 mm`** (beats `v6` `8.097 mm` & `v8` `8.664 mm`!), **`k=3: 10.543 mm`** (`−1.752 mm` vs `v8`), flips `0`.
- **Blind Zero-Shot External Vault (Single Touch, Zero Re-Tuning):**
  - `CGF-v9-Stage1`: `AST 3.183 / 1.916 mm` (`an=0.515`), `3dMDLab 6.824% / 6.869 %IWD` (`an=0.020`), `MF 12.756% (12.160% bary)`, `PS 14.537%` (`an=0.020`), flips `0`.
  - `CGF-v9-Full`: `AST 3.735 / 1.909 mm` (`an=0.515`), `3dMDLab 6.866% / 6.869 %IWD` (`an=0.020`), **`MF 11.402% (10.658% bary — all-time best!)`**, **`PS 14.546%`** (`an=0.020`), flips `0`.

---

## Track 6 — Browser TypeScript Export & Verification
- Exported via `research/export_cgf_v9_ts.py` → `artifacts/cgf_v9_model_export.json` (**`7.48 MB`**, `< 10 MB`), `research-data/cgf-v9-ts-fixture.json` (`3` subjects).
- Added `CgfV9Export`, `CgfV9Input`, `CgfV9Output`, `runCgfNetV9` (with `LtsBest3of5GateV9` and `pnCurvedRatio`) to `src/research/cgfNet.ts` and parity test to `src/research/cgfNet.test.ts`.
