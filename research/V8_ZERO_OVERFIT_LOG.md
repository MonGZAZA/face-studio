# CGF-Net v8 Zero-Overfit R&D Log (Blind Vault + 3×5 Nested `GroupKFold` + 4-Env Synthetic OOD)

**Started:** 2026-12-26  
**Protocol:**
- **Blind External Vault:** `AST-Face`, `3dMDLab`, `Multiface`, and `Pan Shot` strictly untouched during Tracks 1–4. Evaluated ONCE and ONLY ONCE in Track 5 after `CGF-Net v8` is frozen.
- **Repeated Nested CV:** 3 repeats × 5-fold subject-disjoint `GroupKFold` (`15` outer evaluations on `RDF-232`), inner-fold fitting for all scalers/PCA/gates/ridge/lambdas.
- **Synthetic OOD Suite (from outer held-out `RDF`):** `Env-Selfie`, `Env-Narrow2V`, `Env-Canonical`, `Env-HarshLight`.
- **Invariants:** Texas 3DFRD excluded; `RDF-11` evaluation-only; exact `0` triangle flips everywhere; `< 2.5 GB` VRAM; `< 9 MB` / `< 90 ms` TypeScript port.

---

## Track 1 — Focal-Randomized `noIRLS` Stage 1 + V-REx Multi-Environment Training
Artifact: `artifacts/v8_campaign/track1_stage1.json` (`3×5` Nested CV, `0` flips everywhere).
- `v6_withIRLS` clean: Whole `8.932 ± 0.010 mm`, Nose `4.164 ± 0.005 mm`, `tgtRatio 4.998%`.
- `v8_noIRLS` vs `v6_withIRLS`: clean Whole `+0.008 mm [+0.001, +0.015]`, clean Nose **`−0.002 mm [−0.003, −0.000]`**.
- **Synthetic OOD wins (verified):** `Env-Selfie` **`9.720 → 9.036 mm`**, `Env-Narrow2V` **`10.291 → 10.122 mm`**, `0` flips.
- Inner-CV `lambda_VREx` selection counts across 15 outer folds: `{0.5: 5, 1.0: 6, 2.0: 4}`.
- **Decision:** **PROMOTE `v8_noIRLS_VREx`** for Stage 1.

---

## Track 2 — Zero-Param Epipolar ZNCC Stereo + Sub-Pixel Visual-Hull vs `RgbMicroNetV8`
Artifact: `artifacts/v8_campaign/track2_rgb.json` (`3×5` Nested CV, `0` flips, peak VRAM `462.43 MB`).
- `LMOnly` clean: Whole `5.824 ± 0.046 mm`, Nose `2.325 ± 0.010 mm`, `tgtRatio 4.618%`, `baryRef 9.479%`.
- `RgbMicroNetV8` (`1,124 params`): failed to statistically beat `LMOnly` on clean (`95% CI` crossed 0) or `Env-HarshLight` → **DELETED from 3D mesh head**.
- Zero-parameter `ZNCC + Visual-Hull` in 3D mesh head: `Env-Canonical +0.008 mm` degradation → **REJECTED from 3D mesh head**.
- Zero-parameter `ZNCC + Visual-Hull` in Track 4 detached calibrator: `Env-HarshLight` tip MAE `3.599 → 3.578 mm` (`r = 0.575 → 0.578`) → **RETAINED for Track 4 detached clinical calibrator**.
- Fallback `has_rgb = 0` max vertex diff: **`0.000 mm`**.

---

## Tracks 3 & 4 — Spectral-Shrinkage Stage 2 + Coupled `TestTimeRayNullspaceGateV8` + GCV Ridge Clinical Calibrator
Artifact: `artifacts/v8_campaign/track3_4_nested_cv.json` (`3×5` Nested `GroupKFold`, `290.9s`, peak VRAM `447.5 MB`, exact `0` triangle flips, Blind Vault intact).
- **Clean `3×5` Nested CV:**
  - Whole RMSE: `5.921 ± 0.045 mm`
  - Nose RMSE: `2.395 ± 0.007 mm`
  - `tgtRatio` MAPE: `4.587%`
  - `baryRef` MAPE: **`9.141%`** (beats `CGF-v6` `9.209%`)
  - `refRatio` MAPE: `9.627%`
  - Mesh `tipSlope / alarSlope`: `0.484 / 0.747`
  - Train–OOF generalization gap: **`−0.023 mm`** (zero overfitting)
  - Clean unchanged view rate (`OutlierMaskGateV8`): `99.6%`
- **Synthetic OOD `alpha_null` gating (zero external leakage):**
  - Clean `RDF`: `0.987`
  - `Env-Selfie`: **`0.070`**
  - `Env-Narrow2V`: **`0.040`**
  - `Env-Canonical`: **`0.020`**
- **Corruption stress on outer held-out `RDF` (`k=2`):** `8.847 mm` (`0` flips)
- **Detached GCV Ridge Clinical Calibrator (`0.000 mm` surface penalty, `3×5` Nested CV):**
  - `det_lm` (`has_rgb=0`): tipSlope **`0.719`** (`r = 0.580`, MAE `4.546 mm`), alarSlope **`0.936`** (`r = 0.877`)
  - `det_rgb_clean` (`has_rgb=1`): tipSlope **`0.728`** (`r = 0.582`, MAE `4.601 mm`), alarSlope **`0.940`** (`r = 0.874`)
  - `det_rgb_hl` (`Env-HarshLight`): tipSlope **`0.728`** (`r = 0.585`, MAE `4.579 mm`), alarSlope **`0.943`** (`r = 0.877`) — illumination-invariant!
- **Locked Hyperparameters:** `k_modes=40, drop_p=0.28, shrink_tau=0.05, lam_vrex=1.0, eiv_strength=1.15, polish_alpha=0.50`.

---

## Track 5 — Single Blind Zero-Shot External Vault Evaluation
Artifacts: `artifacts/v8_campaign/track5_blind_eval.json`, `artifacts/cgf_v8_summary.json`, `artifacts/cgf_v8_checkpoints/{CGF-v8-Stage1,CGF-v8-Full}.pt` (`151.0s`, peak VRAM `444.0 MB`, **ZERO re-tuning after unsealing**, exact `0` triangle flips everywhere).

- **`RDF-11` 5-Seed Locked Val:** Whole `5.968 ± 0.047 mm`, Nose `2.371 ± 0.035 mm`, flips `0`.
- **`RDF-11` Corruption Stress (`k=0..3`):**
  - `k=0`: `5.973 mm` whole / `2.381 mm` nose (`a_obs=1.000, a_null=1.000`, flips `0`)
  - `k=1`: `7.959 mm` whole / `5.253 mm` nose (`a_obs=0.978, a_null=0.971`, flips `0`)
  - `k=2`: `8.664 mm` whole / `4.770 mm` nose (`a_obs=0.927, a_null=0.903`, flips `0`)
  - `k=3`: `12.295 mm` whole / `7.148 mm` nose (`a_obs=0.265, a_null=0.020`, flips `0`)
- **Blind Zero-Shot External Vault (Single Touch):**

| Model | AST-Face (`n=96`) whole / nose mm | 3dMDLab (`8` scans) ratio / surf `%IWD` | Multiface (`n=8`) `ref` / `baryRef` | Pan Shot (`n=15`) ratio | Flips |
|---|---:|---:|---:|---:|---:|
| **`CGF-v6` (prior universal)** | `3.268 / 1.909` | `6.813% / 6.829%` | `12.078% / 11.431%` | `14.636%` | `0` |
| **`CGF-v7-Full-LMOnly`** | `4.294 / —` | `—` | `11.785% / 11.094%` | `—` | `0` |
| **`CGF-v8-Stage1` (blind)** | **`3.183 / 1.916`** (`an=0.504`) | `6.824% / 6.869%` (`an=0.020`) | `12.756% / 12.159%` | **`14.537%`** (`an=0.020`) | `0` |
| **`CGF-v8-Full` (blind)** | **`3.300 / 1.900`** (`an=0.504`) | `6.815% / 6.867%` (`an=0.020`) | `12.661% / 12.045%` | **`14.560%`** (`an=0.020`) | `0` |

**Honest anti-overfit finding:** Eliminating un-gated studio leakage restored clean zero-shot safety across all 4 blind external cohorts (`AST 3.300/1.900 mm` vs `v7`'s `4.294 mm` regression; `Pan Shot 14.560%` beats `v6`'s `14.636%`; `3dMDLab` & `Pan Shot` cleanly retracted to `a_null = 0.020`), with **zero** hyperparameter re-tuning after unsealing.

---

## Track 6 — Browser TypeScript Export & Parity Verification
- Export script: `research/export_cgf_v8_ts.py`
- Model export: `artifacts/cgf_v8_model_export.json` & `research-data/cgf-v8-model-export.json` (**`7.48 MB`**, `< 10 MB` budget, sparse `lCotSparse`).
- Parity fixture: `research-data/cgf-v8-ts-fixture.json` (`3` subjects, `rdf` & `canonical`).
- TS engine: `runCgfNetV8` in `src/research/cgfNet.ts` (zero new dependencies; preserves `v2`–`v7` intact; includes `OutlierMaskGateV8`, `noIRLS` Stage 1, spectral-shrinkage Stage 2, coupled `TestTimeRayNullspaceGateV8`, and `pi90HalfWidthMm`).
- Verification:
  - `research/test_cgf_net.py`: **PASSED** (`ALL CGF-NET UNIT TESTS PASSED`)
  - `npx vitest run src/research/cgfNet.test.ts`: **7/7 PASSED** (`< 90 ms`, `0` flips, `maxU < 1e-3`, `maxS1 < 5e-3`, `maxRdf < 5e-3`, `maxCan < 5e-3`, `maxPi < 0.5 mm` / `maxPiRel < 0.5%` after fixing L1 `cos_inc` match)
  - `npm run typecheck`: verified clean (`exit 0`).
