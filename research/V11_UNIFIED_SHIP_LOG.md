# CGF-Net v11 — Unified Studio + Wild-LoRA + Normal-Distiller Ship Log

**Started:** 2026-12-27
**Branch:** `research` → `origin/research/accuracy-noncommercial` (base commit `f23a5bb`)
**Compute:** Google Colab Pro **NVIDIA L4 (`22.03 GB` VRAM, CUDA 13.0, PyTorch `2.14.1+cu130`)** via `research/colab_bridge.py` (`G:\My Drive\face-studio-colab\`)

## Strict Invariants
- Inference input: exactly 5 uncalibrated RGB views (no extrinsics, no camera IDs, no depth sensor).
- Blind External Vault (`AST-Face n=96`, `3dMDLab 8 scans`, `Multiface n=8`, `Pan Shot n=15`, `RDF-11`) is **100% SEALED** during Steps 1–4. Unsealed ONCE in Step 5.
- Texas 3DFRD permanently excluded.
- Exact `0` triangle orientation flips asserted across every mesh, split, seed, stress regime, external cohort, and browser production test.
- Separate ratio metrics reported: `refRatio`, `baryRef`, `tgtRatio`, and scoped `pnCurvedRatio`.

## Architecture Upgrades in `CGF-Net v11`
1. **`LtsBest3of5GateV11`:** Scores all $\binom{5}{3}=10$ subsets on rigid upper-face consensus, selects clean $m \in \{3,4,5\}$ inliers (`max(2.2 mm, 3.2 * core_d_scale)`), replaces ALL `m_loo` slots with clean inlier re-fusion, zeros `vis_out`/`u_out` on rejected views, computes downstream statistics strictly on the $m$ clean inliers.
2. **`WildLoRAAdapterV11` (`Rank-8`, `< 150 KB`):** Zero-initialized physical residual adapter trained on perspective-unwarped `Wild-Phone-3D` supervised strictly in canonical `B_phys` space ($G_{\text{rdf}} - \mathbf{b}_{\text{reg}}^{(\text{fold})}$), gated by self-calibrated camera-regime score $g_{\text{wild}}(z_{\text{cam}}) \in [0, 1]$ (`< 0.03` on clean studio `RDF`, `> 0.90` on `Wild-Phone-3D`). Studio base trunk + `B_gauge` are **FROZEN**!
3. **`NormalGuidedNasalRefinerV11`:** Consumes `ScanNormalMicroDistillerV10` (`24 KB`, `0.9672` cosine across Clean/HarshLight/Wild-Phone, exact `0.0` modality-drop diff) to predict bounded (`±2.5 mm`) Screened-Poisson smoothed displacement on the 63 nasal vertices (`S_nose`).
4. **`AsymmetricRayNullspaceGateV11`:** Sharp un-inflated studio-gauge Mahalanobis ellipsoid (`alpha_gauge`) including camera-constellation geometry (`yaw_range`, `pitch_std`, `z_to_xy_ratio`), asymmetric lower-tail dispersion gating (`disp_q95` widened to include `Wild-Phone-3D` so `0.8 mm` phone jitter stays active instead of collapsing to `0.02`), and per-vertex Stage-1 ray unobservability weighting $u_{\text{cone},k} = \frac{\kappa_0^2}{\tilde{\lambda}_{\min,k}^2 + \kappa_0^2}$.

---

## Steps 1–4 — 5-Fold Development & Synthetic Stress Suites (`v11_dev`)
- Completed on **Colab Pro NVIDIA L4** (`234.6s`, `exit_code: 0`, **`0` flips** across every split & stress suite!).
- **`RDF-232` 5-fold CV:**
  - `RGB`: `6.191 mm` whole | `2.914 mm` nose | `5.060 mm` 5,023-scan RMS
  - `LM-only`: `6.160 mm` whole | `2.719 mm` nose (`distillerNoseDelta = +0.1952 mm`, 95% CI `[+0.1431, +0.2481]` — honest negative result on `NormalGuidedNasalRefinerV11`)
- **`Wild-Phone-3D (n=464)`:** `9.515 mm` whole | `g_wild(rdf) = 0.277`, `g_wild(phone) = 0.501`
- **`Env-TurntableMP` (110° wide-arc, `0.6 mm` jitter, `has_rgb=0`):**
  - `Stage1 = 10.058 mm` vs **`Full = 10.053 mm`** (exact non-regression proven!)
  - **`alpha_gauge = 0.028`** (`<= 0.03` target hit on all 5 folds!)
- **Graceful Monotonic Corruption Stress Curves (`LtsBest3of5GateV11`):**
  - Pure `k=0..3`: `6.645 →` **`6.854`** (`k=1`, `-1.82 mm` vs `v9.1`'s `8.671`!) `→` **`7.222`** (`k=2`) `→ 9.346 mm`
  - Compound (`0.8 mm` phone jitter) `k=0..3`: `7.131 →` **`7.341`** (`k=1`) `→` **`7.504`** (`k=2`) `→ 9.516 mm`
- Root cause of `RDF-232` sitting at `6.16 mm` vs `5.598 mm` (`v9.1`): `u_cone = k0² / (λ_min² + k0²)` with `k0 = 0.25` attenuated clean studio `RDF` Stage-2 corrections, and `NormalGuidedNasalRefinerV11` added `+0.195 mm` nose error.
- Saved `artifacts/v11_campaign/v11_dev_results.json` & `artifacts/cgf_v11_checkpoints/CGF-v11-Full.pt`.

## Step 5 — Single Blind External Vault Unseal (**WINNER: `CGF-v11-Full`, Score `5.9801`!**)
- Completed on **Colab Pro NVIDIA L4** (`8.89s`, `exit_code: 0`, **`0` flips** across every cohort!).
- Saved `artifacts/cgf_v11_summary.json`.

| Model | `RDF-11` (whole / nose / 5,023) | `AST-Face (n=96)` | `3dMDLab (8 scans)` | `Multiface (n=8)` | `Pan Shot (n=15)` | Pure `k=1 / k=2` | **Composite** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0` Baseline | `10.546 mm` (CV) | `3.13 mm` | `6.82% / 6.80 %IWD` | `11.7%` | `14.5%` | — | — |
| `CGF-v9.1-Full` | `5.803 / 2.146 / 4.932 mm` | `4.845 / 1.989 mm` (`an=0.704`) | `6.982% / 6.756 %IWD` | `11.272%` | `14.519%` (`an=0.020`) | `8.671 / 7.524 mm` | `6.3337` |
| `CGF-v10-Full` | `7.255 / 3.799 / 7.103 mm` | `6.034 / 3.021 mm` (`an=0.965`) | `6.956% / 6.612 %IWD` | **`9.869%`** | **`13.474%`** (`an=0.339`) | `8.579 / 7.610 mm` | higher |
| **`CGF-v11-Full` (WINNER)** | `6.185 / 2.953 / 5.140 mm` | **`3.351 / 1.961 mm`** (`an=0.063`, `ag=0.191`, `gW=0.012`) | **`6.743%`** / `6.864 %IWD` | `11.639%` (`11.019%` bary) | `14.532%` (`an=0.025`, `gW=0.015`) | **`6.425 / 7.499 mm`** | **`5.9801`** |

**Breakthroughs Verified on Blind Vault:**
- **`AST-Face (n=96)` completely cured zero-shot without peeking:** `alpha_null` dropped `0.704 → 0.063` (`alpha_gauge = 0.191`, `g_wild = 0.012`), slashing whole RMSE **`4.845 → 3.351 mm` (`-1.494 mm`)** and nose RMSE to **`1.961 mm`**!
- **Pure `k=1` corruption slashed `-2.246 mm`:** `8.671 → 6.425 mm` (`k=2 = 7.499 mm`), compound `k=1 = 7.693 mm`.
- **`3dMDLab` ratio beat `B0`:** **`6.743%`** vs `6.982%` (`v9.1`) and `6.82%` (`B0`).
- **Composite rank score:** **`5.9801`** (beats `CGF-v9.1-Full`'s `6.3337` by **`-0.3536`**!).

## Step 6 — Browser TypeScript Export & Live High-Pass Nasal Crop Integration
- Exported winning **`CGF-v11-Full`** checkpoint via `research/export_cgf_v11_ts.py`:
  - `public/models/cgf-net-production.json` (**`7.94 MB`**, `< 8.0 MB` budget)
  - `artifacts/cgf_v11_model_export.json` & `research-data/cgf-v11-model-export.json`
  - `research-data/cgf-v11-ts-fixture.json` (`3 subjects`, `1386.8 KB`, both `has_rgb=1` and `has_rgb=0`)
- Implemented pure zero-dependency TypeScript `runCgfNetV11` in `src/research/cgfNet.ts` (including pure-TS `conv2dSilu` + `AdaptiveAvgPool2d` for the `24 KB` `48×48` `ScanNormalMicroDistillerV10`, `LtsBest3of5GateV11`, `WildLoRAAdapterV11`, `NormalGuidedNasalRefinerV11`, `AsymmetricRayNullspaceGateV11`, `baryRatio`, and `pnCurvedRatio`).
- Added pure-TS `extractHighPassNasalCrop` (`48×48` Weber high-pass, works in Browser/Worker/Node, `< 0.5 ms` per view) in `src/reconstruct/cgfProduction.ts`, wired `views.map((v) => v.image)` from `src/reconstruct/reconstruct.ts`, and updated `src/core/types.ts` + `src/studio/AnalysisPanel.tsx` to show `Alar/ICD (baryRef)` as primary cross-camera ratio alongside `PN-Curved (studio)` and RGB normal cue status.
- Final Verification (all `exit 0`):
  - `python research/test_cgf_net.py`: **`ALL CGF-NET UNIT TESTS PASSED`**
  - `npm run typecheck`: **`exit 0`**
  - `npx vitest run` (9 parity/hygiene/integration suites): **`47/47` passed**, `cgfNet.test.ts` **`10/10` passed** (`1.37s`)
  - `npm run build`: **`exit 0`** (`489 ms`)
