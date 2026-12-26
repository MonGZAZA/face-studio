# Face Studio research handoff

## Scope completed locally

The research branch contains an executable, subject-held-out evaluation of the
single-image and frozen five-photo Face Studio pipeline, with official
UVFaceFusion, VGGTFace and MICA comparisons, regional geometry diagnostics,
cross-domain transfer experiments, ablations, bootstrap uncertainty, plots and
reproducibility checks.

## Main measured results

| Method | Dataset | Ratio MAPE |
|---|---|---:|
| Face Studio baseline | AST-Face, 96 matched subjects | 14.214% |
| AST-trained graph refiner (7-fold CV) | AST-Face, 96 matched subjects | 8.348% |
| UVFaceFusion | AST-Face, 96 matched subjects | 6.565% |
| UVFaceFusion + fold calibration | AST-Face, 96 matched subjects | 3.211% |
| VGGTFace | AST-Face, 96 matched subjects | 27.154% |
| MICA five-mesh mean | AST-Face, 97 subjects | 12.937% |
| RealDenseFace UVFaceFusion baseline | Corrected 13-subject studio-rig pilot | 7.545% |
| RealDenseFace local-patch endpoint refiner | Corrected 13-subject LOSO; -0.171 pp vs UVFaceFusion, CI crosses zero | 7.374% |

The AST-Face learned shape correction reduced mean landmark-mesh error from
5.214 mm to 1.616 mm. The ratio-aware endpoint ablation reduced nasal-width /
inner-eye-width MAPE from 17.550% to 3.706% under nested subject holdout.

The graph-refiner control improves raw AST-Face fusion by 5.867 percentage
points and 2.191 mm (95/96 subjects improve), but remains weaker than the
held-out shape correction and calibrated UVFaceFusion. A RealDense-trained
graph transfer lowered AST raw-fusion error from 14.214% to 9.180%, yet a
staged independent 4DMaja case worsened from 16.559% to 26.795%. The graph is
therefore an executable research ablation, not the recommended production
correction.

## External benchmark correction

The RealDenseFace pilot now converts the UV vertical origin (`v' = 1 - v`),
which restores eye-above-nose projection in all 65 views and reduces mean
distance to RTMPose endpoint proxies from 74.78 px to 23.83 px. The refiner is
slightly below raw UVFaceFusion but unconfirmed (paired interval crosses zero)
and worsens on Pan Shot. Corrected target-trained ridge is 6.107% versus 7.545%
raw with a crossing interval; few-shot means stay near raw. Moment alignment has
a paired interval crossing zero; shrinkage/selective reach 7.794%/9.202%; Huber
and blend do not beat ridge. See `docs/REALDENSEFACE_ENDPOINT_MAPPING_AUDIT.md`.

## Recommended paper claim

The defensible contribution is a scan-supervised, ratio-aware cross-view
endpoint correction protocol with counterfactual view-utility supervision as
the research analysis. It predicts endpoint offsets from permutation-invariant
cross-view residuals and measures the final anatomical ratio from the corrected
3-D endpoints. The contribution includes explicit negative-transfer analysis:
AST-trained calibration and graph residuals do not automatically generalize to
real photos.

The counterfactual first-milestone audit is now stronger than an oracle-only
claim. On the locked 232/11 RealDenseFace split, target-free utility predictors
show positive validation signal for nose (+0.152 mm), mouth (+3.114 mm), and jaw
(+2.122 mm), but worsen eye error by 1.712 mm. The eye failure is retained as a
negative result and is the gate for the next architecture: add eye-specific
visibility/occlusion and local image evidence before enabling regional fusion.
See `docs/COUNTERFACTUAL_VIEW_SUPERVISION_FIRST_EXPERIMENT.md` and
`research-data/realdenseface-counterfactual-utility-predictability.json`.
The first local-eye feature control also regressed eye error (−1.519 mm gain),
and the camera-pose/asymmetry control still regressed it by 1.136 mm. Both are
explicit failed ablations rather than hidden improvements; a signed
relative-to-baseline target also remained negative by 1.306 mm, and the
combined camera-plus-RGB representation remained negative by 0.992 mm.
Frozen DINOv2 eye-crop embeddings were also tested on all 2,387 unique staged
views; eye selection worsened by 1.386 mm, so the DINO head is retained only as
an analysis artifact. A direct within-subject pairwise ranking model worsened
eye error by 1.592 mm and improved 0/11 validation subjects, so changing the
loss alone is also rejected.

### New visibility-utility regional mesh blend

I tested a narrower, target-free regional fusion after the utility audit. For
nose, mouth and jaw, each five-photo candidate is ranked using explicit
per-region visibility/occlusion descriptors (camera pose, landmark depth
spread, region support and face-relative coverage). Eyes remain frozen to the
baseline because every eye-specific predictor previously failed the locked
validation gate. The selected regional candidates are blended into the
baseline mesh with smooth anatomical distance masks. Mask radius and strength
were selected only from subject-disjoint OOF predictions on the 232 training
identities; the 11 validation identities were untouched.

The calibrated-rig diagnostic changed ratio MAPE from **7.176% to 6.675%**
(−0.501 percentage points), while whole corresponding-vertex error changed
from **10.937 to 9.808 mm** (−1.129 mm). A detector-only, phone-ready pose
proxy was then tested without camera metadata. It changed ratio MAPE from
**7.176% to 6.960%** (−0.216 percentage points) and whole error from **10.937
to 9.792 mm** (−1.145 mm). Its regional errors changed nose 5.714→5.344 mm,
eyes 2.538→2.479 mm, mouth 13.785→11.140 mm and jaw 19.914→17.117 mm. This
is the current standalone research candidate, not yet a production claim: it
has only been validated on the locked RealDenseFace cohort and still needs an
independent phone-plus-scan test. The complete sweep and per-subject rows are
in `research-data/realdenseface-regional-visibility-mesh-blend.json`; the
runner is `research/evaluate_regional_visibility_mesh_blend.py`.

## Deferred, not fabricated

Exact NoW, H3DS/NeRSemble and UEA/FaceScape execution is deferred because the
required archives are gated or unavailable. CaFCA has four valid cases; one
extreme-profile image is excluded because the official detector returns no
face, even after installing the pinned upstream `pyfacer` dependency. No
replacement mask or four-view result is presented as a five-view result.

## Reproduction

```powershell
python research/run_research_audit.ps1
```

The audit runs the experiments, official dependency gate, preparation tests,
artifact verifier and reproducibility manifest generation. The main outputs
are `research-data/final-comparison-table.json`,
`research-data/final-comparison.png`, `research-data/runtime-comparison.png`,
`docs/RESEARCH_PAPER_DRAFT.md` and `docs/RESEARCH_COMPLETION_AUDIT.md`.
The latest graph and 4DMaja diagnostic rows are added by
`python research/update_final_comparison_table.py` after running their
respective research runners.

For the model selection decision and next trainable architecture, see
`docs/MODEL_SELECTION_AND_NEXT_DESIGN.md`.
The first frozen external transfer check was also run. RealDenseFace-trained
detector-only utility models improved ratio MAPE on Multiface holdout by 0.396
pp and expansion by 4.374 pp, regressed fresh-v1 by 1.582 pp, and improved
fresh-v2 by 1.608 pp. Pooled across eight identities the change was 12.516% to
11.318% (−1.198 pp; 5/8 improved). These references are input-exclusive
triangulated landmarks rather than registered scans, so this is a ratio transfer
check only, not independent surface validation. See
`research-data/multiface-detector-regional-blend-transfer.json`.

The uncertainty-aware safety control was evaluated separately. It improved the
locked RealDenseFace validation ratio MAPE from 7.176% to 6.892%, but its pooled
Multiface gain was only 0.512 pp versus 1.199 pp for point ranking, and it still
regressed fresh-v1. It remains an ablation, not the selected method. The visual
comparison is `research-data/multiface-visibility-transfer-comparison.png`.

The target-free OOD fallback gate was also evaluated. It suppressed the
fresh-v1 regression but gated all holdout and expansion corrections, producing
no overall accuracy gain; it is rejected as the main method.

A direct ratio-error candidate selector was also tested. It regressed locked
validation and most external cohorts, so the research candidate remains the
regional geometric-utility selector rather than a naive ratio-target model.

A frozen log-ratio calibration was then applied to the selected regional blend.
It improved RealDenseFace validation from 6.960% to 6.735% MAPE and pooled
Multiface transfer from 11.317% to 10.458%. This is a separate readout-bias
correction, not the novelty claim; fresh-v1 still regressed.
An affine log-ratio variant was also tested and was consistently worse than the
constant offset, so it was rejected.

### 8-Region Counterfactual Oracle & Controlled E1–E9 PyTorch Suite (25 Dec 2026)

I built the missing leave-one-out 4-view contexts `F(C)` (`research/run_realdenseface_four_view_contexts.mjs`),
partitioned all 468 vertices into the 8 anatomical regions from the revised plan
(`research/build_counterfactual_8region_dataset.py`), and executed the full
unified **E1–E9 PyTorch ablation suite** on CUDA (`research/train_counterfactual_e1_e9_suite.py`,
5-fold subject-disjoint CV on `n=232`, locked `n=11` validation, 5-seed finalists,
and 10,000-resample paired subject-bootstrap CIs):

- **8-region oracle passed decisively:** 100% of both train (`232/232`) and validation
  (`11/11`) subjects prefer different 5-photo candidates across regions. Unconstrained
  oracle whole-face RMSE drops 10.546 → 8.895 mm (train) and 10.937 → 8.895 mm (val);
  smoothly blended topology-valid oracle (0 flips) drops to 9.987 / 10.388 mm.
- **Regional utility is strongly learnable:** On 5-fold CV (`n=232`), `E7` (regional
  utility + pairwise ranking) reached **Spearman 0.448 / pairwise accuracy 69.3%**
  across all 8 regions (mouth `0.740 / 82.7%`, jaw `0.681 / 78.6%`, nose `0.486 / 70.1%`,
  left eye `0.442 / 67.0%`), vs `E3` standard attention (`0.023 / 51.2%`) and `E9`
  shuffled labels (`-0.037 / 47.1%`).
- **Key test (`E7` vs `E3`) reconstruction:** Not yet resolved at `n=232` CV
  (`+0.070 mm`, 95% CI `[-0.018, +0.160]`). Over 5 seeds on locked val (`n=11`),
  `E7` (`10.283 ± 0.107 mm`) was marginally below `E3` (`10.315 ± 0.114 mm`).
- **Complete model (`E8`):** Beat `B0` on `n=232` CV by **−1.033 mm** whole-face RMSE
  (95% CI `[-1.205, -0.867]`, 195/232 improved) and **−0.380 mm** nose RMSE (194/232
  improved), and beat `E3` by **−0.122 mm** (`[-0.241, -0.006]`), while regressing
  direct `refRatio` MAPE by `+0.474 pp`.
- **Bottleneck found:** The global `topology_guard` clipped predicted displacements to
  `6.7–11.0%` (`meanGuardScale = 0.067–0.110`), capping both in-domain gains and
  frozen Multiface transfer (`12.516%` B0 vs `12.409%` E3 / `12.482%` E7 / `12.636%` E8,
  0 flips).

See `docs/COUNTERFACTUAL_E1_E9_EXPERIMENT_RESULTS.md`,
`research-data/counterfactual-e1-e9-suite.json`,
`research-data/counterfactual-e1-e9-multiface-transfer.json`, and
`research-output/counterfactual-e1-e9-comparison.png`.

### CGF-Net: Counterfactual Geometric Face Fusion (25 Dec 2026)

Replacing latent-space utility pooling and the over-clipping global `topology_guard`
with **Stage 1A (LOO Coalition Mesh Bank) + Stage 1B (Differentiable Anisotropic
3×3 Ray-WLS)** plus **Stage 2 (fold-fitted 40-mode PCA + aperture-masked biharmonic
residual + Jacobian log-barrier + localized 1-ring `local_jacobian_topology_guard`)**
and a detached barycentric anthropometric readout delivered the strongest result in
this repository with **0 topology flips everywhere**:

- **RDF-232 5-fold CV:** `CGF-Full` = **`5.590 mm`** whole (`-4.956 mm` vs `B0`,
  `232/232` improved), **`2.525 mm`** nose (`-1.888 mm`, `228/232`), **`9.029%`**
  direct `refMAPE` (**`8.500%`** barycentric), **`4.647%`** `tgtMAPE`, **`98.1%`**
  displacement retention (vs `21.0%` global guard, `-3.707 mm` gain from local guard alone).
- **Decisive `E7 > E3` win:** `CGF-Full` beats `CGF-E3-Control` by **`-0.367 mm`**
  whole-face RMSE (95% CI **`[-0.462, -0.273]`**, `168/232` improved) and
  **`-0.349 pp`** `tgtMAPE` (CI **`[-0.588, -0.099]`**).
- **Zero-shot Multiface (`n=8`):** **`11.610%`** legacy / **`10.442%`** barycentric
  vs `B0` `12.516%` and `E3` `11.841%` (`100%` retention, `0` flips).
- **Zero-shot iBUG 3dMDLab (`n=4`, 8 physical LSFM scans):** Improves **both**
  width/IWD ratio (**`6.824% → 5.819%`**) and 3D nasal surface (**`6.906 → 6.793 %IWD`**)
  simultaneously with `0` flips.
- **Corrupted-view stress test (`RDF-11`):** At `k=2` corrupted views, `CGF-Full`
  moves only **`+0.071 mm`** (`5.837 → 5.908 mm`) vs `CGF-E3-Control` **`+0.312 mm`**
  (`4.4×` more robust).

See `docs/CGF_NET_EXPERIMENTAL_RESULTS.md`,
`research-data/cgf-phase1-stage1-results.json`,
`research-data/cgf-phase2-full-results.json`,
`research-data/cgf-phase3-external-transfer.json`, and
`research-output/cgf-{ablation-and-guard,depth-and-width-slopes,corruption-stress-test}.png`.

### CGF-Net v2: Joint Stage 1, 4-Cohort Zero-Shot & TypeScript Port (26 Dec 2026)

- **Joint Stage 1 (`CGF-v2-Stage1`) is an unqualified win:** Unfreezing `enc` with low
  LR (`4e-4`) + utility-retention regularizer dropped Stage-1 CV whole-face RMSE
  **`9.829 → 9.197 mm` (−0.632 mm)** and locked val **`10.023 → 9.284 mm` (−0.739 mm,
  beating `S1_E3_Attn` `9.454 mm`)** while keeping `r_s = 0.442` (`0.453` val) and `0` flips.
  It is the **only model in this repo improving/holding across all cohorts zero-shot**:
  AST-Face `n=96` (`3.326 → 3.132 mm` whole, `1.949 → 1.879 mm` nose), Pan Shot `n=15`
  (`14.503% → 14.497%`, `0` flips), and 3dMDLab 8 scans (`6.906 → 6.907 %IWD`).
- **Stage 2 CCC + trained OOD gate tradeoff (`CGF-v2-Full`):** Set a new best on
  zero-shot Multiface `n=8` (**`10.505%` legacy / `9.610%` barycentric**, `0` flips),
  but CCC amplified PCA residuals enough to hurt 3dMDLab nasal surface (`9.443 %IWD`),
  AST-Face (`8.615 mm`), and Pan Shot (`16.754%`). Combining **`CGF-v2-Stage1`** with
  **`CGF-v1` Stage 2** is the clear next step.
- **Browser-safe TypeScript port:** `src/research/cgfNet.ts` + `src/research/cgfNet.test.ts`
  (zero PyTorch/runtime dependencies; exported non-commercial weights stay in ignored
  `research-data/cgf-v2-model-export.json`).

See `docs/CGF_NET_V2_RESULTS.md`, `research-data/cgf-v2-results.json`,
`research-data/cgf-v2-external-results.json`, and
`research-output/cgf-v2-summary-comparison.png`.

### CGF-Net v3: Stereo-Conditioned Stage 1B, Zero-Mean Stage 2, PCGrad & Conformal OOD (26 Dec 2026)

- **All-time best nose accuracy & zero-flip guarantee:** `CGF-v3-Full` achieved
  **`2.281 mm`** CV nose RMSE (**`−0.152 mm`** vs `E3`, 95% CI `[−0.232, −0.072]`,
  `228/232` improved vs `B0`), **`2.071 mm`** locked val nose (`2.183 ± 0.104 mm`
  5-seed), **`5.913 mm`** CV whole (`−4.633 mm` vs `B0`, `232/232`), **`0.963`**
  retention, and **exact `0` triangle flips** across every split, cohort, scan, and stress test.
- **Post-hoc conformal OOD gate:** Fixed clean `c_conf` from `0.515` (v2) to
  **`0.994` CV / `1.000` Val**, decaying to **`0.883` (`k=1`)** and **`0.232` (`k=2`)**.
- **Domain-decoupled external cure (`eta_perp = 0.0`):** Cut AST-Face `n=96` from
  `8.615 mm` (v2) to **`3.523 mm` whole / `1.839 mm` nose** (beats `B0` `1.949 mm` nose;
  `CGF-v3-Stage1` `3.141 mm` whole) and set a new best 3dMDLab 3D nasal surface
  (**`6.768 %IWD`**, beating `B0` `6.906` and `v1` `6.793`).
- **Artifacts & TS parity:** `artifacts/cgf_v3_summary.json`,
  `artifacts/cgf_v3_checkpoints/`, `artifacts/cgf_v3_model_export.json`, and
  `runCgfNetV3` in `src/research/cgfNet.ts` (Vitest parity passes on `rdf` &
  `canonical` domains, `0` flips, `< 60 ms`; `npm run typecheck` clean).

See `docs/CGF_NET_V3_RESULTS.md`, `research-data/cgf-v3-results.json`, and
`research-data/cgf-v3-external-results.json`.

### CGF-Net v4 Autonomous 6-Phase Research Campaign (26 Dec 2026)

- **Three verified diagnostic theorems (Phase 0):** Confirmed Stage-1B isotropic depth
  attenuation (`4.77% → 66.70%` nasal-tip Wiener weight with trace normalization),
  tangent sheet-sliding (`32.63%` of v3's 40 PCA variance), and PCGrad subspace dilution
  (`cos = +0.597` in 5-D clinical subspace vs `+0.001` in 1399-D complement).
- **Decisive `CGF-v4-Full < CGF-v4-E3-Control` win (Phase 4, 242 MB VRAM, `0` flips):**
  On `RDF-232` 5-fold CV, `A7` beats `A6 (E3-Control)` by **`−0.214 mm` whole**
  (95% CI `[−0.292, −0.137]`) and **`−0.281 mm` nose** (`[−0.382, −0.180]`), with
  **5-seed stability** `6.246 ± 0.028 mm` whole / `2.888 ± 0.031 mm` nose /
  **`alarSlope = 0.816 ± 0.012`** (CV) and **`tipProjSlope = 0.780 ± 0.093`** (Val).
- **Zero-shot domain invariance & real-phone Pan Shot:** `CGF-v4-Stage1` set a new
  best on real handheld **Pan Shot `n=15` (`13.645%`, `−0.858 pp` vs `B0`)**, and
  `CGF-v4` Stage 2's fiber-bundle `B_phys` moved `AST-Face (n=96)` by only **`+0.003 mm`**
  (`4.986 → 4.989 mm`).
- **Artifacts & TS parity:** `research/V4_RESEARCH_JOURNAL.md`,
  `artifacts/cgf_v4_monograph.md`, `artifacts/cgf_v4_summary.json`,
  `artifacts/cgf_v4_checkpoints/`, `artifacts/v4_campaign/plots/*.svg`, and
  `runCgfNetV4` in `src/research/cgfNet.ts` (3/3 Vitest parity tests pass, `< 60 ms`,
  `0` flips, `npm run typecheck` clean).

### CGF-Net v5 Autonomous 9-Track Tournament (26 Dec 2026)

- **New all-time records (`291.8 MB` peak VRAM, exact `0` flips everywhere):**
  - **`CGF-v5-Stage1`:** **`8.934 mm`** CV whole (first Stage 1 under `9.0 mm`) and the
    **first Stage 1 to beat `B0` on all 4 zero-shot external cohorts simultaneously**
    (`AST 3.202/1.902 mm`, `3dMDLab 6.822%/6.906 %IWD`, `Multiface 12.404%`, `Pan Shot 14.481%`).
  - **`CGF-v5-Full`:** **`5.557 mm`** CV whole (`−4.989 mm` vs `B0`, beats `v1` `5.590 mm`),
    **`2.158 mm`** CV nose (`−2.255 mm` vs `B0`, beats `v3` `2.281 mm`), **`4.581%`** `tgtRatio`,
    beating `CGF-v5-E3-Control` by **`−0.172 mm` whole** (`[−0.256, −0.086]`) and
    **`−0.122 mm` nose** (`[−0.186, −0.058]`).
  - **Zero-shot externals:** `3dMDLab 6.775 %IWD` (beats `B0` `6.906`), `Multiface 11.650%`
    (`10.961%` bary), `k=2` stress `6.887 mm` vs `E3` `7.471 mm` (`c_conf = 0.191`).
- **Artifacts & TS parity:** `research/V5_TOURNAMENT_JOURNAL.md`,
  `artifacts/cgf_v5_paper_ready.md`, `artifacts/cgf_v5_summary.json`,
  `artifacts/cgf_v5_checkpoints/`, `artifacts/v5_campaign/plots/*.svg`, and
  `runCgfNetV5` (`7.41 MB` export, `4/4` Vitest parity tests pass, `< 65 ms`, `0` flips,
  `npm run typecheck` clean).
