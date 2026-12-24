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
| UVFaceFusion | AST-Face, 96 matched subjects | 6.565% |
| UVFaceFusion + fold calibration | AST-Face, 96 matched subjects | 3.211% |
| VGGTFace | AST-Face, 96 matched subjects | 27.343% |
| MICA five-mesh mean | AST-Face, 97 subjects | 12.937% |
| RealDenseFace UVFaceFusion baseline | Corrected 13-subject studio-rig pilot | 7.545% |
| RealDenseFace local-patch endpoint refiner | Corrected 13-subject LOSO; -0.171 pp vs UVFaceFusion, CI crosses zero | 7.374% |

The AST-Face learned shape correction reduced mean landmark-mesh error from
5.214 mm to 1.616 mm. The ratio-aware endpoint ablation reduced nasal-width /
inner-eye-width MAPE from 17.550% to 3.706% under nested subject holdout.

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
endpoint correction protocol. It predicts endpoint offsets from permutation-
invariant cross-view residuals and measures the final anatomical ratio from the
corrected 3-D endpoints. The contribution includes explicit negative transfer
analysis: AST-trained calibration does not automatically generalize to real
photos.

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

For the model selection decision and next trainable architecture, see
`docs/MODEL_SELECTION_AND_NEXT_DESIGN.md`.
