# Frozen regional landmark weighting audit

## Question

Does reducing the influence of the nose-wing landmarks in the five-view fit
improve the nose-width / inner-eye-width ratio on real photos?

## Frozen candidate

The setting `nose=0.5, eyes=1` was selected on AST-Face's subject-held-out
folds (14.182% ratio MAPE across 97 subjects, excluding subject 90). The weight
was then locked. This audit applies that same setting to stored five-photo
replays and compares it with the original Face Studio five-view photo setting.
The only changed input is a 0.5 multiplier for landmark indices 129 and 358;
eye landmark weights stay at 1. The production reconstruction path is not
changed by this experiment.

## Results

| Held-out cohort | Subjects | Face Studio MAPE | Frozen weighted MAPE | Paired change | Paired subject bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|
| Pan Shot final | 9 | 16.338% | 15.992% | -0.346 pp | [-0.476, -0.193] |
| Pan Shot fresh | 6 | 13.139% | 13.815% | +0.677 pp | [-0.478, +1.566] |
| Combined, disjoint subjects | 15 | 15.058% | 15.121% | +0.063 pp | [-0.430, +0.585] |
| Multiface replay | 8 | 12.230% | 10.426% | -1.805 pp | [-3.867, +0.515] |

The frozen setting helped 8/9 subjects in Pan Shot final but only 1/6 in the
fresh cohort. Pooling the two independent Pan Shot sets removes the apparent
gain. The Multiface point estimate is encouraging, but its interval also
crosses zero. The best setting in a post-hoc Pan Shot grid was `nose=1,
eyes=1.5`; that value is not a valid selected result because it was chosen
after examining Pan Shot errors.

## Decision

This is not a reliable cross-cohort improvement. Keep the weight as a research
ablation and do not enable it in production. The result supports a narrower
research question: whether a learned, subject-independent regional weight can
be estimated from a larger scan-supervised training set and remain stable
across phone capture cohorts.

## Reproduction

With the repo dependencies installed, run:

```powershell
$env:FACE_STUDIO_PAN_REGIONAL_EVAL = '1'
npm exec vitest run src/research/panShotRegionalWeights.run.test.ts -- --reporter=dot
Remove-Item Env:FACE_STUDIO_PAN_REGIONAL_EVAL
```

The script writes `research-data/pan-shot-final/regional-weight-results.json`
and `research-data/pan-shot-fresh/regional-weight-results.json`, including
per-subject predictions and deterministic paired bootstrap intervals.

## Pose-aligned weighting follow-up (current worktree)

Code inspection found that `landmarkWeights` affected the per-vertex shape solve but were not included in the per-view robust pose alignment. I changed the alignment weights to use the same per-landmark information multiplier. This keeps the meaning of the research option consistent across both solve stages. With weights omitted, the production/default path is numerically unchanged: the frozen AST baseline remains 14.200687% MAPE.

Rerunning the AST regional-weight sweep on the updated implementation selected `nose=1, eyes=0.5` by MAPE at 14.175580%, only 0.025107 percentage points better than the unweighted baseline. The AST-selected nose-only setting (`nose=0.5, eyes=1`) scored 14.181410%.

The nose-only setting was then replayed on the independent phone cohorts. It changed Pan Shot final MAPE from 16.338% to 15.992% (delta -0.346 pp; 95% bootstrap CI [-0.476, -0.193]) but changed Pan Shot fresh from 13.139% to 13.815% (+0.677 pp; CI [-0.478, +1.566]). This repeats the capture-cohort inconsistency after the alignment fix. Do not enable regional landmark weighting as a general setting; it remains an experimental API.

Reproduce in PowerShell with `$env:FACE_STUDIO_RATIO_EVAL='1'; npm exec vitest run src/research/fivePhotoRatio.run.test.ts`, then `$env:FACE_STUDIO_PAN_REGIONAL_EVAL='1'; npm exec vitest run src/research/panShotRegionalWeights.run.test.ts`. The latter rewrites the per-cohort result JSON under `research-data/`.


A rerun of Multiface on the pose-consistent implementation reproduced its previous mixed point estimate: 12.230% production MAPE versus 10.425% with the AST-selected nose-only weights across eight subjects, paired change -1.805 pp (95% subject-bootstrap CI [-3.888, +0.522], 6/8 subjects improved). Cohort deltas were -2.695 pp on holdout, -5.114 pp on expansion, +3.211 pp on fresh-v1, and -2.622 pp on fresh-v2 (two subjects each). This is still too small and heterogeneous to support a general improvement.

## Geometry transfer to 3dMDLab

I also applied the frozen AST-selected nose weight (0.5 for landmarks 129/358; eye weights 1) to the exact two-view 3dMDLab detections. The unweighted replay matched each saved Face Studio mesh exactly (maximum coordinate difference 0 cm), confirming the baseline inputs and evaluator. Scans were excluded from reconstruction and selection; the evaluation uses four independent subjects with two registered scan captures each and seven-point non-nasal alignment.

Regional weighting changed ratio MAPE from 6.824% to 7.014% (candidate minus Face Studio +0.190 percentage points; subject-bootstrap 95% CI [+0.067, +0.261], all four subjects worse). Nose surface error was essentially unchanged (8.14624 to 8.14602 %IWD; delta -0.00022, CI [-0.00109, +0.00056]); central-face surface error was also essentially unchanged (21.01024 to 21.00972 %IWD; delta -0.00052, CI [-0.00134, +0.00031]). The change therefore provides no geometry gain and slightly harms the ratio on this small external cohort.

Reproduce with `node research/run_3dmdlab_regional_weight_transfer.mjs` and `python research/score_3dmdlab_regional_weight_transfer.py`. Outputs: `research-data/3dmdlab-regional-weight-transfer-predictions.json` and `research-data/3dmdlab-regional-weight-transfer-score.json`.
