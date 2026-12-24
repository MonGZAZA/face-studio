# Axis-specific landmark uncertainty ablation

## Question

Does retaining RTMPose's separate horizontal and vertical SimCC peak spreads
improve the five-view 3-D endpoint triangulation used for the nasal-width /
inner-eye-width ratio?

## Method

For each of the four ratio endpoints in each photo, compute the horizontal and
vertical RTMPose SimCC spread around its argmax. Fit the endpoint by robust
reprojection, weighting x and y residuals separately. The anisotropy parameter
`alpha` interpolates between one geometric-mean uncertainty for both axes
(`alpha = 0`) and the full horizontal/vertical spreads (`alpha = 1`).

The first implementation used full-vector SimCC variance and found spreads
above the 20-bin clamp on every endpoint, so all weights collapsed to the same
isotropic value. That measurement was invalid for this model's broad
low-probability tails. The frozen experiment instead estimates peak spread
within a fixed +/-16-bin window around the argmax. This avoids tail saturation
and makes the axis-specific weights distinct.

Alpha is selected from `{0, 0.25, 0.5, 0.75, 1}` using the existing fixed
subject-held-out AST-Face folds. Each held-out fold's multiplicative ratio
calibration is fitted on its training subjects only. For Pan Shot, alpha and
the scalar calibration are frozen from all AST-Face subjects before external
scoring.

## Results

| Alpha | AST-Face held-out MAPE | Pan Shot after AST calibration |
|---:|---:|---:|
| 0.00 (isotropic) | 3.6730% | 24.1928% |
| 0.25 | 3.6687% | 24.2041% |
| 0.50 | 3.6642% | 24.2155% |
| 0.75 | 3.6598% | 24.2271% |
| 1.00 (anisotropic) | 3.6561% | 24.2388% |

The AST subject-bootstrap difference for alpha 1 versus isotropic was -0.0170
percentage points (95% CI [-0.0290, -0.0048]). This is statistically
detectable in the 96 held-out subjects but practically very small. On the
nine-subject Pan Shot cohort, alpha 1 was 0.0460 points worse than isotropic
(paired bootstrap 95% CI [0.0065, 0.0842]). The calibrated anisotropic result
also remained behind the separately evaluated calibrated UVFaceFusion
baseline (22.7893%) and the original Face Studio readout (16.3379%).

## Decision

Do not adopt axis-specific RTMPose uncertainty weighting. It yields a tiny
within-domain gain and a small external regression, and it does not beat the
stronger ratio baselines. The experiment supports keeping uncertainty
calibration as a possible research feature, while showing that raw SimCC
spread is not enough to improve the five-photo measurement method.

## Reproduction

```powershell
python research/score_rtmpose_anisotropic.py
```

The script writes `research-data/rtmpose-anisotropic-uncertainty.json` with
fold assignments, alpha scores, transfer predictions and paired bootstrap
results.
