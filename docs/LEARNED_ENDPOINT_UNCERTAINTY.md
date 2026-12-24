# Scan-supervised endpoint uncertainty ablation

## Question

Can the five-view reconstruction estimate which RTMPose endpoint observations
are unreliable by learning their pixel error from registered scan landmarks,
then use those estimates to weight 3-D triangulation?

## Method and split

For AST-Face, each RTMPose point is compared with the corresponding registered
scan landmark projected into that photo. A separate small ridge regressor for
each endpoint and image axis predicts `log(1 + absolute pixel error)` from the
local SimCC peak shape, entropy, peak margin and normalized point location.
The ridge penalty is selected using inner subject folds. Every AST-Face outer
subject fold is held out from both uncertainty fitting and ratio calibration.

The evaluation compares robust unweighted fitting, a constant per-endpoint / 
per-axis error estimate learned from the outer training subjects, and the
learned per-view uncertainty. Pan Shot receives the full-AST uncertainty
models and ratio calibration only after those choices are frozen.

## Results

| Method | AST-Face outer-fold calibrated MAPE | Pan Shot raw MAPE | Pan Shot after AST calibration |
|---|---:|---:|---:|
| Robust unweighted | 3.991% | 36.588% | 24.466% |
| Training constant per-endpoint / per-axis error | 9.917% | 24.380% | 18.102% |
| Learned per-view error | 8.346% | 28.752% | 25.126% |

Learning the per-view uncertainty did not improve the ratio readout. It was
better than the constant-axis variant on held-out AST-Face, but transferred
worse to Pan Shot. The constant-axis variant transferred better than the
unweighted RTMPose path after AST calibration, yet remained worse than the
original Face Studio Pan Shot result (16.338%). It does not establish a
replacement for the app or for UVFaceFusion.

## Decision

Do not adopt learned RTMPose uncertainty for this ratio method. In this test,
better estimates of 2-D endpoint error did not yield better 3-D ratio accuracy.
The next promising method should improve endpoint localization itself and
validate its gains on independent phone photographs with scan-defined marks.

## Reproduction

```powershell
python research/score_rtmpose_learned_uncertainty.py
```

The fold-level tuning and predictions are saved in
`research-data/rtmpose-learned-uncertainty.json`.
