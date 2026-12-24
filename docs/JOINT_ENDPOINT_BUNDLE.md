# Online joint endpoint bundle refinement

This experiment tests a label-free alternative to learned endpoint correction.
For each five-photo set, the four UVFaceFusion endpoints are jointly displaced
in 3-D and optimized against all five RTMPose observations. A robust
reprojection loss is combined with a zero-mean displacement prior relative to
the estimated inner-eye width. The prior strength is selected only on the
frozen AST-Face folds, then transferred unchanged to Pan Shot.

## Executed result

| Method | AST-Face CV | Pan Shot MAPE | Difference vs raw UV on Pan Shot |
|---|---:|---:|---:|
| Raw UVFaceFusion endpoints | 6.5587% | 27.9131% | reference |
| Joint five-view endpoint bundle | 7.2716% | 27.9974% | +0.0843 pp |

The optimization mostly shrinks the UV endpoints back toward their starting
positions. It does not recover the identity-dependent ratio bias in real
photos, and it slightly worsens Pan Shot. This is a negative result: robust
reprojection alone is insufficient without a larger scan-supervised shape
prior or better landmark observations.

The implementation is `research/score_joint_endpoint_bundle.py`; the output is
`research-data/joint-endpoint-bundle.json`.
