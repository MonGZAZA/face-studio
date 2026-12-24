# Two-view mesh-derived width/IOD calibration

## Research question

Can scan-trained calibration of the mesh's alar-width / inner-canthal-distance
ratio improve that measurement while keeping the exported mesh close to its
uncalibrated geometry, using only the same two input photos?

## Methods

I tested two input meshes: the native Face Studio two-view mesh and the
two-view scan-corrected Face Studio candidate. Each ratio head regresses the
log correction from six dimensionless nasal construction cues measured on its
input mesh: width/IOD, length/IOD, height/IOD, depth/IOD, width/length and
height/length. It predicts a target width/IOD ratio from 232 RealDenseFace
training subjects. The predicted ratio is realized on the mesh by a local
alar endpoint warp, so the published ratio is measured from the exported PLY.

The ridge penalty is selected with subject-held-out folds. The warp blend and
radius are selected from cross-fitted training predictions, with gates that
keep whole-face and nose-12 errors within 0.10 mm of the input mesh. A topology
line search follows the warp. No validation or 3dMDLab scan labels select
parameters.

## Reused 11-subject RealDenseFace validation

| Starting mesh and method | Whole 468-point MAE | Nose-12 MAE | Width/IOD ratio APE | Alar-width MAE |
| --- | ---: | ---: | ---: | ---: |
| Native Face Studio two-view mesh | 8.102 mm | 6.994 mm | 14.950% | 2.749 mm |
| Native mesh plus calibrated ratio warp | 8.100 mm | 7.059 mm | 8.947% | 4.818 mm |
| Scan-corrected candidate before ratio warp | 5.561 mm | 4.766 mm | 11.077% | 3.001 mm |
| Corrected candidate plus calibrated ratio warp | 5.554 mm | 4.790 mm | 8.858% | 3.321 mm |

For the native mesh warp, ratio APE falls 6.003 percentage points (paired
subject-bootstrap 95% CI [-9.911, -1.589], 9/11 subjects improve). Whole-mesh
MAE changes by -0.002 mm (CI [-0.005, +0.001]); nose-12 MAE increases by
0.065 mm (CI [+0.011, +0.121]). Absolute alar-width MAE increases by 2.069 mm
(CI [-0.003, +3.827]). This is a ratio-specific gain with a measurable
trade-off in the nose-region and absolute width errors.

For the corrected candidate, ratio APE falls 2.219 pp (CI [-4.780, +0.580],
7/11 improve). Whole-mesh error is effectively unchanged; nose-12 changes
by +0.024 mm (CI [-0.035, +0.085]). Its ratio point estimate is lower than
the equally scan-supervised UVFaceFusion correction's 12.472%, but no paired
interval against that baseline excludes zero (difference -3.615 pp, CI
[-9.432, +2.907], 6/11 improve). This does not establish ratio superiority.

## Frozen transfer to four-person iBUG 3dMDLab

The native-mesh ratio head was transferred without 3dMDLab tuning. Width/IOD
APE was 6.388% versus 6.824% for raw Face Studio. The paired difference was
-0.437 pp, but its four-subject bootstrap CI is [-6.141, +5.699], with only
3/4 subjects improved. One subject regressed by 8.15 pp. The custom nasal
surface score changed from 14.575 to 14.686% IOD (+0.111 pp, CI
[-0.109,+0.362]); thus the average surface result is close to baseline, but
uncertain. The ratio head applied to the scan-corrected candidate achieved
5.683% ratio APE but retained poor nasal surface error (18.929% IOD). The
native Face Studio head's 6.388% point estimate also does not beat the
separate frozen two-view 3DWF model's 5.683% on this cohort. That model's
interval against Face Studio also crosses zero ([-1.979,+0.440] pp), so
neither is a confirmed ratio win. This separates ratio accuracy from geometry
fidelity and is not a joint win.

## Interpretation

Mesh-derived ratio calibration is a promising way to reduce width/IOD error
without using extra images or an independent scalar-only output. The same
reported ratio is measurable from the exported mesh. Current evidence does
not show that the ratio gain is universal: 3dMDLab has only four people and
the interval is broad; one subject had a large regression. The RealDenseFace
ratio gain also raises nose-12 error and absolute alar-width error. Keep this
as a research candidate and report width/IOD, alar-width MAE and nose surface
metrics together.

## Joint width and eye-distance correction

Because the ratio-only warp improved the normalized ratio by shrinking alar
width, I tested a second model that predicts both scan alar-width and
intercanthal-distance corrections. It applies separate local endpoint fields
around the alae and inner eye corners. The training sweep required whole-face
and nose-12 error to stay within 0.10 mm of baseline, then searched for
improved ratio and dimension errors.

The best training-selected geometry candidate used full width and IOD
correction (`widthStrength=1`, `iodStrength=1`, nose radius 0.12 IOD, eye
radius 0.18 IOD). In training OOF, ratio APE fell from 12.121% to 6.910%,
whole error changed by -0.008 mm and nose-12 error increased by 0.044 mm.
Absolute width MAE increased 0.887 mm while IOD MAE fell 1.837 mm. The
validation result followed the same trade-off:

- Width/IOD ratio APE: 14.950% to 8.926%, paired change -6.024 pp (95% CI
  [-9.968, -1.491], 8/11 improved).
- Whole-face error: -0.013 mm (CI [-0.019, -0.006]).
- Nose-12 error: +0.033 mm (CI [+0.019, +0.046]).
- Alar-width MAE: +0.744 mm (CI [-0.144, +1.561]).
- Intercanthal-distance MAE: -1.910 mm (CI [-2.612, -0.859]).

The grid contained **zero nontrivial candidates** that simultaneously kept
whole-face and nose-region error within the gates and did not worsen either
absolute width or IOD. The exported candidate is therefore a Pareto trade-off,
not a joint accuracy improvement.

On the frozen 3dMDLab transfer, this joint method scored 6.461% ratio APE
versus 6.824% for Face Studio, with a four-person CI [-6.200, +5.713] pp and
only 2/4 subjects improved. Its surface score changed by +0.074 pp IOD (CI
[-0.029, +0.176]). It still does not beat the two-view 3DWF model's 5.683%
ratio point estimate. The ratio gain therefore remains uncertain externally.

Next, test more conservative warp strengths and uncertainty gating chosen
only from cross-fitted training residuals, then evaluate on a fresh scan cohort
with photos and scan coordinates aligned independently. The current validation
set has prior reuse and cannot serve as the final paper test.

Reproduce the corrected-mesh head with
`python research/experiment_two_view_mesh_ratio_calibration.py` and the native
Face Studio head with
`python research/experiment_two_view_face_mesh_ratio_calibration.py`. Their
reports are `research-data/two-view-mesh-ratio-calibration.json` and
`research-data/two-view-face-mesh-ratio-calibration.json`. Validation PLYs and
mesh-derived measurements are in the matching `*-meshes/` directories.
The joint width/IOD experiment is
`research/experiment_two_view_joint_width_iod_calibration.py`; its report and
PLYs are `research-data/two-view-joint-width-iod-calibration.json` and
`research-data/two-view-joint-width-iod-calibration-meshes/`.
