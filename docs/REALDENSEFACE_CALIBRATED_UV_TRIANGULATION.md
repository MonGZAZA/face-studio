# Calibrated dense-UV triangulation and residual-cue ablation

**Run date:** 2026-12-23  
**Status:** executed; neither direct triangulation nor learned residual cue beats the joint baseline

## Hypothesis

RealDenseFace provides metric camera intrinsics and extrinsics for the five
capture views. Pixel3DMM/UVFaceFusion predicts dense image-to-atlas
correspondences. Inverting those maps and triangulating canonical surface
points with the known cameras could recover metric geometry more accurately
than Face Studio's landmark fusion. A second experiment tests whether the
triangulated displacement can help a scan-trained mesh corrector.

## Atlas and camera verification

The saved RealDenseFace scan-anchor UVs have already been vertically flipped
to transfer into the RealDenseFace atlas. The per-pixel UV maps and
`canonical_mesh_flame_uvs.npy` use the original UVFaceFusion/Pixel3DMM
coordinates. The triangulation therefore queries the original canonical UVs
without another vertical flip. On subject 1, the four transferred scan-anchor
points project to the inverse-mapped photo points with a median 2D discrepancy
of about 20–23 pixels across the five cameras. This is a correspondence
sanity check, not proof of exact endpoint labels.

The camera matrix for each view is formed as `P = K [R | t]`, using the
official RealDenseFace convention `X_camera = R X_world + t`. UV pixels are
mapped back from the 512-pixel centered square crop into the original camera
image before triangulation. The four scan anchor points are used only for
benchmark alignment, never to construct a prediction.

## Method

At each of the 468 Face Studio canonical UV coordinates, the algorithm finds
the four closest valid pixels in each of five UV maps. Their weighted mean is
the per-view 2D observation. Weighted DLT triangulates the point using only
views whose nearest UV residual is under a training-selected threshold.
Views with large reprojection errors are optionally removed. Unsupported
vertices are completed by similarity-aligning the Face Studio mesh to stable
triangulated vertices; the scan is not used for completion.

Threshold selection used mean four-anchor-aligned corresponding-vertex error
on the 232 official training subjects. It selected a maximum UV residual of
0.006 and a reprojection cutoff of 16 px. This candidate could be scored on
203 training subjects meeting the prespecified minimum 430/468 triangulated
vertices; mean supported coverage in that selected subset was 95.7%. The 11
complete validation subjects were excluded from selection.

## Direct triangulation results

| Method | Fixed-anchor symmetric surface error | Nose-width / inner-eye MAPE |
|---|---:|---:|
| Face Studio raw | 44.392 mm | 14.950% |
| Calibrated UV triangulation | 43.293 mm | 13.902% |
| UVFaceFusion | 43.543 mm | **7.823%** |

On the 11 validation subjects, triangulation minus raw Face Studio was
-1.099 mm surface error (paired 95% bootstrap interval [-1.848, -0.297]) and
-1.049 percentage points ratio MAPE ([-9.692, +6.658]). Triangulation minus
UVFaceFusion was -0.250 mm surface error ([-1.162, +0.570]) and +6.079 points
ratio MAPE ([-0.046, +10.538]). Neither comparison establishes superiority;
UVFaceFusion has the stronger ratio point estimate. Median per-vertex
multiview reprojection residual was 0.93 px, showing that internal
cross-view agreement alone does not guarantee scan accuracy.

Compared with raw Face Studio against the registered scan mapped to the same
468 topology, direct triangulation reduced nose-length MAE from 4.060 to
3.141 mm. It increased alar-width MAE from 2.620 to 6.058 mm, inner-eye
distance MAE from 0.756 to 4.777 mm, nasal-height MAE from 2.802 to 5.808 mm,
and nose-depth MAE from 13.324 to 16.646 mm. These are secondary automatic
surface-transfer labels, not manual clinical measurements. The pattern
rejects direct UV triangulation as a complete mesh replacement, while leaving
the nose-length improvement as a specific observation to investigate.

## Triangulation-conditioned shape correction

I aligned the triangulated mesh to the Face Studio mesh using stable
image-derived correspondences and supplied its per-vertex XYZ displacement
or magnitude as input to a rank-50 scan-supervised shape corrector. A
five-fold subject-held-out search over three feature modes and four ridge
penalties selected coordinates only (ridge 10). The dense XYZ and magnitude
cue models had worse training OOF vertex error:

| Feature mode | Best ridge | OOF mean vertex error |
|---|---:|---:|
| Coordinates only | 10 | **3.562 mm** |
| Coordinates + triangulation displacement magnitude | 100 | 3.759 mm |
| Coordinates + triangulation XYZ displacement | 100 | 3.805 mm |

The selected validation model is consequently the coordinate-only corrector.
It scored 43.031 mm surface error and 11.601% ratio MAPE, versus 43.066 mm
and 11.947% for the ridge-1 coordinate control. The ratio difference's paired
95% interval crosses zero ([-1.123, +0.447] points). Against UVFaceFusion,
the selected model's surface difference is -0.512 mm ([-1.114, +0.117]) and
its ratio MAPE is 3.778 points higher ([-0.761, +9.575]). No joint win is
established, and the triangulation displacement did not improve OOF selection.

## Artifacts and reproduction

- `research/score_realdenseface_calibrated_uv_triangulation.py` generates
  camera-triangulated meshes and selects triangulation thresholds.
- `research/score_realdenseface_triangulation_conditioned_correction.py`
  tests the scan-trained displacement cue.
- `research/score_realdenseface_shape_correction_surface.py` evaluates the
  candidate against raw Face Studio, UVFaceFusion, and VGGTFace.
- Prediction JSON, per-subject PLY files, and paired scores are written under
  `research-data/realdenseface-calibrated-uv-triangulation-*` and
  `research-data/realdenseface-triangulation-conditioned-correction-*`.

Run:

```powershell
python research/score_realdenseface_calibrated_uv_triangulation.py
python research/score_realdenseface_shape_correction_surface.py research-data/realdenseface-calibrated-uv-triangulation-predictions.json research-data/realdenseface-calibrated-uv-triangulation-surface-score.json
python research/score_realdenseface_triangulation_conditioned_correction.py
python research/score_realdenseface_shape_correction_surface.py research-data/realdenseface-triangulation-conditioned-correction-predictions.json research-data/realdenseface-triangulation-conditioned-correction-surface-score.json
```

## Conclusion

Reject these two formulations as the current improvement. Dense UV confidence
alone and calibrated triangulation residuals both lose to coordinates-only
training selection. Direct calibrated triangulation recovers some geometry
and improves nose-length MAE, but its ratio and other nasal measurement
errors remain worse than the best matched model. The next method must address
per-view correspondence bias and nasal endpoint calibration together, then
show a held-out win on both direct geometric error and the ratio/length
measurements.
