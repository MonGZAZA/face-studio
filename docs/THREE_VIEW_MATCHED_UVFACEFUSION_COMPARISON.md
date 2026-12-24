# Matched three-view FaceStudio correction vs UVFaceFusion

## Question

Does the frozen three-view FaceStudio shape correction improve mesh geometry
over UVFaceFusion when both methods receive the same three views and share the
same cached per-view VGGT UV inputs?

## Protocol

The comparison uses views 0, 1 and 2 for both methods on the 11-person
RealDenseFace-Ava256 validation split. The correction was trained on the
separate 232-person training split with nested five-fold subject-held-out
selection; validation identities did not select its ridge penalty. UVFaceFusion
uses its official fusion and mesh-export stages on the same cached BF16
per-view UV geometry consumed by the correction. Its 6,986-vertex output and
the FaceStudio meshes are mapped to the shared 468-point template.

Each candidate and baseline mesh is independently aligned to the same
scan-derived target using seven non-nasal vertices (33, 133, 263, 362, 61,
291 and 152), including one fitted global scale. Scores are computed from the
registered scan-derived 468-point target. This is a matched-input comparison,
but it is not raw scan-surface evaluation: the target is a fitted template,
and this 11-person validation split has prior research reuse.

## Results

| Method | Whole 468-point MAE (mm) | Nose-12 MAE (mm) | Ratio APE | Nose length MAE (mm) | Nasal height MAE (mm) | Alar width MAE (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FaceStudio three-view input | 8.102 | 6.994 | 14.950% | 2.286 | 5.505 | 2.749 |
| UVFaceFusion, same three views | 9.024 | 8.514 | 14.975% | 3.858 | 3.633 | 4.325 |
| Frozen learned correction | **4.572** | **3.652** | **9.406%** | **1.875** | 3.199 | 3.024 |
| Topology-guarded correction | 5.772 | 4.854 | 11.387% | 1.882 | **2.978** | **2.858** |
| Topology guard + local ratio warp | 5.767 | 4.854 | **8.483%** | 1.882 | **2.978** | 2.808 |

Compared with same-input UVFaceFusion, the unrestricted correction reduced
whole-mesh MAE by 4.452 mm (paired subject-bootstrap 95% CI [-5.346, -3.497],
11/11 subjects improved) and nose-12 MAE by 4.862 mm (CI [-6.398, -3.267],
10/11 improved). Nose-length MAE fell by 1.983 mm (CI [-3.877, -0.329]). Its
ratio APE was 5.569 percentage points lower, but that interval crossed zero
(CI [-11.055, +0.493], 8/11 improved). Nasal-height and alar-width changes
were also unresolved. Thus the result supports a geometry gain on this
registered-template cohort, not a confirmed ratio gain.

Against the FaceStudio input, the unrestricted correction reduced whole-mesh
MAE by 3.530 mm and nose-12 MAE by 3.342 mm. The topology-guarded local-ratio
candidate had 5.767 mm whole-mesh MAE, 4.854 mm nose-12 MAE and 8.483% ratio
APE; versus UVFaceFusion its paired whole and nose differences were -3.257 mm
(CI [-3.774, -2.734]) and -3.660 mm (CI [-4.793, -2.596]). Its ratio
difference was -6.492 points (CI [-12.459, +0.139]), still unresolved.

## Frozen transfer to an independent scan example

I then ran the 0/1/2-view checkpoint on the separate Pixel-Face structured-light
scan example. The scan was excluded from reconstruction and was used only by
the scorer. This is one person, so it is a transfer diagnostic rather than a
population estimate. The same three RGB captures were used for FaceStudio,
UVFaceFusion and the correction. The transfer adapter found valid UV support
for 72.0% of vertex-view pairs; topology protection reduced the raw learned
displacement to 42.4%–46.2% for the three FaceStudio input variants.

For the FaceStudio thin-profile input, the frozen correction reduced
nose-tip error from 0.2215 to 0.1463 IWD and nose-centered symmetric RMS from
0.13715/0.14081/0.13873 to 0.10907/0.11170/0.10615 IWD at crop radii
0.6/0.8/1.0 IWD. Adding the same-input UVFaceFusion ratio cue produced RMS
0.11426/0.11635/0.11028 IWD and a 16.35% error against the released near-alar
ratio. UVFaceFusion scored 0.04989 IWD tip error, 0.05586/0.05211/0.05046 IWD
surface RMS and 2.86% ratio error. The corrected mesh improves the raw
FaceStudio output on this example, but does not approach the stronger
UVFaceFusion reference. Both correction variants passed the recorded triangle
orientation and degeneracy checks.

The same scorer also contains an earlier, simpler local nasal corrector on
the identical FaceStudio input: 7.20% near-alar ratio error, 0.0894 IWD tip
error, and 0.06667/0.07726/0.08353 IWD surface RMS. It outperformed the new
full-shape correction on all of those point estimates for this one subject,
though it too remained behind raw UVFaceFusion. This makes the new global
corrector a weaker external candidate than the existing local method.

This transfer weakens the case for broad accuracy claims: the correction made
a modest gain over raw FaceStudio, but the large same-domain registered-
template advantage did not carry over as a win against UVFaceFusion on this
structured scan. The topology safeguard also had to attenuate the correction,
and the simpler local corrector had better point estimates on this sample.
Do not promote the candidate without a stronger cross-domain method and an
untouched, multi-person scan evaluation. The one-person result is not used to
tune the model or select a production fallback.

## Frozen transfer to 90 3DWF identities

The same 0/1/2-view checkpoint was scored on 90 complete 3DWF identities
against their low-resolution Kinect point clouds and held-out nose-tip and
right-mouth landmarks. The references were not read by the prediction path.
Symmetric cloud-to-mesh error was 9.840% IOD versus 9.823% for raw FaceStudio;
the paired change was +0.017 percentage points (95% subject-bootstrap CI
[-0.055, +0.090]), which is unresolved. Nose-tip error fell from 11.688% to
11.349% IOD (change -0.339, CI [-0.601, -0.068], 55/90 improved). Right-mouth
error fell from 12.772% to 11.543% IOD (change -1.230, CI [-1.637, -0.830],
74/90 improved). Adding the per-view mean-ratio warp did not materially change
these scores. The topology guard yielded zero triangle reversals and zero
degeneracies, but retained only 26.4% of the learned displacement at the
median identity (minimum 7.8%).

## Geometry-only selection ablation

Because the cross-capture signal was strongest at the nose and mouth, I
repeated the nested ridge-strength selection using an equal-normalized
whole-face, nose-12 and two-mouth-corner geometry objective. Ratio error was
excluded from selection. All five outer folds still selected ridge strength
100, exactly matching the previous whole-face-selected model. The fitted
coefficients, vertex gains and validation predictions were byte-for-byte
identical; the 11-person validation metrics therefore did not change. This
rejects ridge-strength selection as the source of the transfer tradeoff. The
next method needs a different spatial correction field or stronger
cross-domain support, not another choice among the current ridge values.
Output: `research-data/uvfacefusion-3-view-vertex-corrector-0-1-2-shape-regions-alpha.json`.

This is cross-capture evidence for nose-tip and mouth-landmark correction,
but it does not show better surface accuracy. 3DWF references are coarse
sensor clouds, not Faro scan surfaces. The severe topology attenuation and
flat surface result suggest testing an anatomically local residual with a
strict spatial support region, rather than applying this full-mesh correction
as is. Results:
`research-data/dense-benchmark/uvfacefusion-realdenseface-corrector-3dwf-transfer.json`.

## Interpretation and next test

The matched-view result supports this correction as a research candidate for
registered-template geometry: it outperformed both FaceStudio and UVFaceFusion
on the reused 11-person cohort. The external checks narrow that result. The
Pixel-Face scan showed only a modest improvement over raw FaceStudio and a
clear gap to UVFaceFusion, while 3DWF showed landmark gains without surface
improvement and required strong topology attenuation. The ratio result on the
registered-template cohort remains uncertain. These results do not establish
state-of-the-art reconstruction, independent-scan accuracy, or phone-domain
accuracy.

The next step is a frozen evaluation on an untouched scan cohort, using raw
scan-surface distances as well as component measurements and topology checks.
Within current data, compare a spatially local residual with the existing
local nasal corrector under both Pixel-Face and 3DWF metrics. Do not integrate
this full-mesh correction into production until external evaluation confirms
joint geometry and measurement gains.

## Reproduction

```powershell
python research/score_three_view_corrector_matched_uvfacefusion.py
```

The regenerated scores are in
`research-data/uvfacefusion-three-view-matched-score.json`. The frozen
predictions and nested training selection are in
`research-data/uvfacefusion-3-view-vertex-corrector-0-1-2.json`.
Pixel-Face transfer and scoring are reproduced with
`research/transfer_uvfacefusion_three_view_corrector_to_pixelface.py` and
`research/score_pixelface_armse_style_sample.py`; outputs are
`research-data/pixelface-public/uvfacefusion-three-view-0-1-2-corrector-transfer.json`
and `research-data/pixelface-public/armse-style-comparison.json`.
The 3DWF transfer is reproduced with
`research/evaluate_uvfacefusion_vertex_corrector_3dwf.py`.
The geometry-only selection ablation is reproduced with
`python research/experiment_uvfacefusion_three_view_vertex_corrector.py --views 0 1 2 --alpha-objective shape-regions`.

## Expanded localized nose and mouth residual

The next experiment kept the 232-subject RealDenseFace three-view corrector
frozen and selected only the spatial support and strength of its residual. A
nested five-fold search varied separate nose and mouth strengths and Gaussian
support radii from 0.04 to 1.2 IOD. The training objective equally normalized
whole-face, nose-12, and mouth-corner MAE, with a training-only whole-face
guard. The median fold configuration was nose strength 1.0, mouth strength
0.75, and radius 1.2 IOD. The expanded search therefore selected a broad field;
it should not be interpreted as a strictly localized patch.

On nested training OOF predictions, the selected field reduced whole-468 MAE
from 5.824 to 4.350 mm, nose-12 MAE from 3.280 to 2.066 mm, and mouth-corner
MAE from 7.546 to 4.782 mm. On the reused 11-person validation set, it reduced
FaceStudio error from 5.727 to 4.089 mm whole-face, 3.337 to 1.965 mm on the
nose, and 7.657 to 4.389 mm at the mouth. Paired subject-bootstrap intervals
were below zero versus FaceStudio for all three regions. The topology guard
reported zero flipped subjects. The global topology-guarded corrector remained
better on whole-face error (3.716 mm) and mouth error (4.260 mm); the expanded
field was better on nose error (2.117 mm for global versus 1.965 mm localized).
This is a regional tradeoff on a reused registered-template cohort, not a
general accuracy result.

The frozen configuration was then transferred without target scans to the
same one-person Pixel-Face scan example and to 90 3DWF identities. On the
Pixel-Face thin-profile input, local residual error was 0.1255 IWD at the nose
tip and 0.1022/0.1041/0.0989 IWD surface RMS at crop radii 0.6/0.8/1.0. This
improved on the global corrector (0.1463 tip; 0.1091/0.1117/0.1062 RMS) and
raw FaceStudio (0.2215 tip; 0.1372/0.1408/0.1387 RMS), but remained behind
UVFaceFusion (0.0499 tip; 0.0559/0.0521/0.0505 RMS). The local mesh had no
orientation reversals or degenerate triangles; topology protection retained
55.6% of its proposed displacement.

On 3DWF, localized residual symmetric surface error was 9.769% IOD versus
9.823% for FaceStudio and 9.840% for the global residual. The paired change
versus FaceStudio was -0.054 percentage points (95% CI [-0.107, -0.001],
56/90 identities improved); versus the global residual it was -0.071 pp
(95% CI [-0.116, -0.028], 53/90 improved). Nose-tip error was 11.433% IOD,
with a change of -0.255 pp versus FaceStudio (CI [-0.581, +0.078]) and +0.083
pp versus the global residual (CI [-0.037, +0.203]); both intervals include
zero. Opposite-mouth error was 11.535% versus 12.772% for FaceStudio and
11.543% for the global residual. Its change versus FaceStudio was -1.237 pp
(CI [-1.628, -0.847]), while the difference versus the global residual was
-0.008 pp (CI [-0.038, +0.029]). All localized 3DWF outputs passed the mesh
topology checks. The small surface gain is on low-resolution Kinect clouds,
not raw high-resolution scan surfaces.

The wider search is reproducible with
`python research/experiment_three_view_local_region_residual.py`; paired
RealDenseFace scoring uses
`python research/score_three_view_local_region_residual.py`. Recreate external
transfers with `python research/transfer_uvfacefusion_three_view_corrector_to_pixelface.py`
and `python research/evaluate_uvfacefusion_vertex_corrector_3dwf.py`, then
score Pixel-Face with `python research/score_pixelface_armse_style_sample.py`.
The selected model and per-subject predictions are in
`research-data/uvfacefusion-three-view-local-region-residual.json`; paired
RealDenseFace results are in
`research-data/uvfacefusion-three-view-local-region-residual-score.json`.
