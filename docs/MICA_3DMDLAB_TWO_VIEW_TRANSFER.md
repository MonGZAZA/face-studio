# MICA two-view transfer on the 3dMDLab pilot

## Experiment

The AST-Face nested fusion experiment selected zero MICA weight for all 96
subjects. To check the released MICA prior on real paired photos, I ran its
released neutral model on the two exact images per person used by the existing
Face Studio / UVFaceFusion 3dMDLab comparison. The MICA runner uses its
official antelopev2 face detector and averages the two predicted neutral
meshes. I mapped Face Studio's four alar and inner-canthal endpoint vertices
to the MICA FLAME mesh using the shared UV atlas. Scan labels were used only
for scoring.

The exact image hashes are recorded in
`research-data/3dmdlab-real/input-manifest.json`; MICA weights, detector, and
code revision hashes are saved with each output under
`research-data/3dmdlab-real/mica-predictions-*.json`. Meshes are in
`research-data/dense-benchmark/mica-3dmdlab-meshes/`. Reproduce with:

```powershell
python research/run_mica_multiface.py --capture-set research-data/3dmdlab-real --all-subjects --allow-variable-view-count --mesh-dir research-data/dense-benchmark/mica-3dmdlab-meshes
python research/score_mica_3dmdlab_ratio.py
```

## Result

On eight scan captures from four people, MICA's mean alar-width/IOD absolute
percentage error was **13.80%**, compared with **6.82%** for Face Studio and
**9.20%** for UVFaceFusion. Averaging the two scans within each person gives
the same means here. MICA improved over Face Studio on one of four people and
over UVFaceFusion on two of four. Subject-bootstrap intervals for the MICA
minus baseline change are wide and cross zero: +6.97 percentage points versus
Face Studio (95% interval −2.27 to +16.49) and +4.60 points versus UVFaceFusion
(−4.76 to +13.95).

This small diagnostic does not support MICA as a two-view ratio replacement or
as a justification for MICA fusion. It scores only the scan-defined width
ratio, not full mesh or nasal surface. The cohort has four independent people
and has already been used for earlier diagnostic work; it is not a fresh final
test. The 468-to-FLAME endpoint mapping also contributes correspondence error.
See the complete per-capture output in
`research-data/dense-benchmark/mica-3dmdlab-ratio-score.json`.

## Nasal surface geometry

I also scored the full native MICA mesh with the existing iBUG 3dMDLab surface
diagnostic. Each MICA mesh was converted from millimeters to centimeters and
aligned by the same four scan-defined alar/inner-canthal anchors used by the
existing baseline script. The metric is symmetric nearest-vertex distance in
the same 2-IWD nose-centered region, normalized by scan IWD. It is not the
official ITWMM metric or point-to-triangle surface distance.

| Method | Mean subject surface error (% IWD) | Subject bootstrap 95% interval |
|---|---:|---:|
| MICA, two-photo mean | 14.12 | [12.37, 15.56] |
| UVFaceFusion | 11.87 | [11.08, 12.65] |
| UVFaceFusion template prior | 8.73 | [7.39, 9.95] |
| UVFaceFusion prior-shrunk | 10.63 | [9.69, 11.57] |

MICA minus UVFaceFusion was +2.25 percentage points IWD (95% paired subject
bootstrap interval −0.12 to +3.67); MICA was worse on three of four people.
Against the template prior, MICA was worse on all four, with a +5.39 point
change (interval +3.41 to +7.11). This is more directly relevant to shape than
the ratio result, and it also does not support the MICA fusion direction.
Full per-scan scores are in
`research-data/dense-benchmark/mica-3dmdlab-surface-score.json`; reproduce
with `python research/score_mica_3dmdlab_surface.py`.

## Decision

Keep the current MICA fusion direction rejected. The scan evidence now agrees
with the AST fold selection: MICA's generic shape prior did not improve the
tested nose-width ratio or scan-neighborhood surface error in these paired
captures. A new method should use capture evidence that carries subject-
specific nasal geometry, and must show both dense scan-surface and measurement
gains on an independent cohort before it replaces the current research
baselines.
