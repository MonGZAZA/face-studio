# Two-view scan-supervised UVFaceFusion baseline

## Research question

Can Face Studio's two-view mesh correction outperform a UVFaceFusion baseline
when both receive identical views and the baseline gets the same amount of
scan supervision?

## Matched experiment

The training cohort contains 232 RealDenseFace subjects. Both systems use the
same views (0 and 4), the same cached BF16-weight VGGT per-view point maps, and
the same scan-derived 468-point training targets. The UVFaceFusion output is
exported with the official fusion network and mesh stage, then mapped to the
shared Face Studio topology. A per-vertex ridge residual model is fitted to
the mapped UVFaceFusion mesh, conditioned on Face Studio shape and the
UVFaceFusion-to-FaceStudio residual. Ridge selection uses five outer folds
with four inner subject-held-out folds; topology guarding is applied after
prediction. Validation contains 11 disjoint subjects from the same dataset,
and is reused by earlier project experiments.

The UVFaceFusion adaptation is intentionally a strong supervised baseline,
not the unmodified published model. Both candidates saw the same training
scans. The validation images are matched by subject and view. The report uses
the fitted scan-derived 468-point target, so it does not evaluate raw scan
surface detail.

## Results

| Method | Whole 468-point MAE | Nose-12 MAE | Width/IOD ratio APE | Nose length MAE | Nasal height MAE | Alar width MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw UVFaceFusion | 8.979 mm | 8.268 mm | 13.534% | 4.155 mm | 4.080 mm | 4.452 mm |
| UVFaceFusion plus scan-trained ridge correction | 8.398 mm | 7.639 mm | 12.472% | 3.901 mm | 3.939 mm | 4.068 mm |
| Face Studio two-view corrector, topology guarded | 5.561 mm | 4.766 mm | 11.077% | 1.813 mm | 2.880 mm | 3.001 mm |

Against the equally supervised UVFaceFusion adaptation, Face Studio reduces
whole-mesh MAE by 2.837 mm (subject-bootstrap 95% CI [-3.414, -2.238], 11/11
subjects improve) and nose-12 MAE by 2.873 mm (CI [-4.114, -1.685], 10/11).
Nose-length MAE falls by 2.088 mm (CI [-3.745, -0.644], 9/11). Ratio APE is
1.396 percentage points lower, but its CI [-8.907, +6.955] crosses zero and
only 6/11 subjects improve. Nasal-height and alar-width intervals also cross
zero. Thus the strongest supported gain is mesh geometry and nose length;
this run does not establish a reliable ratio advantage over the adapted
baseline.

The scan-trained UVFaceFusion adaptation itself improves on raw UVFaceFusion:
whole error -0.581 mm (CI [-0.802, -0.389], 11/11), nose-12 -0.629 mm
(CI [-0.899, -0.408], 11/11), and ratio -1.061 pp (CI [-1.737, -0.453],
10/11). This confirms that the comparison included a meaningful supervised
baseline rather than only a generic pretrained model.

## Limits and next work

This is the clearest matched-view evidence so far that the Face Studio
correction can beat a strong UVFaceFusion baseline on geometry. It remains an
exploratory same-dataset result: only 11 reused validation subjects, scan-fit
target correspondence, mapped 468-point geometry, and no untouched external
cohort. The separate 3dMDLab transfer has four people and camera views differ
between training and evaluation. Do not call this universal or state of the
art. For a paper claim, freeze the method and evaluate on new accessible scans
with identical photos, publish per-subject results and uncertainty, and
report raw-surface plus ratio metrics separately.

Reproduce training and scoring with
`python research/train_two_view_uvfacefusion_scan_corrector.py`. The result is
`research-data/uvfacefusion-two-view-scan-corrector-comparison.json`. Fusion
outputs are in
`research-data/dense-benchmark/uvfacefusion/realdenseface-two-view-0-4-fusion-train/`
and `.../realdenseface-two-view-0-4-fusion-validation/`.
