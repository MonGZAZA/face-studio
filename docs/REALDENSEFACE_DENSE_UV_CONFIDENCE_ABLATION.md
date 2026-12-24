# Dense UV confidence correction ablation

**Run date:** 2026-12-23  
**Status:** executed; dense-confidence hypothesis rejected in this setup; research only

## Question

Can per-view dense UV correspondence reliability tell a scan-supervised
Face-Studio mesh corrector where its 468 vertices are wrong? This tests an
image-conditioned cue after the coordinate-only and view-omission experiments
failed to produce reliable improvements.

## Method and leakage controls

- Dataset: 232 complete official RealDenseFace-Ava256 training identities;
  11 complete official validation identities are kept out of fitting and
  feature/penalty selection.
- For every subject, the five existing UVFaceFusion UV maps and masks are
  queried at the Face Studio canonical vertices transferred to the UV atlas.
  Per-vertex cues are mean nearest-atlas residual, across-view residual
  variation, local inverse-map pixel spread, and supported-view count.
- Candidate predictors use a rank-50 target-shape PCA and ridge regression.
  Five-fold subject-held-out training CV selects the representation and ridge
  penalty over three feature modes (`coordinates`, `uv_mean`, `uv_full`) and
  penalties {0.1, 1, 10, 100}. No validation scan labels enter selection.
- Final geometry is scored on the same 11 scans with the established four
  scan-derived anchor similarity alignment and symmetric sampled surface
  distance; there is no free ICP. Ratios are computed from the predicted
  mesh and compared with the scan-derived alar/inner-eye reference.
- Each validation result exports its 468-vertex triangular mesh as PLY and
  saves mesh-derived alar width, inner-eye distance, nose length, nasal
  height, nasal depth, and their inner-eye-normalized ratios in JSON.

## Training-only selection result

| Feature mode | Best ridge | Five-fold mean vertex error |
|---|---:|---:|
| Coordinates only | 10 | **3.562 mm** |
| Coordinates + mean UV residual | 100 | 4.045 mm |
| Coordinates + all four UV confidence features | 100 | 4.899 mm |

The UV cues made cross-validated predictions worse. The selected model was
therefore the coordinate-only rank-50 correction with ridge 10. Its selection
does not demonstrate an improvement from dense image evidence. The existing
coordinate-only ridge-1 control scored 3.599 mm in the same OOF run.

## Held-out results

| Method | Symmetric fixed-anchor surface error | Nose-width / inner-eye MAPE |
|---|---:|---:|
| Face Studio raw | 44.392 mm | 14.950% |
| Coordinate-only correction, ridge 1 | 43.066 mm | 11.947% |
| Selected coordinate-only correction, ridge 10 | **43.031 mm** | 11.601% |
| UVFaceFusion | 43.543 mm | **7.823%** |
| VGGTFace | 44.506 mm | 12.932% |

Ridge 10 versus ridge 1 changed surface error by -0.035 mm (paired 95%
bootstrap interval [-0.066, -0.001]) and ratio MAPE by -0.347 percentage
points (interval [-1.123, +0.447]). The ratio difference is inconclusive.
Against UVFaceFusion, the selected correction's surface point estimate is
0.512 mm lower (interval [-1.114, +0.117], crossing zero), while its ratio
MAPE is 3.778 percentage points higher (interval [-0.761, +9.575]). This does
not establish a joint win. The cohort has only 11 subjects and the scan
endpoints are transferred through registered-model/atlas correspondence,
not manually annotated clinical landmarks.

The runner also reports five mesh-derived distances. Compared with the
coordinate-only ridge-1 correction, selected ridge 10 changes their MAE
against the registered scan mapped into Face Studio topology as follows:

| Measurement | Coordinate ridge 1 | Selected ridge 10 |
|---|---:|---:|
| Alar width | 2.785 mm | 2.717 mm |
| Inner-eye distance | 0.748 mm | 0.650 mm |
| Nose length (bridge top to lower tip) | 1.009 mm | 0.988 mm |
| Nasal height (bridge top to subnasale) | 2.034 mm | 2.062 mm |
| Nose depth (tip-to-bridge Z difference) | 1.744 mm | 1.831 mm |

These are secondary errors against the same automatic topology transfer, not
independent clinical labels. They show why each measurement must be reported
separately: the tiny whole-surface change did not improve every nose measure.

## Mesh and measurement outputs

The executable runner is `research/score_realdenseface_dense_uv_correction.py`.
It writes:

- `research-data/realdenseface-dense-uv-correction-predictions.json` — each
  subject's predicted 468-point mesh, triangle topology, PLY path, raw and
  corrected measurement values, scan-mapped target measurements, and UV cue
  summary.
- `research-data/realdenseface-dense-uv-correction-meshes/subject-*.ply` —
  one predicted mesh for each of the 11 validation subjects.
- `research-data/realdenseface-dense-uv-correction-surface-score.json` —
  paired geometry and ratio comparison against Face Studio, UVFaceFusion, and
  VGGTFace.

Reproduce the run and scoring with:

```powershell
python research/score_realdenseface_dense_uv_correction.py
python research/score_realdenseface_shape_correction_surface.py research-data/realdenseface-dense-uv-correction-predictions.json research-data/realdenseface-dense-uv-correction-surface-score.json
```

## Interpretation and next step

Reject dense UV confidence as an additive correction cue in this formulation.
The likely implementation risk is the canonical template transfer: median
Face Studio-to-UVFaceFusion surface mapping distance is 0.023 canonical units
(90th percentile 0.062), so per-vertex confidence can be attached to the
wrong surface neighborhood, especially around the nose and atlas seams.
Also, UV confidence describes the UV predictor's correspondence consistency;
it may not indicate which direction the Face Studio mesh should move.

The next dense-evidence attempt should use camera-calibrated per-view
reprojection residuals on explicit, stable surface correspondences or a
visibility-aware direct multi-view fitting objective, rather than learning a
shape displacement from confidence values alone. Keep model selection in the
232-subject training split, and require the candidate to improve both
surface/region accuracy and direct nose-length/width measurements on held-out
scan references before claiming progress toward the competitive goal.
