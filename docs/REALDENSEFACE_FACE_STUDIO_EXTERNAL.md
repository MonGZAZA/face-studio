# Face Studio on held-out RealDenseFace scans

## Protocol

We ran Face Studio's pinned MediaPipe model and five-view `fuseShape` path on
the exact five image files provided to the existing UVFaceFusion and VGGTFace
validation runs. The official RealDenseFace-Ava256 validation split has 13
subjects with registered FLAME meshes. Face Studio detected all five views for
11 subjects; it missed at least one view for subjects 3 and 4, both with an
extreme profile. We exclude those two subjects from **all** methods in the
matched comparison. The scans were not used for face detection, fusion,
correction training, or hyperparameter choice.

The main nasal ratio is scan-derived alar width divided by scan-derived inner
canthal distance. We also report alar-width MAE after scaling the predicted
ratio by the scan's inner canthal distance. This uses the same two endpoints
and is not an independent measurement source. The scan labels are transferred
from the registered FLAME surface through the public UV atlas; they are not
manual clinical annotations.

We transferred two AST-Face shape corrections to this held-out cohort. The
geometry-selected model was trained on all 96 usable AST-Face registered
meshes at rank 30 and ridge lambda 1, the modal nested setting when minimizing
whole-mesh vertex error. We added a ratio-focused selection that chooses rank
and lambda by inner subject-held-out ratio MAPE; its modal setting was rank 30,
lambda 10. On AST-Face, this changed nested ratio MAPE only from 4.202% to
4.173%, so the gain is small. Both settings were fixed before using
RealDenseFace labels. Inference was fixed to five views with perspective
correction disabled for these cropped scanner-camera images.

## Results on the 11-subject matched set

| Method | Ratio MAPE | Median ratio error | P90 ratio error | Alar-width MAE |
|---|---:|---:|---:|---:|
| Current Face Studio fusion | 15.09% | 11.07% | 30.20% | 4.37 mm |
| Face Studio + AST geometry-selected correction (rank 30, lambda 1) | 8.44% | 6.72% | 16.82% | 2.50 mm |
| Face Studio + AST ratio-selected correction (rank 30, lambda 10) | 8.21% | 5.45% | 14.85% | 2.49 mm |
| UVFaceFusion | **7.82%** | 6.78% | 12.50% | **2.37 mm** |
| VGGTFace | 12.93% | 12.83% | 19.17% | 4.13 mm |

The ratio-selected AST correction lowers MAPE by 0.23 pp relative to the
geometry-selected correction on this validation set, but this small difference
is exploratory; the AST ratio-specific inner-CV gain was only 0.03 pp. It
improves Face Studio over its own fusion baseline: ratio MAPE falls by 6.87
percentage points (paired subject-bootstrap 95% CI [−11.54, −2.08]) and
alar-width MAE falls by 1.88 mm (95% CI [−3.20, −0.44]). Against UVFaceFusion,
the ratio-selected model's MAPE is higher by 0.39 pp (95% CI [−3.51, +5.16])
and its alar-width MAE is higher by 0.12 mm (95% CI [−0.94, +1.37]); neither
difference establishes superiority. UVFaceFusion's point estimates remain
better on both measures.

This is a useful transfer result: the AST-trained correction improves a
different scanner cohort without validation-scan training, but does not
outperform the strongest matched baseline. It is not evidence of general
phone-photo accuracy, and it is not a dense mesh metric. The dataset has only
11 usable subjects here, uses controlled scanner-camera views, and excludes two
profile failures by Face Studio.

## Reproduction

- `research/prepare_realdenseface_face_studio_inputs.py`
- `src/research/realDenseFaceFaceStudio.run.test.ts`
- `research/score_realdenseface_face_studio.py`
- Machine-readable output: `research-data/dense-benchmark/realdenseface-face-studio-ratio-comparison.json`

## Same-domain ratio calibration experiment

To test whether the remaining gap came from the AST-to-RealDenseFace domain
shift, we also ran Face Studio on all 1,215 exact training images. It detected
five views for 232 of the official 243 scan-labeled training subjects. The 11
failed training identities were excluded before fitting. Models were selected
using deterministic five-fold subject-held-out training MAPE, then fitted on
all 232 usable training subjects. The official 13-subject validation labels
were not used for model choice. Evaluation again uses the 11 subjects with
complete Face Studio detection.

| Calibration trained on RealDenseFace train | Five-fold training MAPE | Validation MAPE |
|---|---:|---:|
| No correction | 12.42% | 15.09% |
| Mean log-scale scalar | 6.80% | 8.69% |
| Five per-view log ratios, ridge λ=1 | **6.64%** | 8.81% |
| Per-view ratios plus nasal length/height/depth, ridge λ=1 | **6.62%** | 8.70% |
| AST ratio-selected mesh correction, no RealDenseFace calibration | 9.09% | **8.21%** |
| AST ratio-selected correction plus RealDenseFace log-affine calibration | 7.99% | 8.29% |
| UVFaceFusion | — | **7.82%** |

The combined view/component ridge model won by only 0.18 points over the
scalar in training cross-validation and then did worse on validation. Its
difference from UVFaceFusion is +0.88 points (paired subject-bootstrap 95% CI
[−2.46, +4.92]).
The same-domain scalar substantially reduces the raw Face Studio score but
does not beat UVFaceFusion. Calibrating the AST-corrected output also slightly
worsens its validation score. The calibration was selected with log-linear
regression on AST-corrected ratios in training folds (7.99% OOF MAPE), but its
held-out MAPE is 8.29%; the uncalibrated AST correction is 8.21%. This suggests
that the 232-subject cohort is large enough for basic training calibration,
but the learned ratio mapping still does not transfer well enough to close the
comparison gap. It is a ratio-only calibration: the underlying mesh is
unchanged. We therefore do not present it as improved mesh reconstruction or
as the preferred correction.

Artifacts:

- `research/prepare_realdenseface_train_face_studio_inputs.py`
- `src/research/realDenseFaceTrainRatio.run.test.ts`
- `research/score_realdenseface_face_studio_same_domain_ratio.py`
- `research-data/realdenseface-train-face-studio-landmarks.json`
- `research-data/realdenseface-face-studio-all-ratios.json`
- `research-data/dense-benchmark/realdenseface-face-studio-same-domain-ratio.json`
