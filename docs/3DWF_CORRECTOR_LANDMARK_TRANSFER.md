# 3DWF transfer check for learned mesh correctors

## Question

Do the image-conditioned mesh corrections trained on RealDenseFace improve
FaceStudio geometry on an independent face cohort? This experiment uses the
public 3DWF three-camera RGB/Kinect capture and its sparse Kinect-derived 3D
landmarks. Texas 3DFRD is not used.

## Protocol

- Reconstructed three-view meshes with the production
  `src/reconstruct/fusion.ts::fuseShape` implementation.
- Applied frozen DINOv2 image-conditioned correctors trained on RealDenseFace;
  no 3DWF subjects were used for training, checkpoint selection, or gate
  selection.
- Aligned each mesh to both eye centers and the left mouth corner. Scored the
  right mouth corner and nose tip as held-out points, normalized by
  interocular distance (IOD).
- Compared paired errors over 90 subjects and used a 50,000-draw subject
  bootstrap for 95% intervals.

This checks transfer of sparse landmark geometry under a controlled Kinect
capture. It does not measure dense surface accuracy, casual-phone accuracy,
or the nasal-width / IOD ratio: the reference has no alar-width points.

## Results

Values below are candidate-minus-FaceStudio baseline, in percentage points of
IOD. Negative values mean lower held-out landmark error.

| Frozen corrector | Nose tip | Right mouth corner | Subjects with lower mouth error |
|---|---:|---:|---:|
| Global image | -0.03 (95% CI -0.62 to +0.56) | **-0.43** (95% CI -0.58 to -0.28) | 73/90 |
| Global image + surface loss 0.05 | +0.10 (95% CI -0.64 to +0.85) | **-1.04** (95% CI -1.33 to -0.74) | 74/90 |
| Surface 0.05 + nose loss 0.01 | +0.06 (95% CI -0.69 to +0.81) | -0.16 (95% CI -0.40 to +0.08) | 47/90 |
| Surface 0.05 + nose loss 0.05 | -0.18 (95% CI -0.82 to +0.46) | **-0.80** (95% CI -1.09 to -0.50) | 71/90 |

The surface-loss corrector has the clearest 3DWF result: right mouth-corner
error improves on average, while the nose-tip change is inconclusive. Adding
the nasal loss weakens the mouth result and does not establish a nose gain.
These are landmark-transfer findings, not proof of improved full-face
reconstruction or the target ratio.

## Subject-held-out endpoint residual adaptation

I tested a small DINOv2 residual model trained on 3DWF's sparse labels. The
input is the per-view mean DINO token descriptor from all three RGB cameras,
aggregated by cross-view mean and max. A nested five-fold subject split
selected ridge regularization by four-fold subject CV inside each training
fold. The model predicts six residual coordinates for the held-out nose tip
and right mouth corner. I applied those residuals to the RealDenseFace-trained
surface corrector as 12 mm Gaussian local mesh fields, holding the three
alignment anchors fixed.

On all 90 out-of-fold subjects, the added mesh field reduced right
mouth-corner error by **1.14 percentage points of IOD** relative to the
surface corrector (95% subject-bootstrap CI -1.94 to -0.32; 62/90 improved).
The mean of nose-tip and mouth-corner errors fell by 0.61 points (95% CI
-1.07 to -0.16; 54/90 improved). Nose-tip change was inconclusive at -0.09
points (95% CI -0.54 to +0.36; 48/90 improved). Compared with raw FaceStudio,
the combined research pipeline lowers mouth-corner error by 2.18 points on
this cohort; the two-endpoint average falls by 1.09 points. These results
support a sparse endpoint improvement under the 3DWF capture conditions.

The local fields moved no vertex more than 5.5 mm in this cohort and created
no relative triangle-orientation reversals. The largest per-subject p95 edge
length change was 0.68 mm. This is a topology-preserving geometric edit, but
it has not been scored against an independent dense scan. 3DWF's labels are
Kinect-derived, the capture uses three controlled cameras, and it lacks alar
width labels. Therefore the result does not establish casual-phone
generalization, dense-surface accuracy, or nasal-width / IOD accuracy. The
adapted ridge coefficients are research-only and should not be transferred to
the product without rights-compatible phone/scan validation.

Artifacts: `research/train_3dwf_endpoint_residual_ridge_cv.py`,
`research-data/3dwf-endpoint-residual-ridge-cv.json`, and
`research-data/3dwf-endpoint-residual-ridge-cv-meshes.json`.

### Frozen transfer to 3dMDLab

I fit the ridge adapter on all 90 3DWF subjects after the nested CV selected
alpha 10,000 in every outer fold. I applied it to two-view 3dMDLab images and
the already frozen RealDenseFace surface-corrected meshes. No 3dMDLab scan was
used in feature extraction, inference, model selection, or adaptation; scans
were read only by the separate scorer. The adapter needed the 3DWF training
cohort's mean alignment scale and rotation to express its predicted residuals
in the FaceStudio mesh frame. This is an additional transfer assumption.

Across four independent 3dMDLab subjects (two expression scans each), the
adapted candidate was slightly worse than the unadapted surface corrector on
both surface metrics:

| Metric | Unadapted surface corrector | With 3DWF ridge adapter | Adapter minus unadapted (paired subject 95% CI) |
|---|---:|---:|---:|
| Nose surface (% IWD) | 8.63 | 8.81 | +0.18 (-0.07 to +0.49) |
| Face surface (% IWD) | 19.39 | 19.62 | +0.23 (+0.005 to +0.45) |
| Ratio MAPE | 5.11% | 5.11% | -0.002 pp (-0.008 to +0.002) |

The adapter kept face-surface error lower than raw FaceStudio, but it lost
some of the surface corrector's gain. Its ratio result was unchanged. The
90-subject Kinect landmark improvement therefore does not transfer to a
measured surface improvement in this small 3dMDLab cohort. I reject the
3DWF-adapted model as a general reconstruction upgrade; keep the
RealDenseFace-trained surface corrector as the stronger research candidate.
This four-person diagnostic is not a definitive population result.

Transfer artifacts: `research/transfer_3dwf_endpoint_residual_ridge_3dmdlab.py`,
`research-data/skullptor-normal-estimator/3dmdlab-3dwf-ridge-surface-corrector.json`,
and `research-data/skullptor-normal-estimator/3dmdlab-3dwf-ridge-surface-corrector-score.json`.

## Faro scan check and limit

3DWF also contains high-resolution Faro scans, but an automatic scan alignment
is not reliable enough for a cohort-level dense-surface result. On subject 1,
fixed-scale registration found a plausible eye distance, yet its mapped
landmarks were about 228 mm from the manually aligned landmarks and its
automatic face-support mask had zero precision/recall against the manual crop.
Tighter radii around the top-of-head seed did not improve the transform.

A follow-up shifted the crop toward the apparent face side along the scan's
positive-Z axis. On subject 1, some settings recovered part of the manual face
mask: a 0.25 m offset and 0.15 m radius gave 83.6% recall and 92.7% precision
at a 15 mm support threshold. However, that transform's five 3D landmarks
still differed from the manual transform by 77.9 mm on average. The best
landmark agreement in the refined local grid was 32.0 mm average, with only
75.2% recall and 61.5% precision for the support mask. A low ICP residual and
a plausible eye distance therefore still do not establish the correct
anatomical registration. This heuristic is also scan-orientation specific;
the positive-Z face direction cannot be assumed across the archive.

I also reran FPFH/RANSAC on that narrower face-side crop with a 55 mm
population IOD scale prior. It reduced mean landmark deviation to 42.3 mm,
compared with 485.5 mm for FPFH on the broad crop. Point-to-plane ICP and
generalized ICP made the landmark result worse (68.2 mm and 63.1 mm). Thus
feature matching helps choose a face-like alignment basin on this scan but
does not yet recover metric landmark placement. Treat this only as
single-subject feasibility evidence.

Dense Faro transfer remains unscored. A cohort method needs to infer the
face-facing direction and confirm the same transform against independent
landmarks or scan annotation before scoring surface geometry.

## Decision

Keep the global-image + surface-loss 0.05 model as the lead research candidate
for mouth-region landmark refinement. Do not treat it as a general nose or
ratio fix. The nose-loss variant is not selected because its nose interval
crosses zero and it gives a smaller mouth gain. Keep both checkpoints and
methods research-only; no production code or deployment change follows from
this result.

The next useful measurement is independent metric surface evaluation after
reliable scan-to-capture registration. Until then, report the 90-subject
Kinect landmark result separately from the four-subject 3dMDLab surface
result and from the in-domain RealDenseFace result.

## Reproduction artifacts

- Evaluator: `work/evaluate_3dwf_shape_correctors.py`
- FaceStudio mesh export: `work/export_3dwf_full_meshes.mjs`
- Subject-level scores and bootstrap intervals:
  `research-data/3dwf-dinov2-corrector-landmark-transfer.json`
- Faro registration audit: `research-data/3dwf-fixed-scale-auto-support-scan1.json`
- Manual-alignment mask threshold audit:
  `research-data/3dwf-faro-face-support-thresholds-scan1.json`
- Face-side crop sweep and refined local grid:
  `research-data/3dwf-face-side-registration-scan1.json` and
  `research-data/3dwf-face-side-registration-refinement-scan1.json`
- Face-side FPFH/RANSAC plus ICP variants:
  `research-data/3dwf-face-side-fpfh-scan1.json`

## Domain-balanced endpoint model: independent 3dMDLab check

To test whether the 3DWF-only endpoint correction was overfit to Kinect
capture, I trained a domain-balanced DINOv2 ridge model on 232 usable
RealDenseFace training identities (dense scan supervision) and 90 3DWF
identities (nose and right-mouth landmarks). The base remained the frozen
RealDenseFace surface-loss 0.05 corrector. Five-fold identity-held-out
evaluation was run in both source domains, with four-fold identity-held-out
inner selection of ridge alpha. Alpha 100 was selected in each outer fold.
Targets were normalized by the base mesh eye-center distance; reported errors
were normalized by the independent reference eye-center distance.

On held-out source identities, the mean nose/right-mouth endpoint error fell
from 6.68% to 4.03% IOD on RealDenseFace (232 people; paired subject-bootstrap
95% interval for change −2.85 to −2.44 percentage points) and from 11.76% to
10.88% IOD on 3DWF (90 people; interval −1.26 to −0.50 points). This does not
establish casual-phone performance.

The field support was calibrated with dense, identity-held-out RealDenseFace
scans. Across sigma values 0.04–0.40 IOD, the whole-mesh vertex error was
lowest at 0.14 IOD (9.02% to 8.94% IOD). In local neighborhoods of radius
0.12 IOD, nose error was lowest at a 0.06 IOD field (5.39% to 4.82%) and mouth
error at 0.40 IOD (8.17% to 5.70%). For a conservative local transfer, I froze
separate widths of 0.06 IOD for the nose and 0.14 IOD for the mouth, choosing
the latter near the whole-mesh optimum rather than maximizing the mouth-only
gain.

The frozen transfer was evaluated on the same four-person, eight-scan 3dMDLab
cohort, with scans excluded from inference and model selection. Inference was
rerun using the full-frame 256×256 bilinear resize used to prepare the
RealDenseFace training features. Mean whole-face surface error improved from
21.01% to 19.24% IWD (all four people; subject-bootstrap interval for change
−2.14 to −1.40 points). Nose surface error worsened from 8.15% to 8.64% IWD
(three of four worsened; interval −0.05 to +0.98). Ratio MAPE changed from
6.82% to 5.11%, but its four-subject interval was broad (−5.23 to +3.32
points). The separate-width field used 0.06 IOD for the nose and 0.14 IOD for
the mouth. The corrected result supports a whole-face surface improvement on
this small external cohort, but not a nose improvement or a reliable ratio
claim. Keep the adapter research-only and do not describe it as state-of-the-
art or as general accuracy parity with recent research.

Artifacts: `research/train_multidomain_endpoint_residual_ridge.py`,
`research/transfer_multidomain_endpoint_ridge_3dmdlab.py`,
`research-data/multidomain-endpoint-residual-ridge-cv.json`, and
`research-data/skullptor-normal-estimator/3dmdlab-multidomain-endpoint-ridge-fullresize-score.json`.
