# Direct alar endpoint correction experiment

## Research question

Can a scan-supervised image model correct FaceStudio's two alar vertices
(MediaPipe mesh vertices 129 and 358) directly, improving the target
alar-width / inner-eye-distance ratio? This experiment addresses the project's
primary measurement rather than using a nose-tip surrogate.

## Method

The frozen RealDenseFace global-image surface-loss 0.05 corrector produces a
base mesh. A DINOv2 feature summary from two fixed views predicts the residual
at vertices 129 and 358, normalized by the base mesh eye-center distance. A
ridge model was selected by nested identity-held-out validation: five outer
subject folds and four inner subject folds over alpha values 0.1, 1, 10, 100,
and 1000. Alpha 1000 was selected in all five outer folds. The final model was
fit on 232 usable RealDenseFace training identities. The 13 official validation
identities were not used for fitting or model selection.

## Held-out RealDenseFace evidence

Across 232 out-of-fold subjects, alar endpoint error fell from 6.18% to 1.52%
of reference IOD (paired subject-bootstrap 95% interval for change −4.79 to
−4.54 points; all 232 improved). Ratio MAPE fell from 4.61% to 3.75% (change
−0.86 percentage points; paired subject-bootstrap interval −1.26 to −0.47;
138 improved and 94 worsened). This is positive evidence within the controlled
RealDenseFace scan domain, but does not establish phone-photo accuracy.

## Frozen external 3dMDLab check

The model and local mesh field were applied to four 3dMDLab identities with
two expression scans each. Scans were excluded from inference and selection;
the existing scorer used them only for the seven-anchor alignment and final
surface and ratio metrics. With preprocessing matched to training, whole-face
surface error improved from 21.01% to 19.43% IWD (all four people;
subject-bootstrap interval −1.92 to −1.24 points). Nose-region surface error
worsened from 8.15% to 8.72% IWD (three of four; interval +0.04 to +1.04).
Ratio MAPE changed only from 6.82% to 6.81% (two of four improved; change
−0.01 points; interval −2.57 to +2.22). The earlier square-crop result of
6.65% is superseded. This matched result supports a whole-face surface gain
on this small cohort, but not a nose improvement or a ratio gain.

I also tested a one-output alternative that predicts a log-ratio correction
directly, then applies it symmetrically to the two alar vertices. Its nested
RealDenseFace MAPE was 3.78%, slightly worse than the six-output endpoint
model's 3.75% (both versus 4.61% baseline). On the same frozen 3dMDLab cohort,
the direct-ratio candidate scored 6.89% MAPE (6.82% baseline) after inference
was corrected to match training preprocessing, with two people improved and
two worsened. Its paired interval crossed zero. Whole-face error was 19.40%
IWD and nose-region error 8.65% IWD. Reducing the output dimension did not
resolve external ratio transfer.

A third variant predicted a log-ratio correction from each of the five
RealDenseFace views independently, with each identity weighted equally during
training and subject folds kept disjoint. The mean of the per-view predictions
scored 3.74% on held-out RealDenseFace identities. On 3dMDLab it scored 6.39%
MAPE, compared with 6.89% for the aggregated direct-ratio model (paired change
−0.49 points; subject-bootstrap interval −1.06 to +0.07; three of four
subjects better). Against the uncorrected
FaceStudio baseline, however, only two subjects improved and the interval
still crossed zero (−2.61 to +1.75 points). Per-view prediction improved on
the aggregated direct-ratio model, but did not establish a population-level
gain.

I tested using disagreement among the per-view outputs to decide when to
shrink or suppress a ratio correction. Constant shrinkage selected zero
strength. A hard disagreement cutoff selected on source OOF predictions
improved RealDenseFace MAPE by only 0.002 points (3.742% to 3.739%). All four
3dMDLab subjects fell below that cutoff, so it made no external change and did
not solve the transfer error. View disagreement is not a useful confidence
signal in this experiment.

Finally, I trained a Huber-ridge direct-ratio model to reduce the influence
of large scan-derived residuals. Nested subject CV selected alpha 10 in every
outer fold and Huber thresholds of 0.01–0.04 in log-ratio units. On the 232
held-out RealDenseFace identities, MAPE was 3.66% versus 4.61% baseline (paired
change −0.95 points; 95% interval −1.27 to −0.62; 154 improved, 78 worsened).
This is the best source-domain ratio score tested so far. On the frozen
3dMDLab cohort, using training-matched full-frame resizing, it scored 6.18%
versus 6.82% baseline (two of four people improved; interval −2.76 to +1.35
points). It was 0.22 points better than the per-view ridge on these same four
people (paired interval −0.59 to −0.01),
but that comparison is small and does not establish broad transfer. The robust
loss improves the leading estimate, while external evidence remains
inconclusive.

The Huber predictions on 3dMDLab all requested a positive log-ratio change
(+0.011 to +0.061). The scan-derived changes needed for those four subjects
were +0.013, −0.145, −0.046 and −0.052. Thus three subjects required a
decrease while the model requested an increase. This sign mismatch explains
why the average gain is fragile and points to capture-domain feature shift,
not merely a few noisy RealDenseFace targets. A subject-held-out shared bias
fit on the other three 3dMDLab subjects also worsened MAPE from 6.18% to 8.11%
(one of four improved; interval −0.56 to +4.44), so these four identities do
not support a stable global recalibration.

## Pan Shot phone-photo transfer

I also applied the frozen Huber model to nine usable Pan Shot phone subjects.
For each person, DINOv2 features came from the photos nearest +45° and −45°,
matching the two-view training protocol. Preprocessing was matched to training
(full-frame resize to 256×256, then bicubic resize to the 252×252 DINO input).
The model predicted a scalar log-ratio adjustment, applied symmetrically to
the existing FaceStudio alar width. No Pan Shot references were used in model
selection.

Against the existing five-view FaceStudio ratio, nominal MAPE fell from
16.34% to 14.78% (paired subject bootstrap change −1.56 percentage points,
95% interval −2.31 to −0.36; eight subjects improved and one worsened). This
is encouraging phone-domain evidence, but the scan-derived Pan Shot reference
intervals are extremely broad. Both the original and corrected prediction
fell inside every subject's interval. Across all allowable reference values,
the mean candidate-minus-baseline MAPE difference can range from −2.51 to
+4.24 points. The nominal improvement therefore does not establish that the
correction is closer to true anatomy. It is a ratio-only transfer result, not
a metric 3D surface validation. Unlike the 3dMDLab cohort, most Pan Shot
nominal references called for a ratio increase, matching the positive
correction emitted by the RealDenseFace model. The transfer behavior is
therefore capture-cohort dependent.

I then tested a cohort-calibration variant. For each held-out Pan Shot person,
the shared log-ratio offset and its shrinkage were selected using only the
other eight people, with inner leave-one-subject-out selection of mean versus
median offset and shrinkage {0, 0.25, 0.5, 0.75, 1}. The nested calibration
reduced nominal MAPE from 14.78% to 11.27% (seven of nine subjects improved;
paired subject-bootstrap 95% interval for change −8.22 to +2.49 points). This
uses eight labeled target-domain references to calibrate each outer model and
is not zero-shot inference or a usable per-person correction. More
importantly, the broad reference intervals allow the mean change to range
from −10.72 to +20.46 points. Treat this only as evidence that labeled
cohort-level adaptation is worth studying; it does not verify better
anatomical accuracy.

## Decision

This is the most target-aligned correction tested in this sequence: it
predicts the actual alar vertices and improves held-out ratio error in
RealDenseFace. It also improves nominal Pan Shot MAPE, but that dataset's
reference intervals are too broad to confirm the improvement, and the
four-person 3dMDLab scan result remains inconclusive. Keep it research-only.
Do not claim frontier-level accuracy or change the production reconstruction
path. More independent phone-photo captures with metric scans and reviewed
alar/inner-eye marks are needed to establish real capture accuracy.

## Reproduction

- Training and nested CV: `research/train_realdenseface_alar_ridge.py`
- Frozen external transfer: `research/transfer_realdenseface_alar_ridge_3dmdlab.py`
- Direct-ratio transfer: `research/transfer_realdenseface_direct_ratio_ridge_3dmdlab.py`
- Per-view model training: `research/train_realdenseface_per_view_ratio_ridge.py`
- Per-view external transfer: `research/transfer_realdenseface_per_view_ratio_ridge_3dmdlab.py`
- Robust ratio training: `research/train_realdenseface_huber_ratio_ridge.py`
- Robust ratio external transfer: `research/transfer_realdenseface_direct_ratio_ridge_3dmdlab.py` (use `--model research-data/realdenseface-huber-ratio-ridge.json`)
- Pan Shot phone-photo transfer: `research/transfer_realdenseface_huber_ratio_panshot.py`
- Nested Pan Shot cohort calibration: `research/adapt_realdenseface_huber_ratio_panshot_loso.py`
- External scoring: `research/score_3dmdlab_normal_guided_transfer.py`
- Source OOF results: `research-data/realdenseface-alar-ridge-cv.json`
- External results: `research-data/skullptor-normal-estimator/3dmdlab-realdenseface-alar-ridge-score.json`
