# Paper-ready method and evaluation protocol

## Working title

**Scan-supervised cross-view endpoint correction for metric facial ratios from
five phone photographs**

## Problem

Given five ordinary photographs of one person, estimate the 3-D ratio

\[
 r = \frac{\|A_R-A_L\|}{\|E_R-E_L\|},
\]

where (A_R,A_L) are bilateral nasal endpoints and (E_R,E_L) are inner-eye
endpoints. The challenge is that a detector can move the same anatomical point
differently as yaw, crop, lighting, and capture domain change.

## Proposed method

1. Run the frozen landmark/mesh reconstruction on all five views.
2. Project reconstructed endpoint locations back into every input image.
3. Compute normalized detector-to-mesh residuals for all four target endpoints.
4. Pool residuals across views using a permutation-invariant feature vector
   (mean, median, spread, extrema, and residual norms), together with the raw
   ratio.
5. Predict four 3-D endpoint offsets with a ridge head trained on independent
   scan-defined endpoint marks.
6. Apply the predicted offsets in the reconstructed mesh frame and measure one
   corrected subject-level ratio.

The main model is the **set-invariant endpoint head**. A yaw-ordered pairwise
head, which adds mirrored-view sums and differences, is an ablation rather than
the primary method because it did not generalize as well in cohort holdout.

## Why this is a research contribution

Existing work covers multi-view-consistent landmark learning, semi-supervised
3-D landmark lifting, and cross-domain detector refinement. The narrower gap is
an evaluated correction of scan-defined bilateral ratio endpoints from a fixed
five-phone protocol. The contribution is the combination of endpoint-level
rather than scalar correction, cross-view residual features, scan supervision,
subject- and cohort-held-out evaluation, and explicit domain-transfer analysis.

## Baselines and executed results

The frozen AST-Face benchmark uses the same 97-subject, 485-image manifest for
UVFaceFusion and VGGTFace. Both official models completed all requested inputs
with zero inference failures. On the 96-subject intersection with valid Face
Studio replay:

| Method | MAPE |
|---|---:|
| Face Studio | 14.2141% |
| UVFaceFusion | 6.5654% |
| VGGTFace | 27.3429% |
| UVFaceFusion + training-fold calibration | 3.2115% |
| VGGTFace + training-fold calibration | 10.4871% |

On the nine-subject Pan Shot real-photo transfer cohort:

| Method | MAPE |
|---|---:|
| Original Face Studio | 16.3379% |
| Photo settings | 15.3511% |
| Set-invariant endpoint correction | 15.6928% |
| Pairwise endpoint correction | 15.2331% |
| Calibrated UVFaceFusion | 22.7893% |

The nominal pairwise improvement is not statistically confirmed under the
reference intervals. In leave-one-cohort-out Multiface evaluation, the pooled
set-invariant head reached 9.48% versus 13.12% for raw UVFaceFusion, while the
pairwise head reached 9.96%. External transfer remained difficult: 14.78% on
one 4DMaja case, 20.08% on two Stirling cases, and 55.23% on four valid CaFCA
pseudo-reference cases.

## Required experimental design for the final paper

- Acquire a larger cohort with synchronized five-view phone images and a
  metric 3-D scan for every subject.
- Mark the four ratio endpoints on the scan with a documented annotation
  protocol, preferably with two independent raters.
- Split by subject, never by image; preserve all five views in one split.
- Freeze detector, crop, camera, and preprocessing settings before training.
- Compare original Face Studio, raw UVFaceFusion, calibrated UVFaceFusion,
  set-invariant correction, and pairwise correction.
- Report MAPE, median, p90, endpoint error in millimetres, runtime, paired
  bootstrap intervals, and a sign-flip/permutation test.
- Include ablations for no scan supervision, no cross-view context, no
  confidence statistics, and scalar-only calibration.

## Current limitation

The current scan-supervised rows are small and mostly studio-capture data.
Therefore the correction is a validated research prototype, not a deployment
model. The original Face Studio/photo-settings pipeline remains the safest
deployment baseline until a real phone-plus-scan cohort confirms a gain.

