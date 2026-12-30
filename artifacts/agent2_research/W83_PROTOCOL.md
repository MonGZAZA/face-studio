# W83 protocol — yaw-coverage selector versus random distinct views

## Research question

Does a deterministic yaw-coverage selector improve five-view reconstruction over choosing five clean, distinct source photos at random?

## Motivation

FaceLift and FlowFace use multiple observations to improve 3D facial consistency, while W82's distinct-source yaw-quantile selector did not give an epipolar correction a scan gain. The selector itself has not yet been isolated. General view-selection work also treats quality and coverage as separate properties, but is not direct evidence for faces. W83 therefore tests the selector with same-subject, same-detector, same-fusion paired controls.

## Arms

- **Yaw coverage:** one cleanest detected trajectory instance per source photo, then five source photos at evenly spaced estimated-yaw quantiles (W82 selector).
- **Random distinct:** one cleanest instance per source photo, then five source IDs sampled without replacement using a fixed subject-specific seed.
- Both arms contain exactly five distinct uncalibrated RGB source photos. No source IDs, targets, or calibration enter reconstruction; IDs only enforce distinctness in this benchmark selector.
- Retain W77 local/nonlocal arms and the W82 epipolar arm for context. The primary selector contrast is yaw-coverage raw fusion minus random-distinct raw fusion.

## Metrics and gate

For each arm, report whole-face and nose RMSE, exact registered 5,023-triangle scan RMS, `refRatio`, `baryRef`, and `tgtRatio`; use 10,000 paired subject-bootstrap 95% CIs. Report both selected source-ID lists and yaw values, five-view coverage, and zero retained flips for every output mesh. The random-distinct selector is the explicit selection null. Promotion of the yaw selector requires scan CI below zero versus random, whole/nose noninferiority upper CIs <=+0.05 mm, no increase in `refRatio` or `baryRef` absolute percentage error (candidate-minus-random 95% CI upper bound <=0), and zero flips. Otherwise keep random/yaw selection research-only.

## Boundary

RDF-232 synthetic fixed-photo trajectory replay only. No RDF-11 or external cohorts until the development gate passes. All detector, fusion and bootstrap work runs through the Colab bridge on the L4. No production edits.
