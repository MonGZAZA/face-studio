# W149 protocol: image-only prediction of signed ratio-error direction

## Question

Can a frozen low-dimensional classifier predict whether raw five-view fusion overestimates or underestimates the target-derived barycentric ratio, using only features computed from the five uncalibrated RGB landmark inputs and the raw fused mesh?

## Label and features

Label is `log(rawRatio / targetBaryRatio) > 0` from the raw fused mesh after the same B0-relative topology guard used in W148; the target ratio is used only as the development label. The input-only raw fused ratio feature uses that same guarded raw mesh. Other frozen features are the mean and standard deviation of per-view 2D log ratios from landmarks `[129,358]` and `[133,362]`, plus median and standard deviation of the W143 normalized cross-view residuals. No target coordinates, camera IDs, or other subject metadata enter features.

## Model and evaluation

Use one fixed `StandardScaler + LogisticRegression(C=1, class_weight='balanced', solver='lbfgs')` pipeline, 5-fold shuffled stratified subject-disjoint OOF prediction with seed 2026149. Report OOF ROC AUC, balanced accuracy at probability 0.5, Brier score, log loss, class counts, and 10,000 subject-bootstrap CIs. Compare ROC AUC with the fixed 0.5 chance reference and run a 999-permutation cross-validation label null using the frozen pipeline and split policy. No tuning, feature selection, threshold adjustment, subgroup model, or candidate correction.

**Label-alignment correction:** the first run used an unguarded raw fused ratio, while W148 defines groups from the guarded raw mesh. That run is preserved as `agent2_w149_unguarded_label_implementation_check_result.json` and is non-confirmatory for W148's sign. The corrected run applies the frozen guard before deriving the label and the raw-ratio feature; the feature set, model, folds, and seeds are unchanged.

## Scope

RDF-232 development only. RDF-11 and every external cohort remain closed. Run through Colab Pro NVIDIA L4. The output is a diagnostic of whether an image-only signal may predict the target-defined error direction; it is not a reconstruction-accuracy result and cannot authorize production changes.

## Motivation

W148 found the fixed W143 weight rule reduced `baryRef` APE for the 152 raw-overestimate subjects but increased it for the 80 raw-underestimate subjects, while both groups improved signed log residual. This preregistered check asks whether the direction is predictable without using target data at inference. See [`W148_REPORT.md`](W148_REPORT.md).
