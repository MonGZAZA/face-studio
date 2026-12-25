# Revised research plan: learning the anatomical contribution of each photograph

Working title: **Counterfactual View Supervision for Anatomy-Preserving Few-View 3D Face Reconstruction**.

## Core hypothesis

A replacement photograph can improve one anatomical region while degrading another. The training signal is therefore the signed change in scan-derived regional error caused by replacing one image in an otherwise fixed five-photo context:

\[
U(v,r\mid C)=E_r(F(C),G)-E_r(F(C\cup\{v\}),G)
\]

Positive utility means the candidate lowers error for region `r`; negative utility means it harms that region. Ground-truth geometry is used only to create training labels and oracle diagnostics. It is never available at inference.

## Proposed system

1. Start with the current Face Studio five-photo reconstruction.
2. Extract target-free per-view evidence: landmarks, estimated pose, visibility, reprojection residuals, image quality and frozen image features.
3. Predict signed regional utility and/or within-context candidate ranking with a permutation-invariant four-view context encoder.
4. Fuse regional evidence and apply a topology-constrained mesh refinement.
5. Recompute all ratios from the final mesh, while reporting full-face, regional surface, landmark and ratio metrics separately.

## First milestone and falsification rule

Use the existing RealDenseFace-Ava256 staged views with identity-disjoint splits. For each eligible identity, construct exactly five-photo candidates by replacing one photo in a fixed four-photo context. Establish the reference-informed oracle before training. If the oracle has no meaningful regional gain, abandon this direction. If utility is not predictable on unseen identities, do not claim a learned view-contribution method.

## Current executed evidence

- The oracle has different best candidates for nose, eyes, mouth and jaw.
- A target-free selector improves the locked validation ratio from 14.9504% to 13.2668% MAPE and improves 9/11 identities.
- Region-specific oracle gains are substantial for nose, mouth and jaw, but eye utility is difficult to predict.
- Geometry/camera/relative-target/RGB/DINOv2/pairwise eye predictors all degraded eye error on the locked validation cohort. No eye fusion is enabled in production.
- A frozen DINOv2 eye-crop embedding cache and a pairwise ranking control are retained as negative-result artifacts.

## Required controls

Compare original Face Studio, calibrated Face Studio, UVFaceFusion, calibrated UVFaceFusion, VGGTFace, visibility-only fusion, standard attention, omission uncertainty, whole-face utility, regional utility, regional utility plus ranking, graph refinement and shuffled labels. Use the same subjects, five-photo candidates, preprocessing, alignment, metrics and subject-disjoint splits. Select hyperparameters only in training folds and report paired bootstrap intervals.

## Literature boundary

FaceLift is the closest useful architectural lead for visibility-aware multi-view landmark lifting, but it does not establish this exact signed regional counterfactual utility objective. No exact prior match has been verified. The paper contribution must therefore be the controlled benchmark plus demonstrated held-out improvement, not the name of the architecture alone.

## Decision

Continue with a visibility-aware geometric refinement for nose/mouth/jaw only after an ablation shows a joint mesh-and-ratio gain. Treat the eye result as a failed hypothesis until a new representation passes the locked validation gate. Do not select a model from the external test cohort or promote ratio-only gains that worsen scan surface error.

Reproduction entry points: `research/run_research_audit.ps1`, `research/evaluate_counterfactual_utility_predictability.py`, `research/evaluate_dinov2_eye_utility.py`, and `research/evaluate_pairwise_eye_utility.py`.
