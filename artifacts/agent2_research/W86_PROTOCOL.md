# W86 protocol - image-only score component ablation

## Hypothesis

W85's combined face-crop sharpness and eye-openness score increased whole-face and nose RMSE while scan RMS was inconclusive. The component ablation will determine whether either observable signal behaves differently by itself, without changing which five source photos are evaluated.

## Design

- Freeze the same five yaw-selected source IDs for each RDF-232 subject.
- Compare four frame-representative arms on those source IDs: sequence-aware baseline; robust-z log face-crop Laplacian sharpness only; robust-z mean left/right eye openness only; and the W85 combined score `sharpness_z + 0.5 * eye_openness_z`.
- Use the same RGB/landmark inputs and robust normalization over detected frames within subject. No sequence index, injected-stress label, subject identity, target scan, or camera calibration may enter any image-only score.
- Report selected source IDs, selected frame indices for audit only, each score component, whole/nose RMSE, exact 5,023-surface RMS, `refRatio`, `baryRef`, `tgtRatio`, paired 10,000-subject-bootstrap CIs, and zero-flip topology checks. No tuning on target metrics; any apparent winner requires a new locked/external confirmation.

## Boundary and compute

Synthetic fixed-photo trajectory replay only; no real phone capture claim. All detector, fusion, scan scoring and bootstrap work runs on the Colab Pro NVIDIA L4 through `research/colab_bridge.py`. No production edits.
