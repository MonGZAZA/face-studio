# W79 — Three-scale landmark test-time augmentation

## Literature and data context

FaceLift (2024) uses in-the-wild video for 3D landmark consistency; that supports testing consistency, but does not validate this TTA recipe: [arXiv:2405.19646](https://arxiv.org/abs/2405.19646). RealDenseFace-Ava256 lists RGB, FLAME registrations and calibration on Hugging Face under a noncommercial license. It is not an independent scan cohort and is not required here: [dataset card](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256).

## Hypothesis

For the same five selected RGB views, averaging MediaPipe outputs from centered image scales 0.9, 1.0 and 1.1 after exact inverse coordinate mapping will reduce exact 5,023-triangle scan RMS versus single-scale inference, without degrading face/nose or either ratio endpoint.

## Fixed protocol

- Existing RDF-232 source-photo archive with synthetic scale, blur and eye-line stress; 232 subjects, 6,960 frames.
- Use original detector results to select the same five uniform views. Apply the two extra scale passes only to those five selected RGB images per subject.
- Resized/cropped or padded images retain the original tensor dimensions. Transform x/y with `(prediction - center_offset) / scale`; transform z back by dividing by scale. Average the three mapped 468×3 predictions.
- Compare raw single-scale, W77 local burst, count-matched same-subject nonlocal, multi-scale TTA, and a deterministic subject-deranged TTA-minus-raw residual null.
- Every reconstruction gets exactly five uncalibrated RGB-derived views; no extrinsics, camera IDs, calibration, or depth.
- Report whole/nose RMSE, exact scan RMS, `refRatio` APE, `baryRef` APE and `tgtRatio`; paired 10,000-subject bootstrap; B0-relative topology guard for every mesh.
- Tier B Colab L4 only. No training and no external data staged.

## Gate

Require three-scale detections on at least 95% of selected frames; scan RMS CI below zero versus raw, nonlocal and shuffled residual null; whole-face and nose upper CIs versus raw <= +0.05 mm; no clear regression in either ratio APE; zero retained triangle flips. Otherwise reject. Evidence is synthetic fixed-photo only.
