# W78 — Hold ratio-defining landmarks during local-burst fusion

## Literature and dataset scout

- FaceLift (2024) studies semisupervised 3D facial landmark localization and uses multi-frame video for cross-frame consistency. It motivates testing consistency, but does not validate this lightweight landmark-median rule: [arXiv:2405.19646](https://arxiv.org/abs/2405.19646).
- RealDenseFace-Ava256 is a newly listed Hugging Face noncommercial dataset with multi-view RGB and FLAME registrations. It includes camera parameters and is not an independent physical-scan cohort; it is not needed or downloaded for W78: [dataset card](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256).

## Hypothesis

W77’s 40° local landmark consensus improved exact scan RMS and raised support above 90%, but regressed `refRatio` APE. The defined ratio is `||v129-v358|| / ||v133-v362||`. Restoring those four ratio-defining x/y landmarks to each selected frame’s original detector coordinates while retaining local consensus on the other 464 landmarks will remove the ratio regression while retaining scan gains.

## Protocol

- Existing RDF-232 30-step synthetic fixed-photo resampling archive; 232 subjects and 6,960 perturbed frames.
- Exactly five uncalibrated RGB-derived views enter each reconstruction; no calibration, extrinsics, camera IDs, or depth.
- Keep W77 radius 8, yaw tolerance 40°, distinct-source rule, two-neighbor cap, alignment and fusion unchanged.
- Compare raw, W77 full local consensus, ratio-anchor-preserving local consensus, count-matched same-subject nonlocal control, and a deterministic subject-deranged local-residual null. The null transplants the local-minus-raw landmark correction from a different subject onto each recipient’s raw five views.
- Report whole/nose RMSE, exact 5,023-triangle scan RMS, `refRatio` APE, `baryRef` APE and `tgtRatio`; paired 10,000-subject bootstrap; B0-relative topology guard on every output.
- Single Colab Pro NVIDIA L4 job; no new data download or model training.

## Prespecified gate

Require exact scan RMS CI below zero versus raw, count-matched nonlocal and shuffled null; scan RMS upper CI for anchor-preserving minus W77 no greater than +0.05 mm; whole/nose upper CIs versus raw no greater than +0.05 mm; no clear `refRatio` or `baryRef` APE regression; and zero retained triangle flips. Otherwise reject. All inference is synthetic fixed-photo only; no phone-video, RDF-11, external-cohort or production claim.
