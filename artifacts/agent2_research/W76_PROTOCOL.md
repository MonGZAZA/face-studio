# W76 — 35° yaw tolerance at radius eight

## Question

W74 and W75 both reached 78.10% support at 25° yaw, and radius 12 was identical to radius 8. W76 changes only the yaw tolerance from 25° to 35° at radius eight to test whether support can rise without sacrificing exact-surface accuracy.

## Fixed protocol

- Existing RDF-232 synthetic fixed-photo resampling archive; no new data.
- Exactly five selected uncalibrated RGB views enter each reconstruction.
- At most two distinct-source neighbors; radius eight; 35° estimated yaw gap.
- Count-matched nonlocal control at |dt| >= 10 with the same 35° yaw gap.
- Compare raw, W70–W74 and nonlocal; keep alignment, fusion, scoring, 10,000 paired subject bootstrap, and B0-relative topology guard fixed.
- One Colab Pro NVIDIA L4 run. No calibration, depth, or camera identifiers enter the model.

## Gate

Require at least 90% support, exact scan RMS CI favoring candidate over raw/W74/nonlocal, whole-face and nose upper CIs <= +0.05 mm, no clear ratio APE regression, and zero retained triangle flips. Otherwise reject. This experiment is synthetic fixed-photo evidence only.
