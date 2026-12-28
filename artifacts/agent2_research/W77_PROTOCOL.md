# W77 — 40° yaw tolerance at radius eight

## Question

W76 reached 89.57% support at 35° yaw, just below the 90% gate, while scan gain over W74 was inconclusive and `refRatio` APE regressed. W77 changes only yaw tolerance from 35° to 40° at radius eight to measure the coverage/accuracy tradeoff.

## Fixed protocol

Reuse the existing RDF-232 synthetic fixed-photo archive; exactly five uncalibrated RGB views per reconstruction; radius eight, at most two distinct-source neighbors, 40° estimated yaw gap; count-matched nonlocal control at |dt| >= 10; compare raw, W70–W74 and nonlocal; paired 10,000-subject bootstrap and B0-relative topology guard; one Colab Pro NVIDIA L4 job.

## Gate

Require at least 90% support, exact scan RMS CI favoring candidate over raw/W74/nonlocal, whole-face and nose upper CIs <= +0.05 mm, no clear ratio APE regression, and zero retained triangle flips. Synthetic fixed-photo evidence only.
