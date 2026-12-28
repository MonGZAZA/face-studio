# W81 protocol — cross-view epipolar landmark denoising

## Research question

Can robust epipolar consistency across exactly five uncalibrated RGB views reduce MediaPipe landmark noise enough to improve CGF geometry and continuous scan fit?

## Why test it

FaceLift (CVPR 2024) uses multi-frame video consistency for 3D facial landmark localization, and FlowFace (CVPR 2024) fits dense face geometry across multiple observations. These works motivate testing cross-view consistency; they do not validate this particular epipolar pre-denoiser.

## Feasibility gate

For each RDF-232 subject, detect landmarks in the already selected five RGB frames. Fit all 10 pairwise fundamental matrices using corresponding MediaPipe indices and a robust estimator. Evaluate Sampson residuals on held-out index subsets; do not score the fitted model on only the points used to fit it. Audit pairwise inlier count/fraction, residual distribution, and parameter stability across repeated spatial subsets. Compare against shuffled landmark-index correspondences. Abort before altering landmarks if fits are unstable, fail to beat the shuffled null, or lack adequate pair coverage.

No camera IDs, extrinsics, target scan geometry, or external-cohort data may enter per-scan fitting. The method may use only the five images and their detected landmarks at test time.

## Candidate and controls

- Keep exactly five uncalibrated RGB views and the same selected frames, detector, fusion, and scoring code.
- Compare raw landmarks, a robust Sampson-residual correction with strength selected only inside subject-disjoint RDF-232 GroupKFold, and a subject-deranged correction-residual null.
- Retain W77 local and count-matched nonlocal arms to expose whether any gain is simply generic smoothing.
- Do not add a learned backbone or fit on the locked RDF-11 or external cohorts.

## Metrics and promotion gate

Report pair-fit coverage and held-out-index diagnostics; whole-face and nose RMSE; exact registered 5,023-triangle continuous scan RMS; `refRatio`, `baryRef`, and `tgtRatio` independently; 10,000 paired subject-bootstrap 95% CIs; shuffled/null comparisons; and exact zero retained triangle flips for every mesh.

Promotion requires stable pair fits, scan improvement with paired CIs below zero versus raw and both controls, whole/nose noninferiority upper bounds <=+0.05 mm, no clear ratio regression, >=95% usable pair coverage, and zero flips. Otherwise reject and record the negative result. External and locked cohorts remain unused unless this development gate passes.

## Compute and isolation

All MediaPipe, PyTorch/CUDA, rendering, and bootstrap work runs via `research/colab_bridge.py` on the Colab Pro L4. Code remains under `scripts/agent2_research/`; reports and state remain under `artifacts/agent2_research/`. Production directories remain read-only.

## W81 result and data-quality correction

The first run completed on L4, but the initial pair-fit coverage figure is not valid evidence for independent multi-view consistency: its five uniformly sampled slots reused the same source photo IDs. All 232 subjects had duplicates (227 had three distinct source photos among the five slots; five had four). Although all 2,320 positional pairs passed the alternating-index check, repeated observations of the same source photo inflated that count.

The candidate was rejected even before this audit: epipolar correction minus raw was +0.0162 mm whole-face (95% CI [−0.0120,+0.0450]), +0.0205 mm nose ([+0.0070,+0.0400]), and +0.0245 mm scan RMS ([−0.0233,+0.0742]); `baryRef` APE worsened by +0.0619 pp ([+0.0063,+0.1329]). It was +1.0063 mm scan RMS worse than nonlocal ([+0.7965,+1.2251]) and +0.0431 mm worse than shuffled residual ([−0.0037,+0.0997]). Zero retained flips. Treat pair coverage as invalidated by source repetition; see W81 report and source-diversity audit. W82 will select five distinct source photos before testing epipolar correction.
