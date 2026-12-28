# W82 protocol — distinct-source five-view epipolar denoising

## Research question

Does robust epipolar correction help when the five reconstruction inputs are five distinct source photographs rather than five resampled slots that can repeat a photo?

## Data evidence

The Colab L4 audit found 5–9 distinct source photographs per RDF-232 subject (histogram: 5:1, 6:35, 7:125, 8:59, 9:12). W81's fixed uniform slots were duplicates for every subject. W82 therefore selects five distinct source IDs per subject before detector/fusion processing. The internal IDs are used only to prevent duplicate source photos in this benchmark selector; no IDs or camera calibration enter the reconstruction input.

## Deterministic selector

For each source ID, choose its cleanest available trajectory instance by minimizing distance from unit synthetic scale, with fixed penalties for the predeclared blur and eye-line stress slots. Sort each source's representative by estimated yaw and select five evenly spaced yaw quantiles. Require exactly five distinct source IDs; abort a subject if fewer than five are available. Do not use target scans, landmark errors, or external-cohort data to select frames.

## Candidate and controls

Use the five distinct RGB views for raw, robust epipolar-corrected, and subject-deranged correction-residual arms, retaining W77 local and count-matched nonlocal controls. For each of the 10 distinct-source pairs, fit the fundamental matrix on alternating landmark indices, evaluate Sampson residual on withheld indices, and compare with a shuffled-index null. Apply only the prespecified lambda=0.25 correction with a 3 px per-pair displacement cap when the pair fit passes its held-out gate.

## Metrics and gates

Report selected source IDs and yaw, number of available distinct photos, held-out pair residuals and inliers, exact five-view support, whole/nose RMSE, continuous registered 5,023-triangle scan RMS, `refRatio`, `baryRef`, and `tgtRatio`, 10,000 paired subject-bootstrap 95% CIs, subject-deranged null, and exact zero retained triangle flips.

Require five unique source photos for every subject, >=95% usable distinct-source pair coverage, scan improvement with paired CIs below zero versus raw/nonlocal/shuffled, whole/nose noninferiority upper bounds <=+0.05 mm, no ratio regression, and zero flips. The study remains synthetic fixed-photo stress on selected source photographs, not a real phone-capture validation. No production edits.

## Result

L4 job `20261228_181421_agent2_w82_distinct_source_epipolar_denoising` completed with exit 0 (558.10 s). All 232 subjects had exactly five distinct source photos selected; all 2,320 distinct-source pairs passed the alternating-index held-out test. The 10,000 paired subject-bootstrap results were candidate minus raw: whole-face −0.0086 mm (95% CI [−0.0424,+0.0247]), nose −0.0081 mm ([−0.0484,+0.0324]), exact scan RMS −0.0161 mm ([−0.0716,+0.0375]), `refRatio` APE −0.1021 pp ([−0.3164,+0.0500]), and `baryRef` APE −0.0572 pp ([−0.2599,+0.1036]). The scan interval crossed zero. Candidate was +0.3185 mm worse than nonlocal scan RMS ([+0.0988,+0.5390]) and −0.0165 mm versus shuffled residual ([−0.0699,+0.0340]), also crossing zero. Coverage, whole/nose noninferiority, ratio and zero-flip gates passed; all three scan-gain gates failed. Zero flips across 2,320 meshes. Rejected; no production change. Full report: [`W82_REPORT.md`](W82_REPORT.md).
