# W87 protocol: image-only selector stress avoidance audit

## Question and motivation

W85/W86 showed that the image-only selectors did not establish better reconstruction geometry. Before considering any further capture heuristic, test the narrower prerequisite: do their frozen choices avoid the synthetic blur conditions they were intended to recognize more often than the sequence-aware baseline?

Recent view-selection studies use image-quality signals in conjunction with multi-view context or coverage; those results do not validate these simple face-specific signals. W87 therefore tests the exact fixed W86 selector against known synthetic perturbation labels, without fitting weights or consulting reconstruction targets.

## Frozen input and design

Input is the collected W86 per-subject selection audit for RDF-232. Each arm selects exactly one frame in each of the same five source-photo IDs. Baseline and three image-only arms are compared within subject. Known injected global blur slots are `5, 6, 17, 18, 26`; eye-region blur slots are `10, 11, 24`; their union is the primary any-injected-blur endpoint.

For each subject, count selected stressed slots per arm. Estimand is baseline count minus candidate count; positive values mean fewer synthetic stressed frames selected by the candidate. Primary family: three candidate-versus-baseline contrasts on the union endpoint, 10,000 paired-subject bootstrap resamples and Bonferroni-adjusted two-sided percentile intervals (familywise 95%). Global and eye-region components are secondary descriptive results with marginal 95% intervals. All five source IDs must match and all 232 subjects must be present.

## Interpretation limits

This audit measures avoidance of deterministic synthetic blur tags only. It does not validate real camera capture, head-angle quality, face tracking, or reconstruction improvement. No production change or promotion can follow from this audit alone. Any next experiment must use real capture data or a prespecified held-out quality challenge.

## Literature boundary

- [Active View Selector (2025)](https://arxiv.org/abs/2506.19844) uses cross-reference image quality in a multi-view setting; it is methodological motivation, not evidence for this face selector.
- [QCS-VGGT (2026)](https://www.mdpi.com/2079-9292/15/23/5727) combines image quality and coverage for a different 3D reconstruction setting; no direct claim transfers to RDF.
