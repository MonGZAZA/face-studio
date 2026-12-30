# W83 — Yaw-coverage selector versus random distinct-source selector

## Decision

The deterministic yaw-quantile selector failed the prespecified comparison and is not promoted. A single fixed-seed random selector had lower exact scan RMS than yaw coverage in this paired RDF-232 replay, but W83 samples only one random selector per subject. That scan result is evidence against the tested yaw selector, not enough to establish a general random-selection policy. W84 will measure sensitivity across multiple random seeds.

## Execution and audit

- Colab Pro NVIDIA L4, 22.03 GiB VRAM; job `20261228_183310_agent2_w83_distinct_source_selector_ablation`, exit 0, bridge elapsed 622.77 s (script-reported 583.41 s).
- 232 RDF-232 subjects; exactly five RGB views in each selector arm. Per-source cleanest trajectory instance was selected before either yaw-quantile selection or fixed subject-seeded random selection without replacement.
- All 232 subjects had five unique source photos in both arms. All 2,320 held-out epipolar pair checks passed for the retained context arm.
- 10,000 paired subject-bootstrap resamples. The topology guard checked all 2,552 meshes across 11 methods; zero triangle flips were retained.
- The W83 JSON preserves each arm's selected source IDs and estimated yaw per subject. IDs were used only by the benchmark selector to enforce distinct photos, never as model input or calibration.

## Yaw-quantile minus random-distinct

| Endpoint | Difference | Paired 95% CI |
|---|---:|---:|
| Whole-face RMSE | +0.0914 mm | [−0.0148,+0.1987] |
| Nose RMSE | +0.0377 mm | [−0.0920,+0.1715] |
| Exact 5,023-surface RMS | +0.1812 mm | [+0.0101,+0.3565] |
| `refRatio` APE | +0.0361 percentage points | [−0.3506,+0.4368] |
| `baryRef` APE | +0.3430 percentage points | [−0.0400,+0.7362] |

Positive values mean higher error for yaw-quantile selection. The scan interval excludes zero in the direction favoring this one random draw. Whole-face and nose noninferiority bounds (+0.05 mm) failed, and the ratio APE upper confidence bounds were above zero. Distinct-photo coverage and zero-flip gates passed. The overall gate therefore failed.

## Interpretation and boundary

The primary outcome is a synthetic fixed-photo trajectory replay, not a real-phone capture study. It used neither RDF-11 nor external cohorts and makes no out-of-sample claim. No production code or weights changed. The result motivates repeated-seed random-selector sensitivity analysis; it does not justify promoting random selection from one sampled set.

Full per-subject selector IDs, metrics, bootstrap intervals, context arms, and topology diagnostics: [`agent2_w83_distinct_source_selector_ablation_result.json`](../agent2_colab_explorer/agent2_w83_distinct_source_selector_ablation_result.json). Protocol: [`W83_PROTOCOL.md`](W83_PROTOCOL.md).

## Scope clarification from the W87/W88 audit

The W83 yaw-versus-random source-ID comparison used per-source representatives selected with known synthetic blur/eye-region slot penalties (the same helper documented in W82). This shared oracle-cleaning step is common to both arms, so the paired contrast remains a conditional synthetic source-ID comparison; it is not evidence for a real capture policy or an image-only selector. The random-versus-yaw results should be read only under that oracle representative condition.
