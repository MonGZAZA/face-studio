# W82 — Distinct-source five-view epipolar denoising

## Decision

Rejected for promotion. Five unique source photos were used for every subject, and the pair-fit held-out checks passed, but the denoising did not produce a statistically established scan-surface gain. It was significantly worse than the count-matched nonlocal control. Zero triangle flips were retained.

## Execution

- Colab Pro NVIDIA L4, 22.03 GiB VRAM; job `20261228_181421_agent2_w82_distinct_source_epipolar_denoising`, exit 0, 558.10 s.
- 232 RDF-232 subjects, exactly five distinct source photos per fusion.
- Per-source clean-frame selection followed by five evenly spaced yaw quantiles. Source IDs were used only to reject duplicate photos in the benchmark selector; no ID or calibration entered reconstruction.
- All 2,320 distinct-source pairs passed alternating-index robust fundamental-matrix fitting and held-out Sampson comparison against shuffled-index correspondences.
- Prespecified lambda 0.25 correction, capped at 3 px per pair. Ten thousand paired subject-bootstrap resamples. Zero flips across 2,320 topology-guarded meshes.

## Candidate minus raw

| Endpoint | Difference | 95% CI |
|---|---:|---:|
| Whole-face RMSE | −0.0086 mm | [−0.0424,+0.0247] |
| Nose RMSE | −0.0081 mm | [−0.0484,+0.0324] |
| Exact 5,023-surface RMS | −0.0161 mm | [−0.0716,+0.0375] |
| `refRatio` APE | −0.1021 pp | [−0.3164,+0.0500] |
| `baryRef` APE | −0.0572 pp | [−0.2599,+0.1036] |

The scan interval crosses zero. Against the nonlocal control, the candidate was +0.3185 mm worse (95% CI [+0.0988,+0.5390]). Against the subject-shuffled residual null, it was −0.0165 mm (CI [−0.0699,+0.0340]), also inconclusive. Coverage, whole/nose noninferiority, ratio and topology gates passed; the raw, nonlocal and shuffled scan-gain gates failed.

## Claim boundary

The underlying sequence is a synthetic fixed-photo trajectory replay. This result is not real-phone capture validation and does not establish performance on arbitrary five-image sessions. No RDF-11 or external cohort was used. No production files or weights changed.

Full per-subject measurements and pair diagnostics are in [`agent2_w82_distinct_source_epipolar_denoising_result.json`](../agent2_colab_explorer/agent2_w82_distinct_source_epipolar_denoising_result.json).
