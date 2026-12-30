# W81 — Cross-view epipolar landmark denoising

## Decision

No promotion. The candidate failed the scan and `baryRef` gates. A post-run source audit also showed the nominal five-view inputs repeated source photographs, invalidating the reported 100% pair-fit coverage as evidence for independent cross-view geometry.

## Run

- Colab Pro NVIDIA L4, 22.03 GiB VRAM; job `20261228_175701_agent2_w81_cross_view_epipolar_landmark_denoising`, exit 0, 556.04 s.
- 232 RDF subjects; 6,960 attempted synthetic fixed-photo trajectory slots; five selected RGB slots per fusion.
- For each of the 10 positional pairs, a robust fundamental matrix was fit on alternating landmark indices, evaluated on withheld indices, and compared against shuffled-index correspondences. The bounded correction used lambda 0.25 and a 3 px per-pair correction cap.
- The run reported 2,320/2,320 usable positional pairs. This count is superseded by the source audit below.
- 10,000 paired subject-bootstrap resamples; the topology guard checked 2,320 meshes and retained zero flips.

## Source-identity audit

Each subject's five uniformly sampled slots contained repeated source photos: 227 subjects had three unique source IDs and five had four. Therefore, repeated observations of the same photo were counted as separate pair fits. A follow-up L4 audit of the full 30-slot trajectory found 5–9 distinct source photos for each subject (counts: 5:1, 6:35, 7:125, 8:59, 9:12). W81's full pair coverage is not evidence of independent five-view coverage. W82 uses five distinct source photos per subject.

## Candidate versus raw

Values are candidate minus raw; distances are mm and ratio APE differences are percentage points.

| Endpoint | Difference | 95% CI |
|---|---:|---:|
| Whole-face RMSE | +0.0162 | [−0.0120,+0.0450] |
| Nose RMSE | +0.0205 | [+0.0070,+0.0400] |
| Exact 5,023-surface RMS | +0.0245 | [−0.0233,+0.0742] |
| `refRatio` APE | +0.0397 pp | [−0.0309,+0.1115] |
| `baryRef` APE | +0.0619 pp | [+0.0063,+0.1329] |

The scan interval crosses zero. Relative to the count-matched nonlocal arm, epipolar correction was +1.0063 mm worse in scan RMS (95% CI [+0.7965,+1.2251]); relative to the subject-deranged residual null, it was +0.0431 mm worse (CI [−0.0037,+0.0997]). The `baryRef` regression is clear. The nominal pair-coverage gate is invalidated by repeated-source contamination; the outcome remains rejected regardless.

## Claim boundary and artifacts

This is a synthetic fixed-photo replay, not a real phone-video or five-distinct-photo test. No RDF-11 or external cohort was used; no production files or weights changed. Full metrics and diagnostics: [`agent2_w81_cross_view_epipolar_landmark_denoising_result.json`](../agent2_colab_explorer/agent2_w81_cross_view_epipolar_landmark_denoising_result.json). Full trajectory source-ID inventory: [`agent2_w81_source_view_diversity_audit_retry_result.json`](../agent2_colab_explorer/agent2_w81_source_view_diversity_audit_retry_result.json).
