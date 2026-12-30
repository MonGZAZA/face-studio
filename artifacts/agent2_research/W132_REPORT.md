# W132 report: topology-guard footprint and regional scan-error attribution

## Execution

Colab Pro NVIDIA L4 job `20261229_031343_agent2_w132_guard_footprint_scan_error_audit` completed with exit code 0 in 54.65 seconds (runner-reported runtime 45.06 seconds). It compared guarded W77 local geometry with the guarded W125 full-anchor edit on 232 RDF-232 subjects. Exact nearest-surface squared distances were decomposed over fixed categories: four anchors, 24 one-ring neighbors, and 440 remaining vertices. Paired CIs use 10,000 subject-bootstrap resamples. There were zero flips across 464 guarded meshes.

## Results

Candidate-minus-local mean per-vertex squared distance to the exact scan (mm²):

| Category | Vertices | Difference (95% CI) | Mean guard shift in candidate |
| --- | ---: | ---: | ---: |
| Four anchors | 4 | −7.310 [−8.937, −5.810] | 5.722 mm |
| One-ring | 24 | −10.797 [−13.318, −8.459] | 3.890 mm |
| Remaining mesh | 440 | −1.300 [−1.583, −1.035] | 1.985 mm |

The guard changed an average of 2.40 anchor vertices, 13.07 one-ring vertices, and **76.42 remaining vertices** per subject. The local arm also received guard shifts (mean per-vertex category displacement 0.584, 0.745, and 1.358 mm, respectively). Thus the four-vertex pre-guard edit propagates through a broad portion of the guarded mesh; the measured scan gain is not attributable only to the four anchors.

## Interpretation

All three fixed categories had lower exact scan error under the guarded full-anchor candidate, including the remaining mesh. The substantial guard movement outside the edited neighborhood explains why W131's anchor-level raw displacement can point away from the scan while the whole guarded mesh still improves. W133 will directly compare pre-guard and post-guard scan error and topology to quantify the guard's contribution. This decomposition does not support promoting a candidate.

## Reproducibility and limits

- Protocol: [`W132_PROTOCOL.md`](W132_PROTOCOL.md).
- Runner: [`../../research/agent2_w132_guard_footprint_scan_error_audit.py`](../../research/agent2_w132_guard_footprint_scan_error_audit.py).
- Result: [`../agent2_colab_explorer/agent2_w132_guard_footprint_scan_error_audit_result.json`](../agent2_colab_explorer/agent2_w132_guard_footprint_scan_error_audit_result.json).
- Progress: [`../agent2_colab_explorer/agent2_w132_guard_footprint_scan_error_audit_progress.json`](../agent2_colab_explorer/agent2_w132_guard_footprint_scan_error_audit_progress.json).
- Evidence is RDF-232 development-only; no external or production claim.
