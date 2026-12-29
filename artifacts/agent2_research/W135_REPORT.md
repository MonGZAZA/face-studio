# W135 report: topology-guard displacement alignment audit

## Execution

Colab Pro NVIDIA L4 job `20261229_032555_agent2_w135_guard_displacement_alignment_audit` completed with exit code 0 in 104.22 seconds (runner-reported runtime 92.54 seconds). It evaluated 232 RDF-232 subjects, local and full-anchor arms, and the ten W134 fixed magnitude-matched random controls. Guarded meshes had zero retained flips. For each vertex, the guard displacement was compared with the pre-guard vector toward the exact nearest scan point.

## Full-anchor minus mean random-null displacement

| Category | Cosine difference (95% CI) | Toward-scan projection difference (mm, 95% CI) |
| --- | ---: | ---: |
| Four anchors | −0.0173 [−0.0368,+0.0024] | −0.2442 [−0.4715,−0.0165] |
| One-ring | +0.0505 [+0.0368,+0.0640] | +0.3014 [+0.2041,+0.4011] |
| Remaining mesh | +0.0070 [+0.0053,+0.0088] | +0.0386 [+0.0234,+0.0549] |

Positive projection means the guard moves toward the scan. The full-anchor guard motion is more scan-directed than the random nulls at the one-ring and remaining vertices, but less scan-directed at the four anchors. These are subject-bootstrap CIs over 232 subjects, averaging the fixed ten null arms per subject.

## Decision and next test

The W125 scan advantage appears to come from how its direction changes the guard response around the anchors, rather than from the anchor vertices moving toward the scan. W136 tests one fixed target-free intervention: keep numerator anchors local, transfer the two denominator anchors, and apply the already tested half-strength average correction to their one-ring neighborhood using all four raw-minus-local anchor deltas. It remains development-only with the unchanged strict gate.

## Reproducibility and limits

- Protocol: [`W135_PROTOCOL.md`](W135_PROTOCOL.md).
- Runner: [`../../research/agent2_w135_guard_displacement_alignment_audit.py`](../../research/agent2_w135_guard_displacement_alignment_audit.py).
- Result: [`../agent2_colab_explorer/agent2_w135_guard_displacement_alignment_audit_result.json`](../agent2_colab_explorer/agent2_w135_guard_displacement_alignment_audit_result.json).
- Progress: [`../agent2_colab_explorer/agent2_w135_guard_displacement_alignment_audit_progress.json`](../agent2_colab_explorer/agent2_w135_guard_displacement_alignment_audit_progress.json).
- RDF-232 diagnostic only; no external or production claim.
