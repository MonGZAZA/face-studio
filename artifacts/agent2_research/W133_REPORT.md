# W133 report: pre-guard versus post-guard scan-error audit

## Execution

Colab Pro NVIDIA L4 job `20261229_031723_agent2_w133_prepost_guard_surface_error_audit` completed with exit code 0 (runner-reported runtime 54.20 seconds). It evaluated 232 RDF-232 subjects and four meshes per subject: local/full-anchor before and after topology guard. Exact nearest-surface distances were decomposed into the four anchors, 24 one-ring vertices, and 440 remaining vertices. The guarded pair had zero retained flips.

## Results

Exact scan RMS (mm): unguarded local **20.7758**, unguarded full-anchor **20.7764**, guarded local **19.8832**, guarded full-anchor **19.8366**. The unguarded full-anchor minus local difference was **+0.00061 mm** [95% CI +0.00025,+0.00101], a small regression. After guarding, full-anchor minus local was **−0.04665 mm** [−0.05606,−0.03777].

The guard reduced scan RMS versus each arm's own pre-guard mesh:

- Full-anchor: **−0.9399 mm** [−1.1269,−0.7709].
- Local: **−0.8926 mm** [−1.0756,−0.7188].

The paired advantage of the guarded full-anchor arm over guarded local is approximately 0.047 mm; the four-vertex edit by itself did not improve exact scan RMS before guarding. Pre-guard orientation reversals relative to B0 numbered 416 for local and 991 for full-anchor across the cohort; the guard reduced retained flips to zero.

The guard changed an average of **42.1** local vertices and **91.1** full-anchor vertices per subject. The full-anchor guard effect reduced per-vertex squared scan distance versus its own pre-guard mesh in all categories: anchors −12.854 mm² [−15.654,−10.361], one-ring −17.697 [−20.902,−14.712], and remaining vertices −42.302 [−51.402,−33.762].

## Interpretation

The observed W125 scan gain is an interaction with the topology guard, rather than a direct benefit from the unguarded four-anchor displacement. The guard substantially changes both local and full-anchor meshes, and it changes more vertices for the full-anchor arm. W134 will compare the raw-anchor direction with magnitude-matched random anchor directions under the same guard. No candidate is promoted from this diagnostic.

## Reproducibility and limits

- Protocol: [`W133_PROTOCOL.md`](W133_PROTOCOL.md).
- Runner: [`../../research/agent2_w133_prepost_guard_surface_error_audit.py`](../../research/agent2_w133_prepost_guard_surface_error_audit.py).
- Result: [`../agent2_colab_explorer/agent2_w133_prepost_guard_surface_error_audit_result.json`](../agent2_colab_explorer/agent2_w133_prepost_guard_surface_error_audit_result.json).
- Progress: [`../agent2_colab_explorer/agent2_w133_prepost_guard_surface_error_audit_progress.json`](../agent2_colab_explorer/agent2_w133_prepost_guard_surface_error_audit_progress.json).
- RDF-232 development diagnostic only; no external or production claim.
