# W148 report: signed-ratio-error direction diagnostic

## Result

W148 completed on the NVIDIA L4 in 46.0 seconds on 232 RDF-232 subjects. Subjects were split only by the sign of raw `log(rawRatio / targetBaryRatio)`: 152 overestimated and 80 underestimated. There were zero exact-zero subjects and zero retained flips across 464 guarded meshes. CIs use 10,000 paired subject-bootstrap resamples.

For subjects whose raw ratio was above target (n=152), weighted-minus-raw `baryRef` APE improved **−0.338 pp** [95% CI −0.696, −0.031]. Their scan RMS change was **−0.074 mm** [−0.225, +0.083], inconclusive.

For subjects whose raw ratio was below target (n=80), `baryRef` APE worsened **+1.029 pp** [+0.731, +1.334], while scan RMS improved **−0.391 mm** [−0.655, −0.150].

The between-group difference in `baryRef` APE change (overestimate minus underestimate) was **−1.368 pp** [−1.821, −0.940]. Signed log-ratio residual moved downward in both groups, consistent with the denominator-edge increase from W147. The same fixed weighting therefore corrects the overestimated group and worsens absolute ratio error in the underestimated group, where it also gives the larger scan gain.

## Decision

This is a target-defined diagnostic, not an inference-time selector. Do not use the target sign to switch methods or alter the candidate. W149 will test whether a fixed, subject-disjoint image-only classifier can predict this sign from the five RGB-derived inputs. It will be diagnostic only; no adaptive correction will be built or promoted from this experiment.

## Evidence

- Protocol: [`W148_PROTOCOL.md`](W148_PROTOCOL.md)
- Result: `artifacts/agent2_colab_explorer/agent2_w148_signed_ratio_direction_result.json`
- Progress: `artifacts/agent2_colab_explorer/agent2_w148_signed_ratio_direction_progress.json`
- Job: `20261229_050221_agent2_w148_signed_ratio_direction` (exit 0; L4)
