# W134 report: magnitude-matched random anchor-direction null

## Execution

Colab Pro NVIDIA L4 job `20261229_032138_agent2_w134_magnitude_matched_anchor_null` completed with exit code 0 in 94.42 seconds (runner-reported runtime 90.37 seconds). It evaluated local, W125 full-anchor, and ten fixed isotropic direction nulls on 232 RDF-232 subjects. Every null preserved each subject-anchor raw-minus-local displacement magnitude and changed only its direction. All **2,784 guarded meshes retained zero flips**.

## Results

Exact scan RMS means (mm): local **19.8832**; W125 full-anchor **19.8366**; magnitude-matched random nulls **19.8512–19.8609**. Paired full-anchor-minus-local was **−0.04665 mm** [95% CI −0.05650,−0.03767]. Full-anchor minus the per-subject mean of ten random nulls was **−0.01911 mm** [−0.02576,−0.01301]. The full-anchor candidate had lower scan RMS than the mean random null on **65.1%** of subjects.

Every fixed random null also beat local: null-minus-local scan RMS ranged from **−0.02234 to −0.03201 mm**, with each 95% CI below zero. Thus matched-magnitude perturbations plus the guard explain part of the gain; the raw correction direction adds a further average 0.0191 mm advantage over these ten null seeds. This comparison is specific to the prespecified null construction and is not a promotion test.

## Interpretation

The raw anchor direction carries some exact-scan signal beyond the topology guard's response to a same-magnitude perturbation. The pre-guard edit itself had no scan gain in W133, so the signal appears through the direction-dependent guard interaction. W135 will audit the guard displacement's alignment with the pre-guard exact scan residual across the fixed full and null arms. No gate was changed and no arm was promoted.

## Reproducibility and limits

- Protocol: [`W134_PROTOCOL.md`](W134_PROTOCOL.md).
- Runner: [`../../research/agent2_w134_magnitude_matched_anchor_null.py`](../../research/agent2_w134_magnitude_matched_anchor_null.py).
- Result: [`../agent2_colab_explorer/agent2_w134_magnitude_matched_anchor_null_result.json`](../agent2_colab_explorer/agent2_w134_magnitude_matched_anchor_null_result.json).
- Progress: [`../agent2_colab_explorer/agent2_w134_magnitude_matched_anchor_null_progress.json`](../agent2_colab_explorer/agent2_w134_magnitude_matched_anchor_null_progress.json).
- RDF-232 development-only diagnostic; no external or production claim.
