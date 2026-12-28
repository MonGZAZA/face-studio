# Wave 41: Reliability-gate domain-shift diagnosis

**Job:** `20261228_032402_agent2_wave41_gate_domain_shift` (successful). **Hardware:** Colab Pro NVIDIA L4. **Training:** RDF-232 only; 3DWF remained evaluation-only, and its labels were not accessed by this diagnostic.

## Findings

The condition gate's five RDF-232 held-out folds selected Ridge alpha 1.0 throughout. RDF OOF predicted candidate-minus-off changes averaged −2.481/−2.463/−1.856 mm for whole/nose/exact-scan, with the gate score below zero for 78.9% of subjects. On 3DWF the frozen model predicted +11.100/+8.297/+7.216 mm, selecting zero corrections among 92 subjects. The score shift explains the external rejection operationally, but does not establish why the underlying model relation changes.

After standardizing 3DWF features with the scaler fit only on RDF-232, mean absolute z was 8.87 and maximum absolute z 111.98; all 92 external subjects had at least one feature above 3 standard deviations. The largest shifts were in raw pixel `logFaceScale` summaries (mean absolute z 76–108), followed by z-spread summaries (about 8–10). This points to a severe input-scale/domain mismatch. Since `logFaceScale` uses pixel IOD without image-size normalization, a feature-definition defect is a plausible explanation; the result is diagnostic, not causal proof.

## Next action

Wave 42 will test a resolution-normalized log-IOD feature while preserving subject-disjoint RDF fitting and the frozen external protocol. It will measure whether this removes the large scale shift and whether OOF, locked RDF-11, and zero-shot 3DWF outcomes change. No 3DWF labels will fit the transform, gate or threshold.

Full output: `artifacts/agent2_colab_explorer/agent2_wave41_gate_domain_shift_result.json`. Script: `research/agent2_wave41_gate_domain_shift_l4.py`.
