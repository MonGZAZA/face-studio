# Wave 45: Robust median/MAD feature-support threshold

**Result:** robust support scaling did not change the decision. **Job:** `20261228_033931_agent2_wave45_mad_support_gate` (exit 0), Colab L4 22.03 GB. The 48-feature scale-free gate was unchanged. For each fold, feature medians and 1.4826×MAD scales were fit on RDF training subjects only; zero-MAD dimensions fell back to training standard deviation. Support is RMS robust z distance. Cutoffs use training-only q90/q95/q99.

## Results

RDF-232 OOF accepted 200/232 (86.2%), 212/232 (91.4%) and 219/232 (94.4%) at q90/q95/q99. q90 gate-minus-always-on was +0.251 mm whole [+0.083,+0.435], +0.222 mm nose [+0.049,+0.400], and +0.196 mm exact-scan [+0.070,+0.332], favoring always-on. q95 and q99 intervals crossed zero for these comparisons. Locked RDF-11 coverage was 9/11, 10/11 and 11/11.

On 3DWF, mean robust support was 4.159 versus frozen q90/q95/q99 cutoffs of 1.562/1.831/2.679. All thresholds rejected all 92 identities, so the policy fell back to B0 and remained +0.355 pp IOD worse than always-on [intervals about +0.316 to +0.395]. Robust MAD scaling did not recover any external coverage. Zero retained triangle flips; bootstrap count 10,000 per paired metric. No promotion.

## Next question

These gates predict whole/nose/exact-scan millimeter deltas, but external 3DWF is evaluated with symmetric Chamfer normalized by IOD. The label and metric mismatch may contribute to failed transfer. Wave 46 will build an RDF-only auxiliary surface metric using the same normalized symmetric Chamfer form as 3DWF, fit a subject-disjoint gate to that target, and test the frozen model on 3DWF without using its labels for fitting. Any differences in alignment or scan representation will be stated as limitations.

Script: `research/agent2_wave45_mad_support_gate_l4.py`. Full result: `artifacts/agent2_colab_explorer/agent2_wave45_mad_support_gate_result.json`.
