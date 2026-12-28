# Wave 43: Scale-free reliability-gate feature ablation

**Result:** removing scale features restores external selection and improves over B0, but the gate still loses to always-on correction. **Job:** `20261228_033117_agent2_wave43_scale_free_gate` (exit 0), Colab L4 22.03 GB. The 48 retained features are dimensionless per-view ratios and normalized z summaries. Removed six log-scale summaries and 14 absolute candidate/off mesh-displacement magnitude summaries. All fitting and alpha selection used RDF-232 only.

## Results

RDF-232 five-fold subject OOF selected the correction for 222/232 subjects (95.7%); each fold selected Ridge alpha 100. The gate beat off by −2.453 mm whole [−2.856,−2.033], −2.400 mm nose [−2.821,−1.990], and −1.840 mm exact-scan [−2.142,−1.525]. Against always-on correction, differences were +0.023 mm whole [−0.052,+0.102], +0.015 nose [−0.055,+0.087], and +0.018 exact-scan [−0.043,+0.078], all inconclusive. Removing magnitude features therefore did not establish a useful OOF gate over always-on.

The frozen gate selected 11/11 locked RDF-11 subjects, matching always-on. Whole/nose/exact-scan correction deltas were +0.797/+0.531/+0.583 mm vs off, with broad intervals crossing zero; the small locked cohort does not validate that policy.

On external 3DWF, the gate selected 84/92 subjects (91.3%). It beat B0 by −0.3252 pp IOD [−0.3676,−0.2830], but gate minus always-on was **+0.0298 pp IOD [+0.0088,+0.0559]**, significantly favoring always-on. Standardized feature shift fell to mean |z| 2.68 and max 10.12; all 92 still had at least one feature beyond 3σ. The ablation reduced resolution/magnitude sensitivity but did not remove the external shift or outperform the simpler correction policy.

All bootstrap contrasts used 10,000 paired subject resamples. Zero retained triangle flips. External metric is auxiliary symmetric Chamfer/IOD, not exact scan error. No production promotion.

## Next direction

Do not promote the gate. Wave 44 will test whether a reject-option based on RDF-only, subject-held-out feature support can safely abstain on out-of-support inputs, and quantify its coverage-versus-error tradeoff on RDF OOF and locked RDF-11. 3DWF will remain a final zero-shot evaluation set, with no threshold selection on its labels.

Script: `research/agent2_wave43_scale_free_gate_l4.py`. Result: `artifacts/agent2_colab_explorer/agent2_wave43_scale_free_gate_result.json`.
