# Wave 44: RDF-only support reject option

**Result:** the support threshold detects 3DWF as outside RDF feature support, but does not improve accuracy. **Job:** `20261228_033513_agent2_wave44_support_reject_gate` (exit 0), Colab L4 22.03 GB. The gate uses 48 scale-free features from Wave 43. In each RDF-232 outer fold, StandardScaler and Ridge fit on training subjects only. An RMS absolute standardized-feature support cutoff is computed from that fold's training inputs at q90/q95/q99. A held-out correction is accepted only when the Ridge predicts benefit and support is below cutoff. The full RDF-232 model and cutoffs are frozen for RDF-11 and 3DWF.

## RDF-232 OOF coverage and error

At q90, 197/232 subjects were accepted (84.9%). Gate minus always-on was +0.234 mm whole [+0.050,+0.428], +0.211 mm nose [+0.026,+0.399], and +0.184 mm exact-scan [+0.049,+0.327], favoring always-on. At q95, 209/232 (90.1%) were accepted; the contrasts were +0.134/ +0.115/+0.106 mm and all intervals crossed zero. At q99, 219/232 (94.4%) were accepted; +0.057/+0.048/+0.043 mm with intervals also crossing zero. All three policies still beat off fallback on geometric metrics, but no threshold beat always-on.

Locked RDF-11 accepted 9/11, 10/11 and 11/11 at q90/q95/q99. The small locked cohort shows the threshold coverage change but does not establish a reliable error benefit.

## Zero-shot 3DWF

Mean RMS support was 4.235, above every frozen cutoff (1.347, 1.449, 1.902), so all three thresholds rejected all 92 subjects. Each resulting gated mesh used B0; gate-vs-B0 was exactly zero and gate was +0.3550 pp IOD worse than always-on [roughly +0.316 to +0.395 across resampling seeds]. Zero retained flips. Thus the rule is a domain-shift alarm that avoids applying this gate out of support; it does not establish an improved fallback decision because B0 is worse than the measured always-on 3DWF correction.

All comparisons use 10,000 paired subject bootstrap resamples. External scoring is auxiliary symmetric Chamfer/IOD, not exact scan distance. No external labels fit any scaler, threshold or gate. No promotion.

## Next experiment

Wave 45 will test a robust median/MAD support metric against the same RDF-only threshold protocol and locked external holdouts, checking whether the q95 choice is stable to outlier-heavy features. The method will remain evaluation-only unless both RDF OOF and locked/external evidence support it.

Script: `research/agent2_wave44_support_reject_gate_l4.py`. Full result: `artifacts/agent2_colab_explorer/agent2_wave44_support_reject_gate_result.json`.
