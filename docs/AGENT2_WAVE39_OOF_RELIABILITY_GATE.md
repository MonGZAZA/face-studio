# Wave 39: Subject-disjoint reliability gate for the perspective correction

**Status:** research-only result; not promoted. **Runtime:** Google Colab Pro NVIDIA L4, 22.03 GB VRAM. **Job:** `20261228_031214_agent2_wave39_oof_reliability_gate_r2` (successful retry). **Bootstrap:** 10,000 paired subject resamples per contrast. **Final topology flips:** 0.

## Protocol

For each of six temporal view policies, 68 inference-time features summarize five-view geometry, pose/scale/z and the predicted mesh displacement between perspective-on and perspective-off candidates. A multi-output Ridge model predicts candidate-minus-off whole-face, nose and exact-scan error. Ridge strength is selected in inner subject-grouped folds; the outer evaluation uses five subject-disjoint GroupKFold partitions of RDF-232. The candidate is used only when the mean of the three predicted error deltas is below zero. A model fit on all RDF-232 subjects is then frozen for locked RDF-11. No target from RDF-11 enters fitting or selection.

## Condition-policy results

Negative deltas mean lower error than the named comparator. For RDF-232 OOF, the gate selected the correction for 183/232 subjects (78.9%). Against perspective-off, whole-face error changed −2.871 mm [−3.210, −2.543], nose −2.784 mm [−3.113, −2.458], and exact-scan distance −2.145 mm [−2.407, −1.885]. Against always applying the correction, the gate additionally changed whole-face error −0.395 mm [−0.562, −0.246], nose −0.369 mm [−0.541, −0.222], and exact-scan distance −0.287 mm [−0.408, −0.181].

On locked RDF-11, the frozen gate selected 5/11 subjects (45.5%). Against perspective-off, the deltas were whole −1.019 mm [−1.766, −0.293], nose −1.085 mm [−1.947, −0.302], and exact-scan −0.769 mm [−1.370, −0.248]. Against always-on correction, gate deltas were whole −1.815 mm [−3.162, −0.589], nose −1.616 mm [−2.824, −0.517], and exact-scan −1.353 mm [−2.314, −0.463]. The locked cohort is only 11 subjects, so transfer evidence remains limited.

Ratio measures remain separate. OOF `refRatioApe` versus off increased +0.207 [ +0.009, +0.423 ]; `baryRefApe` was +0.048 [−0.166, +0.273], inconclusive. Locked `refRatioApe` was −0.243 [−0.730, +0.000] and `baryRefApe` +0.215 [−0.000, +0.644], both touching/crossing zero after rounding. This gate is not an across-the-board win.

## Limits and artifacts

This is a synthetic resampling of fixed RDF photos and gates one temporal perspective correction against its own off fallback. It does not compare production CGF-Net accuracy, establish real-phone-video performance, or evaluate 3DWF with the gate. There was one failed initial run due to a guard-topology schema mismatch; the script was corrected and the successful retry completed. No production files were changed.

- Script: `research/agent2_wave39_oof_reliability_gate_l4.py`
- Full metrics: `artifacts/agent2_colab_explorer/agent2_wave39_oof_reliability_gate_result.json`
- Colab job: `20261228_031214_agent2_wave39_oof_reliability_gate_r2`
