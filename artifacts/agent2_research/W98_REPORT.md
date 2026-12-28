# W98 report: SH9 subject-derangement null

## Design

W98 reused W3's frozen five-fold RDF-232 OOF baseline and feature cache, fixed each fold's already selected W3 ridge/gamma/screening parameters, and compared the matched photometric-feature-to-residual fit against five deterministic fixed-point-free whole-subject feature derangements per fold. Residual targets stayed attached to their original training identities. The test partition used its own feature derangement. Every matched/null correction used the same screened graph operator, 0.15 cm per-vertex cap, and topology guard. RDF-11 and external targets were not opened.

Three preflight attempts failed before any metric was scored: the workspace lacked a standalone raw OOF file, then a standalone triangle file, then the reused guard module had an unavailable 3DWF import. The successful retry recovered raw OOF arrays from the W3 prediction cache (local/Drive SHA-256 matched) and parsed the exact 468-vertex/898-triangle topology from the hash-pinned W1 payload.

## Results

On 232 subjects and 10,000 paired bootstrap resamples, matched SH9 correction minus raw was **−0.34048 mm** exact 5,023-triangle scan RMS (95% CI [−0.36830, −0.31152]). The mean deranged null minus raw was **−0.34203 mm** (95% CI [−0.36329, −0.32038]). Matched minus mean deranged null was **+0.00155 mm** (95% CI [−0.01677, +0.02186]); the interval crosses zero and gives no evidence that correctly matched subject photo features provide scan-RMS gain beyond the null.

The matched correction beat the null on whole-face RMSE by −0.01737 mm (CI [−0.03199, −0.00205]); the nose difference was −0.02070 mm (CI [−0.05123, +0.01022]). Neither ratio comparison showed a clear matched-feature advantage. The null itself retained a significant scan improvement over raw, suggesting the W3 scan gain can be reproduced without subject-matched photometric maps. The W98 signal gate therefore **failed**. Raw proposals produced 52 matched and 281 null triangle flips before guarding; retained flips were zero in both arms.

## Interpretation

W3's OOF result is not evidence that per-subject photometric information drives its scan gain. A fold-trained, subject-deranged model obtained essentially the same scan improvement. W3's baseline is a fold-retrained CGF-v9 model, not current CGF-v11.2, and the locked/external results do not change that baseline boundary. No production change or promotion follows.

## Evidence

- [`W98_PROTOCOL.md`](W98_PROTOCOL.md)
- [`agent2_w98_photometric_feature_derangement_null_result.json`](../agent2_colab_explorer/agent2_w98_photometric_feature_derangement_null_result.json)
- [`agent2_w98_photometric_feature_derangement_null_progress.json`](../agent2_colab_explorer/agent2_w98_photometric_feature_derangement_null_progress.json)
