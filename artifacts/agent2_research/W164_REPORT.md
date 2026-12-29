# W164 report — selected-input CGF-v12 candidate rejected

## Decision

W164 fails its preregistered RDF-232 development gates. Do not implement any W164 checkpoint as CGF-v12, and do not open RDF-11 or external cohorts for this candidate. Seven five-fold arms completed on an NVIDIA L4 with 232 aligned subjects and zero reported retained flips. The exact paired audit ran 10,000 subject-bootstrap resamples and found that the condition arm regressed all required geometric endpoints versus W100.

## Frozen baseline and arm means

W100 CGF-v11.2 was whole/nose/exact 5,023-triangle scan RMS **5.5176 / 2.1903 / 4.5067 mm**. W164 arm results (mm):

| Arm | Whole RMSE | Nose RMSE | Scan RMS | Flips |
|---|---:|---:|---:|---:|
| Condition selector | 7.1935 | 4.6215 | 5.3483 | 0 |
| Uniform W156 | 7.1293 | 4.5507 | 5.3219 | 0 |
| Uniform trajectory | 7.3626 | 4.6824 | 5.5288 | 0 |
| Random 1 | 7.4233 | 4.7921 | 5.4930 | 0 |
| Random 2 | 7.4181 | 4.8294 | 5.4879 | 0 |
| Random 3 | 7.1848 | 4.5200 | 5.3303 | 0 |
| Shuffled-quality null | 7.2003 | 4.6170 | 5.3551 | 0 |

Condition minus W100 paired contrasts: whole **+1.6759 mm** [95% CI +1.3871,+1.9774], nose **+2.4312 mm** [+2.0661,+2.8171], scan **+0.8416 mm** [+0.5833,+1.1060]. `refRatio` APE was +0.0656 percentage points [−0.4662,+0.6051]; `baryRef` APE regressed +0.8880 pp [+0.4084,+1.3593]. Condition versus shuffled-quality-null scan contrast was −0.0068 mm [−0.2011,+0.1922], inconclusive. The condition arm therefore fails scan gain, whole/nose noninferiority, `baryRef`, and selector-vs-null gates. Only complete support, frozen-fold alignment, and zero flips passed.

## Input and protocol audit

- W164 cache SHA-256: `14e7174ce2a862061d48a5f9f12ce8e1b3dde052a0da7107fd475aedd5298703`. It contains 232 subjects, seven arms, five detections per arm, finite `(232,5,8,20)` feature tensors; its manifest certifies that scan targets and locked cohorts were not read during selector/cache construction.
- The exact W100 OOF baseline checksum was verified by the paired audit. Subject IDs, targets, and all five frozen fold IDs matched across arms.
- The condition selector selected a mean 3.64 distinct source photos (29/232 subjects with five); uniform W156 used five distinct photos for all 232; uniform trajectory averaged 3.02 distinct source photos and none had five. This does not explain the result by itself: W156 also had severe whole/nose regressions and did not beat W100 on scan RMS.
- Gate audit job `20261229_124702_agent2_w164_v12_paired_gate_audit` exited 0 on NVIDIA L4. Full JSON and per-subject metrics are in [`agent2_w164_v12_paired_gate_audit.json`](agent2_w164_v12_paired_gate_audit.json) and [`agent2_w164_v12_paired_metrics.npz`](agent2_w164_v12_paired_metrics.npz).

## Training-path diagnostic

W165 reran the exact v11.2 training source on the original W100 geometric/input cache, changing output paths only. L4 job `20261229_125149_agent2_w165_baseline_passthrough_replay` exited 0. It reproduced W100 whole/nose/scan means **5.5175906 / 2.1903214 / 4.5067030 mm**, with zero flips. Training source SHA-256 was `852ebf50edf578913604a6efaf1065e9f6c9af743bd5bb4733667c551da638fc`. This rules out the shared trainer/output-path patch as the source of W164's regression; the regression is associated with replacing the original W100 inputs by W164's re-detected/reselected inputs. The replay summary is [`agent2_w165_baseline_passthrough_dev_results.json`](agent2_w165_baseline_passthrough_campaign/agent2_w165_baseline_passthrough_dev_results.json).

## W166 frozen-model transfer diagnostic

W166 trained the original W100 fold models, verified baseline OOF replay before candidate scoring, and streamed held-out predictions for all seven W164 selector arms. All reported zero flips. The streamed candidate means (whole/nose/scan, mm) were condition 8.2977/5.9674/5.6282; uniform W156 7.7452/5.4264/5.3227; uniform trajectory 8.0502/5.5215/5.7168; random1 8.3034/5.6910/5.9660; random2 8.2184/5.6068/5.8599; random3 8.1741/5.6375/5.8372; shuffled null 8.4070/5.7766/5.6076. Every arm is worse than W100 on all three reported means.

W166 job `20261229_130210_agent2_w166_frozen_v112_input_transfer_retry2` exited 1 after all folds and metric calculations, during final JSON serialization: the injected runner referenced `original_sha`, which was not defined in its execution namespace. The OOF files were therefore not collected, and paired intervals are unavailable. Treat these streamed means as an exploratory negative result, not a completed paired gate audit. No retry was started after the user asked to wrap up after this run.

## Scope and next step

No production source or model asset was changed. No v12 candidate passed promotion gates, so no model is handed off as improved. Further work should first correct the feature/input-contract shift against the exact W100 cache, then preregister a fresh development test before any locked or external evaluation.
