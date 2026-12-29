# W151 report: fixed OOF routing threshold sensitivity

## Results

W151 completed on Colab Pro NVIDIA L4 in 60.9 seconds on 232 RDF-232 subjects. It used the same guarded W149 five-feature model and OOF predictions, then evaluated thresholds 0.50, 0.65, and 0.80. Zero triangle flips were retained across 1,160 guarded meshes. Every interval uses 10,000 paired subject-bootstrap resamples. All thresholds are reported; none is selected.

| Probability threshold | Weighted route count | Scan RMS vs raw | `refRatio` APE vs raw | `baryRef` APE vs raw | Strict gate |
|---:|---:|---:|---:|---:|---|
| 0.50 | 129/232 | −0.08088 mm [−0.14508,−0.02006] | −0.06692 pp [−0.22850,+0.09645] | +0.04257 pp [−0.10060,+0.19331] | Failed; both ratio CIs cross zero |
| 0.65 | 41/232 | −0.02968 mm [−0.06823,+0.00115] | −0.03500 pp [−0.12723,+0.05349] | −0.01497 pp [−0.10051,+0.06993] | Failed; scan and ratio CIs cross zero |
| 0.80 | 0/232 | 0.00000 mm [0,0] | 0.00000 pp [0,0] | 0.00000 pp [0,0] | Failed; route selects raw for everyone, so there is no scan gain |

At 0.50, whole and nose errors improved versus raw by −0.06290 mm [−0.10480,−0.02394] and −0.10626 mm [−0.14796,−0.06818]. At 0.65 those gains shrank to −0.02413 mm [−0.04932,−0.00376] whole and −0.04520 mm [−0.07656,−0.01887] nose. No tested threshold established both ratio non-regression gates while retaining scan superiority.

## Decision

Close this fixed-threshold routing branch without promotion. Do not pick a threshold from this sensitivity curve. Keep the weighted candidate and all routing methods research-only. Continue the broader campaign with a new capture/reconstruction signal hypothesis rather than further threshold tuning.

## Evidence

- Protocol: [`W151_PROTOCOL.md`](W151_PROTOCOL.md)
- Result: `artifacts/agent2_colab_explorer/agent2_w151_threshold_sensitivity_result.json`
- Progress: `artifacts/agent2_colab_explorer/agent2_w151_threshold_sensitivity_progress.json`
- Job: `20261229_052107_agent2_w151_threshold_sensitivity` (exit 0; L4)
