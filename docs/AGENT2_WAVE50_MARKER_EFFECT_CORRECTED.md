# Wave 50: Corrected 3DWF marker effects

Job `20261228_050729_agent2_wave50_marker_effect_corrected` completed on NVIDIA L4. This replaces Wave 48's invalid position-based marker table. Each target is grouped by its actual marker ID, with paired subject bootstrap (10,000 resamples). The dataset contributes different numbers of subjects to each marker; very small groups have unreliable intervals.

| Marker | Subjects | Corrected minus B0, pp IOD | 95% CI | Improved/worsened |
| --- | ---: | ---: | --- | --- |
| 1 | 92 | -0.437 | [-0.487, -0.386] | 88/4 |
| 2 | 84 | -0.453 | [-0.514, -0.392] | 74/10 |
| 3 | 75 | -0.510 | [-0.568, -0.452] | 74/1 |
| 4 | 84 | -0.329 | [-0.384, -0.273] | 75/9 |
| 5 | 57 | -0.084 | [-0.159, -0.006] | 31/26 |
| 6 | 31 | -0.179 | [-0.270, -0.085] | 23/8 |
| 7 | 26 | -0.151 | [-0.254, -0.037] | 18/8 |
| 8 | 8 | -0.407 | [-0.664, -0.164] | 7/1 |
| 9 | 3 | -0.551 | [-0.816, -0.087] | 3/0 |

The subject-average effect remains −0.355 pp IOD, 90/92 improved, and zero triangle flips remained. The auxiliary symmetric Chamfer/IOD metric is not clinical or real-phone validation. These are observational external evaluations without model fitting or selection. Marker 9 has only three subjects and is not reliable evidence of generalization.

Artifacts: `artifacts/agent2_colab_explorer/agent2_wave50_3dwf_marker_effect_result.json`; script `research/agent2_wave50_marker_effect_corrected_l4.py`.
