# W104 report: frozen non-nasal correction on existing external cohorts

## Design and provenance

W104 applied the frozen W102 correction without external fitting: its full-RDF-232 W3 OOF mean residual, beta 0.05 screen, 0.15 cm cap, zero support on the nose mask, and exact topology guard. It used the W100 full CGF-v11.2 checkpoint and evaluated each cohort using the repository's existing metric definitions. Colab Pro L4 runtime was 8.32 seconds. Candidate and baseline retained zero flips on every cohort.

These cohorts are the project's established evaluation bundle; CGF-v11.2 and earlier project work have already been evaluated on them. W104 is therefore a frozen-correction transfer comparison on previously used cohorts, not an untouched independent benchmark suite.

## Paired results

All deltas below are candidate minus v11.2 baseline; intervals are 10,000 paired subject-bootstrap 95% CIs.

| Cohort / metric | Baseline | Candidate | Delta [95% CI] | Flips |
|---|---:|---:|---:|---:|
| AST-Face n=96, whole RMSE (mm) | 3.3899 | 3.6290 | **+0.2391 [+0.2048, +0.2717]** | 0 |
| AST-Face n=96, nose RMSE (mm) | 1.8885 | 1.8885 | 0.0000 [0, 0] | 0 |
| 3dMDLab n=8, ratio MAPE (%) | 6.9231 | 6.1757 | **−0.7474 [−1.1984, −0.1762]** | 0 |
| 3dMDLab n=8, nasal surface IWD (%IWD) | 6.8298 | 6.8471 | +0.0173 [−0.1888, +0.2199] | 0 |
| Multiface n=8, `refRatio` MAPE (%) | 9.9611 | 9.1728 | −0.7883 [−1.4226, +0.1000] | 0 |
| Multiface n=8, baryRef MAPE (%) | 9.3320 | 8.8208 | −0.5111 [−1.2026, +0.4208] | 0 |
| Multiface n=8, PN-Curved MAPE (%) | 19.2281 | 15.7207 | −3.5074 [−6.1590, +0.3837] | 0 |
| Pan Shot n=15, ratio MAPE (%) | 14.6053 | 15.3443 | **+0.7391 [+0.2453, +1.0926]** | 0 |

## Decision

The correction fails the external transfer gate. AST-Face whole RMSE and Pan Shot ratio MAPE regress significantly, while Multiface intervals cross zero. The 3dMDLab ratio improvement is significant, and its nasal surface IWD is inconclusive. Nose RMSE is held fixed on AST-Face as designed. Do not promote this correction or tune it against these external outcomes. Preserve the positive RDF-232/RDF-11 results as cohort-specific evidence and continue research only with new development-fold hypotheses.

## Evidence

- [`W104_PROTOCOL.md`](W104_PROTOCOL.md)
- [`agent2_w104_external_frozen_nonnasal_mean_result.json`](../agent2_colab_explorer/agent2_w104_external_frozen_nonnasal_mean_result.json)
- [`W103_REPORT.md`](W103_REPORT.md)
- Bridge job: `20261228_222144_agent2_w104_external_frozen_nonnasal_mean` (exit 0, NVIDIA L4)
