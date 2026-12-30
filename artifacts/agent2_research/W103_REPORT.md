# W103 report: locked RDF-11 check of W102

## Design and execution

W103 made the single frozen RDF-11 evaluation of W102. It loaded the exact full CGF-v11.2 checkpoint produced by W100, computed one mean residual from all 232 W3 RDF-232 OOF residuals, applied the frozen beta 0.05 screen, 0.15 cm cap, and zero nasal support, then topology-guarded the transfer onto RDF-11 v11.2 predictions. The run scored only the 11 locked identities and their registered scans; it did not load or inspect the sealed external vault. Colab Pro L4 execution completed in 6.51 seconds, with 10,000 paired subject-bootstrap resamples.

## Results

| Candidate minus v11.2 | Mean delta | 95% CI |
|---|---:|---:|
| Whole-face RMSE | −0.02670 mm | [−0.15700, +0.11786] |
| Nose RMSE | 0.00000 mm | [0.00000, 0.00000] |
| Exact 5,023-triangle scan RMS | **−0.35540 mm** | **[−0.48086, −0.22261]** |
| `refRatio` APE | **−0.99608 pp** | **[−1.32637, −0.54211]** |
| `baryRef` APE | −0.02945 pp | [−0.66061, +0.60680] |

Both baseline and candidate had zero flips. The scan and `refRatio` gains persist on locked RDF-11, and nose RMSE is unchanged. Whole-face and `baryRef` intervals cross zero. The result supports the frozen correction on this 11-subject locked cohort, with uncertainty reflecting the small sample; external evaluation remains necessary.

## Evidence

- [`W103_PROTOCOL.md`](W103_PROTOCOL.md)
- [`agent2_w103_locked_rdf11_nonnasal_mean_result.json`](../agent2_colab_explorer/agent2_w103_locked_rdf11_nonnasal_mean_result.json)
- [`W102_REPORT.md`](W102_REPORT.md)
- Bridge job: `20261228_221836_agent2_w103_locked_rdf11_nonnasal_mean` (exit 0, NVIDIA L4)
