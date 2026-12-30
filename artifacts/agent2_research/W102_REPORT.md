# W102 report: non-nasal mean-residual transfer to v11.2

## Design and execution

W102 used the W100 exact v11.2 RDF-232 OOF cache and frozen W3 raw meshes. For each W3 outer fold, it estimated mean target-minus-raw residual from training identities only, applied the fixed beta 0.05 screened operator and 0.15 cm vertex cap, then forced the correction to exactly zero on all vertices labeled as nose (`region_labels == 3`). The delta was transferred onto v11.2 OOF meshes and passed through the exact topology guard. The run used NVIDIA L4 and 10,000 paired subject-bootstrap resamples. No locked or external data was opened.

## Results

| Candidate minus v11.2 | Mean delta | 95% CI |
|---|---:|---:|
| Whole-face RMSE | −0.06860 mm | [−0.09998, −0.03795] |
| Nose RMSE | 0.00000 mm | [0.00000, 0.00000] |
| Exact 5,023-triangle scan RMS | **−0.37654 mm** | **[−0.40460, −0.34814]** |
| `refRatio` APE | −0.70437 pp | [−0.83369, −0.57003] |
| `baryRef` APE | −0.02290 pp | [−0.16524, +0.12289] |

Retained flips: **0**. This passes the stated RDF-232 development gate: the nose is unchanged, scan/whole/`refRatio` improve, and the `baryRef` interval crosses zero. The frozen correction is nominated for one locked RDF-11 check; it is not an external or production claim.

## Evidence

- [`W102_PROTOCOL.md`](W102_PROTOCOL.md)
- [`agent2_w102_nonnasal_mean_transfer_v112_result.json`](../agent2_colab_explorer/agent2_w102_nonnasal_mean_transfer_v112_result.json)
- [`W101_REPORT.md`](W101_REPORT.md)
- Bridge job: `20261228_221258_agent2_w102_nonnasal_mean_transfer_v112` (exit 0, 33.16 seconds)
