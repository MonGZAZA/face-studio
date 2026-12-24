# Alternative landmark-model benchmark

This report keeps landmark-detector experiments separate from the main AST-Face
comparison. The cohorts below contain independently marked Multiface views and
only two subjects per cohort; they are diagnostics, not population estimates.

## Protocol

SPIGA's released WFLW model predicts 98 2-D landmarks in each of the same five
photos used by the UVFaceFusion benchmark. The four WFLW indices used for the
ratio are 55 and 59 for the nasal endpoints and 64 and 68 for the inner canthi.
The four points are triangulated with the supplied camera matrices. The
reference ratio is triangulated from the independent annotations. No scan
labels are used by the detector.

## Results

| Detector / readout | Cohort | Subjects | Ratio MAPE |
|---|---|---:|---:|
| SPIGA direct triangulation | Multiface fresh-v2 | 2 | 26.24% |
| SPIGA direct triangulation | Multiface expansion | 2 | 25.54% |
| SPIGA scalar correction trained on expansion | fresh-v2 | 2 | 3.410% |
| SPIGA scalar correction trained on fresh-v2 | expansion | 2 | 1.877% |
| SPIGA leave-one-cohort-out combined | both cohorts | 4 | **2.643%** |

The corrected numbers are deliberately labeled as a small diagnostic: each
training fold contains only two people and the correction is a scalar ratio
readout, not the proposed 3-D endpoint model.

## Interpretation

SPIGA's uncorrected result is poor despite using a different 98-point landmark
model. Therefore, detector substitution alone is not the source of the large
accuracy gain. The evidence favors scan-supervised geometric correction of the
four endpoints, with the detector treated as an observation source.

Reproduction commands:

```text
python research/score_spiga_ratio.py --dataset multiface-fresh-v2
python research/score_spiga_ratio.py --dataset multiface-expansion
python research/score_spiga_cross_cohort.py
```

Outputs:

- `research-data/multiface-fresh-v2/spiga-ratio-results.json`
- `research-data/multiface-expansion/spiga-ratio-results.json`
- `research-data/spiga-cross-cohort-calibration.json`
