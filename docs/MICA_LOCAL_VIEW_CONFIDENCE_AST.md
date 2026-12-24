# Local view confidence for MICA: AST-Face experiment

## Question and method

The previous MICA consensus experiment gave every photo the same weight at
every vertex. This experiment tested whether a view should contribute less at
vertices where its predicted surface disagrees with the other views. Per
vertex weights use a softmax of distance to the five-view coordinate median.
The temperature and residual blend toward the ordinary mean were selected
inside five subject-held-out folds, using 96 AST-Face subjects. MICA's UV
surface was mapped to Face Studio's 468-point topology. The candidate weights
use only that subject's five MICA predictions; registered AST meshes supply
the evaluation targets.

Reproduce with:

```powershell
python research/experiment_mica_local_view_confidence_ast.py
```

## Results

| Mean metric | Nested local confidence | Ordinary MICA mean | Face Studio | UVFaceFusion |
|---|---:|---:|---:|---:|
| Whole 468-point error (mm) | 6.120 | 6.122 | 4.539 | 4.461 |
| 12-point nose error (mm) | 5.273 | 5.266 | 2.832 | 4.359 |
| Nose-length MAE (mm) | 1.122 | 1.126 | 4.458 | 4.276 |
| Nasal-height MAE (mm) | 4.079 | 4.031 | 5.340 | 5.406 |
| Width/IOD ratio MAPE | 15.277% | 15.450% | 14.214% | 7.385% |

Against the ordinary MICA mean, whole-face error changed by −0.0018 mm (paired
subject-bootstrap 95% CI −0.0081 to +0.0045), nose-12 error by +0.0068 mm
(−0.0106 to +0.0259), nose-length MAE by −0.0039 mm (−0.0512 to +0.0441),
nasal-height MAE by +0.0479 mm (+0.0086 to +0.0879), and ratio MAPE by
−0.1735 percentage points (−0.2837 to −0.0642). Thus the small ratio gain
comes with a small but statistically supported nasal-height regression. The
surface and nose-point changes versus the mean are unresolved. Face Studio
and UVFaceFusion remain substantially better on whole-face error; Face Studio
is better on the nose-12 error and both baselines are better on width ratio.

Selected fold settings all used low temperatures (sigma/IOD 0.005 or 0.01)
and modest blend fractions (0.25 or 0.5). All exported 468-point meshes had no
triangle flips or degenerate triangles. Triangle area ratios versus the
ordinary mean ranged from 0.188 to 2.588, so local weighting can cause some
large local changes even without flips.

## Decision and limits

Do not adopt this as a reconstruction improvement. The nested procedure
retains approximately the same whole-face and nasal point accuracy as the
ordinary MICA mean, while trading a small ratio improvement for a nasal-height
regression. MICA itself remains behind Face Studio and UVFaceFusion on the
main whole-face metric. The data are controlled AST renders from a dataset
family used in earlier development, not fresh ordinary phone photos with
independent physical scans. A new independent scan cohort is needed to support
any generalization claim.

Full fold selections, per-subject scores and exported meshes are in
`research-data/dense-benchmark/mica-local-view-confidence-ast.json` and
`research-data/dense-benchmark/mica-local-view-confidence-ast-meshes/`.
