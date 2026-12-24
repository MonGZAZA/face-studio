# Robust per-view MICA consensus: AST-Face experiment

## Question and method

MICA predicts one neutral FLAME mesh per image. The existing multi-view
baseline averages those per-view meshes. I tested whether coordinate median,
view medoid, or a trimmed mean (drop the view furthest from the coordinate
median) gives a more accurate subject mesh.

The released MICA checkpoint was run on the exact five images already used by
the Face Studio and UVFaceFusion AST-Face comparison. Pixel3DMM's shared FLAME
UV atlas mapped the per-view MICA meshes to Face Studio's 468-point topology.
Five outer subject folds selected an aggregator from training subjects using
a geometry-prioritized loss over whole-face error, 12 nose points, nose length,
nasal height, and width/IWD ratio. The held-out subject did not influence the
aggregator choice. All 96 subjects had five views and registered 468-point
targets. These are controlled renders from the same dataset family, not
ordinary phone photographs or independent physical scans.

Reproduce with:

```powershell
python research/run_mica_multiface.py --capture-set research-data/mica-ast --all-subjects --device cuda --per-photo-dir research-data/dense-benchmark/mica-ast-per-photo-meshes
python research/experiment_mica_robust_view_consensus_ast.py
```

## Result

Nested selection chose the ordinary mean in four folds and coordinate median
in one. No fold selected the medoid or trimmed mean.

| Mean metric | Nested consensus | Ordinary mean | Face Studio | UVFaceFusion |
|---|---:|---:|---:|---:|
| Whole 468-point error (mm) | 6.125 | 6.122 | 4.539 | 4.461 |
| 12-point nose error (mm) | 5.272 | 5.266 | 2.832 | 4.359 |
| Nose-length MAE (mm) | 1.147 | 1.126 | 4.458 | 4.276 |
| Nasal-height MAE (mm) | 4.080 | 4.031 | 5.340 | 5.406 |
| Width/IWD ratio MAPE | 15.374% | 15.450% | 14.214% | 7.385% |

Compared with ordinary MICA mean, nested consensus changed whole error by
+0.0027 mm (subject-bootstrap 95% interval −0.0017 to +0.0074), 12-point nose
error by +0.0064 mm (−0.0075 to +0.0227), nose-length MAE by +0.0202 mm
(−0.0312 to +0.0750), nasal-height MAE by +0.0494 mm (+0.0094 to +0.0922),
and ratio MAPE by −0.076 percentage points (−0.149 to −0.010). The small ratio
gain came with a statistically detectable but small nasal-height regression;
whole and local nose geometry did not improve.

The selected consensus meshes had zero triangle flips and zero degenerate
triangles relative to the ordinary MICA mean. Triangle area ratios ranged from
0.587 to 1.869. This topology check does not turn the candidate into a geometry
improvement.

## Decision

Reject robust MICA aggregation as a reconstruction improvement. The learned
choice nearly always retains the existing mean; the one median fold trades a
small ratio reduction for a small nasal-height increase. The ordinary MICA
mean is worse than Face Studio on whole-face and 12-point nose error, and
worse than UVFaceFusion on whole-face error, 12-point nose error, and ratio.
MICA has lower nose-length and nasal-height MAE point estimates than both
baselines, so the result is a metric trade-off rather than a failure on every
dimension. Robust per-view consensus does not improve that trade-off or the
whole/nasal surface reconstruction measures.

The full per-subject results and selected meshes are in
`research-data/dense-benchmark/mica-robust-view-consensus-ast.json` and
`research-data/dense-benchmark/mica-robust-view-consensus-ast-meshes/`.
