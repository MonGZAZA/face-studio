# Native UVFaceFusion ratio warp: AST-Face transfer

## Setup

I applied the frozen native-UVFaceFusion local ratio warp to the 96 usable AST-Face subjects. The ratio model and shrinkage alpha (0.20) were trained/selected on the RealDenseFace-Ava256 two-view training split only. AST-Face references were not used for fitting or selection. All five input PNG hashes were checked against the exact UVFaceFusion input manifest. Each output is a native-topology UVFaceFusion PLY with scan-derived measurements recomputed from its mapped 468-point readout.

## Results against UVFaceFusion

| Measure | UVFaceFusion | Candidate | Paired candidate minus UV, 95% CI |
|---|---:|---:|---:|
| Width/IOD ratio MAPE (mapped 468 readout) | 7.385% | **6.570%** | -0.815 pp [-0.944, -0.687], improved 88/96 |
| Width/IOD ratio MAPE (native UV anchors) | 6.565% | **5.812%** | -0.754 pp [-0.886, -0.621], improved 87/96 |
| Alar-width MAE | 3.349 mm | **3.027 mm** | -0.322 mm [-0.372, -0.273], improved 88/96 |
| Whole 468-point error | 4.443 mm | 4.443 mm | -0.00024 mm [-0.000285, -0.000193] |
| 12-point nose-group error | 4.340 mm | 4.331 mm | -0.00894 mm [-0.01071, -0.00725] |
| Inner-canthal distance MAE | 0.838 mm | 0.838 mm | unchanged |
| Nose-length MAE | 4.276 mm | 4.276 mm | unchanged |
| Nasal-height MAE | 5.406 mm | 5.406 mm | unchanged |

This demonstrates a real ratio and alar-width gain against the same-input UVFaceFusion baseline while preserving the broad mesh almost exactly. The geometry differences are too small to present as a meaningful reconstruction improvement. Against raw Face Studio, the candidate has better ratio error (6.570% vs 14.214%) but worse alar-width MAE (3.027 vs 1.646 mm), so it does not win every nose metric.

## Interpretation and limits

This is external, identity-held-out evidence on 96 registered AST-Face meshes, substantially larger than the four-person 3dMDLab pilot. It is still a controlled-render cohort rather than casual phone photography, and the source ratio model was trained on two-view RealDenseFace inputs but tested on five-view AST captures. The reference geometry is a registered 468-point mesh, not a dense independent scan. Report it as a promising measurement correction with preserved geometry, not as proof of overall or state-of-the-art superiority.

## Reproduction

```powershell
python research/evaluate_native_uv_ratio_warp_ast.py
```

Per-subject predictions and paired scores are in `research-data/dense-benchmark/native-uv-ratio-warp-ast-transfer.json`; native-topology meshes are in `research-data/dense-benchmark/native-uv-ratio-warp-ast-meshes/`.
