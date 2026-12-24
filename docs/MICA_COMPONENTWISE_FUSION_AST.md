# Componentwise MICA fusion: AST-Face result

## Question

Can a metric-scale MICA mesh improve the existing Face Studio-derived
reconstruction when its alar region and central nose are blended separately?

## Method

The experiment used 96 AST-Face controlled-render subjects with registered
468-point references. MICA's released mesh was mapped to the Face Studio
topology by UV coordinates. Its metric scale was retained; only rotation and
translation were fitted to four Face Studio anchors. For each candidate base
(Face Studio, UVFaceFusion, ratio-calibrated Face Studio, or stacked-ratio Face
Studio), separate Gaussian masks blended the alar and central-nose regions
toward MICA. Alar alpha, central-nose alpha, and mask width were selected in
four subject folds and scored on the untouched fifth fold. Selection weighted
whole-face and 12-point nose error twice each, and nose length, nasal height,
and width/IWD ratio once each.

The full per-subject results and selected parameters are in
`research-data/dense-benchmark/mica-componentwise-fusion-ast.json`. The
reproduction command is:

```powershell
python research/experiment_mica_componentwise_nasal_fusion_ast.py
```

## Result

All 96 outer-fold subjects selected `StackedRatioFaceStudio` as the base with
both MICA blend weights equal to zero. Thus the selected candidate is the
existing stacked-ratio mesh; MICA contributes no vertices to the selected
output. Its metrics match that base to the precision saved in the JSON.

| Mean metric | Selected candidate | Face Studio | UVFaceFusion |
|---|---:|---:|---:|
| Whole 468-point error (mm) | 1.785 | 4.539 | 4.461 |
| 12-point nose error (mm) | 1.833 | 2.832 | 4.359 |
| Nose-length MAE (mm) | 1.052 | 4.458 | 4.276 |
| Nasal-height MAE (mm) | 1.076 | 5.340 | 5.406 |
| Width/IWD ratio MAPE | 3.268% | 14.214% | 7.385% |

The apparent gains over Face Studio and UVFaceFusion come from the stacked-
ratio base, not from MICA fusion. Against the stacked-ratio base, candidate
changes were zero for nose length and height; whole-face, nose-point, and ratio
differences were below 0.001 mm / percentage point in the saved aggregate.
This is a negative result for the MICA-fusion hypothesis, not a new model
improvement.

## Interpretation and next test

This result cannot establish real-photo scan accuracy: AST-Face is a controlled
render cohort already used for development, and its target is a registered
468-point mesh rather than an independent physical scan. It does show that the
current fold-local objective prefers not to use the transferred MICA geometry.
Do not advertise this experiment as MICA improving the reconstruction.

The next useful MICA test would first diagnose its unblended, same-subject
residual against an untouched physical-scan cohort under fixed alignment and
ROI rules. The current four-person 3dMDLab pilot is too small to serve as a
reliable tuning set; it should be used only as a locked diagnostic if the
matching MICA predictions and scan correspondences are available. Texas 3DFRD
is excluded by the user's instruction.
