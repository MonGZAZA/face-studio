# Surface-aware corrector transfer to AST-Face

## Question

Does the frozen five-view surface-aware corrector trained on RealDenseFace
improve reconstructed geometry on a different registered-scan cohort?

## Protocol

The `area-guard5` checkpoint was frozen before this evaluation. It was trained
on RealDenseFace-Ava256 and used five exact AST-Face render views per subject.
No AST scan was used for inference or method selection. Camera intrinsics came
from exact-image-hash-matched UVFaceFusion preprocessing; per-view poses were
estimated by PnP from the Face Studio mesh and saved landmarks. AST-Face has
been used in prior project experiments, so this is exploratory transfer, not a
pristine final test.

The experiment ran on all 96 available AST-Face subjects. The run recorded a
mean PnP RMS of 2.78 px, a mean of 444 inliers per view, and a mean of 430
visible vertices per view. Results use the same registered 468-point target
and scoring implementation as the project AST comparisons.

## Results

| Method | Whole 468 error (mm) | Nose 12 error (mm) | Width/IWD MAPE | Nose length MAE (mm) | Nasal height MAE (mm) |
|---|---:|---:|---:|---:|---:|
| Face Studio | 4.569 | 2.646 | 14.214% | 4.458 | 5.340 |
| UVFaceFusion | 4.443 | 4.340 | 7.385% | 4.276 | 5.406 |
| Frozen surface corrector | 8.142 | 4.673 | 6.748% | 7.020 | 4.705 |
| Corrector plus UVFaceFusion ratio warp | 8.157 | 4.860 | 7.385% | 7.020 | 4.705 |

Against Face Studio, the corrector worsened whole-face error by 3.573 mm
(subject-bootstrap 95% CI [+3.500, +3.648], all 96 worse), nose-12 error by
2.027 mm (CI [+1.914, +2.141], all 96 worse), and nose-length MAE by 2.562 mm
(CI [+2.488, +2.634], all 96 worse). It improved width/IWD ratio MAPE by 7.466
percentage points and nasal-height MAE by 0.635 mm, each for all 96 subjects.

Against UVFaceFusion, the corrector worsened whole error by 3.699 mm (CI
[+3.607, +3.792], all 96 worse), nose-12 error by 0.333 mm (CI [+0.191,
+0.475]), and nose-length MAE by 2.744 mm (CI [+2.244, +3.256]). Its ratio
MAPE point estimate was 0.637 percentage points lower, but the interval crossed
zero (CI [-1.934, +0.662]); nasal-height MAE improved by 0.701 mm (CI
[-1.245, -0.170]). The ratio-warped hybrid matches UVFaceFusion ratio MAPE by
construction and does not recover the lost surface accuracy.

## Failure analysis and OOD fail-safe

The mean per-vertex displacement from Face Studio was 7.61 mm (median subject
mean 7.62 mm); the 95th percentile displacement averaged 24.50 mm. This is not
a unit conversion error: the displacement scale is consistent with the
RealDenseFace-trained corrector. As a post-hoc diagnostic only, I interpolated
between Face Studio and the candidate mesh. Even a 5% correction raised whole
468-point error from 4.569 to 4.622 mm and nose-12 error from 2.646 to 2.659
mm. Because the interpolation sweep used AST scan labels, it is not a selected
method or a valid independent estimate. It suggests that simple global
shrinkage does not solve this transfer failure.

I then audited a label-free image-domain gate. Each subject is represented by
generic DINOv2 ViT-B/14 features averaged over five views and spatial tokens.
A Ledoit-Wolf Mahalanobis model is fit on the 243 RealDenseFace training
subjects; the threshold is the 99th percentile of leave-one-subject-out
training distances. It flags 0/13 RealDenseFace validation identities and
96/96 AST-Face subjects. Under the rule “if flagged, retain the original Face
Studio mesh,” this prevents applying the unsupported correction on this AST
cohort. It does not improve AST accuracy over Face Studio; it avoids the
corrector's regression. This is an exploratory routing result because the
AST cohort was used in prior project research and the validation sample has
only 13 identities.

Reproduce the domain gate with:

```powershell
python research/audit_surface_corrector_ood_gate.py
```

The distance thresholds and counts are saved in
`research-data/dense-benchmark/surface-aware-corrector-ood-gate.json`.

## Decision

Reject this frozen corrector as a general mesh-accuracy improvement. It shows a
metric trade-off on AST-Face: ratio and nasal-height estimates improve, while
the full face, nose region, and nose length degrade. The strong RealDenseFace
validation surface result did not transfer to this cohort. Future work should
prioritize resolving cross-dataset shape and camera/registration mismatch, and
should report each geometry and measurement metric separately.

## Reproduction

```powershell
python research/transfer_surface_aware_corrector_to_ast.py
```

Raw output and per-subject records are in
`research-data/dense-benchmark/surface-aware-corrector-ast-transfer.json`;
exported meshes are under
`research-data/dense-benchmark/surface-aware-corrector-ast-meshes/`.
