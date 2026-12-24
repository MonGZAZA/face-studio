# GLVD-inspired anchor-guided correction ablations

## Question

GLVD (NeurIPS 2025) uses predicted 3D keypoints to guide per-vertex image-based
mesh updates. I tested two adaptations inside the existing Face Studio
scan-trained corrector: (1) append each vertex's 3D offsets to seven fixed
facial anchors, and (2) predict those anchor displacements from image evidence
before computing relative vertex features. These are GLVD-inspired ablations,
not a reproduction of GLVD: the public project page did not expose its model
code or checkpoint at the time of this experiment.

Both models use the same DINOv2 image features, multi-view attention, training
identities, early-stop identities, registered scan surfaces, loss, seed and
mesh-validity settings as the existing projected-vertex corrector. Training
used 186 RealDenseFace identities; 46 subject-disjoint identities selected
checkpoints; 11 separate identities provided validation. The frozen models
were then evaluated on 96 AST-Face controlled-render subjects and the staged
four-person 3dMDLab photo-plus-scan pilot. AST labels were not used for model
training or selection.

Reproduce with the CUDA research environment:

```powershell
research-data/dense-cuda-build-venv/Scripts/python.exe research/experiment_glvd_relative_anchor_corrector.py
research-data/dense-cuda-build-venv/Scripts/python.exe research/experiment_glvd_relative_anchor_two_view.py
research-data/dense-cuda-build-venv/Scripts/python.exe research/experiment_glvd_dynamic_anchor_corrector.py
research-data/dense-cuda-build-venv/Scripts/python.exe research/transfer_relative_anchor_corrector_to_3dmdlab.py
```

## Results

### Registered RealDenseFace scan validation

| Candidate | Whole-surface error | Face-region error |
|---|---:|---:|
| Existing corrector | 27.57 mm | 12.67 mm |
| Fixed relative-anchor features | 33.75 mm | 12.40 mm |
| Dynamic predicted-anchor branch | 28.98 mm | 12.44 mm |
| Face Studio baseline | 42.68 mm | 16.92 mm |

The dynamic branch moves toward the existing corrector on whole surface but
does not beat it; its early-stop objective (0.746) is also worse than the
existing corrector's 0.658. Both variants modestly reduce mean face-region
error, but neither provides a joint whole-face improvement.

The raw corrected meshes still had topology defects on this validation set:
the fixed-anchor model had five flipped triangles and one triangle outside the
10x area-ratio limit across 11 meshes; the dynamic branch had ten flips and
one area outlier. Applying the existing scan-independent local contraction
removed all flips and area outliers without fallback. After contraction, the
fixed-anchor model scored 33.77 mm whole surface and 12.32 mm face region;
the dynamic model scored 29.24 mm and 12.46 mm. This repairs mesh validity,
but neither beats the existing corrector's 27.57 mm whole-surface error.

### AST controlled-render transfer

| Candidate | Whole 468-point error | 12 nose points | Width/IOD MAPE | Nose-length MAE | Nasal-height MAE |
|---|---:|---:|---:|---:|---:|
| Existing corrector | 8.142 mm | 4.673 mm | 6.748% | 7.020 mm | 4.705 mm |
| Fixed relative-anchor | 7.691 mm | 3.924 mm | 7.781% | 6.308 mm | 4.865 mm |
| Dynamic predicted-anchor | 7.365 mm | 5.410 mm | 14.719% | 7.288 mm | 4.947 mm |
| Face Studio | 4.569 mm | 2.646 mm | 14.214% | 4.458 mm | 5.340 mm |
| UVFaceFusion | 4.443 mm | 4.340 mm | 7.385% | 4.276 mm | 5.406 mm |

Against the existing corrector, the fixed-anchor variant reduces whole error
by 0.450 mm (paired subject-bootstrap 95% CI −0.497 to −0.404), nose-point
error by 0.750 mm (−0.791 to −0.708), and nose-length MAE by 0.712 mm
(−0.780 to −0.644). It worsens ratio MAPE by 1.033 percentage points (+0.817
to +1.247) and height MAE by 0.160 mm (+0.120 to +0.202). The dynamic branch
reduces whole error to 7.365 mm but has worse nose-point, ratio and length
errors than the existing corrector. Neither candidate beats the Face Studio
baseline on whole-face error; the new architecture does not resolve the
controlled-render versus scan-domain discrepancy.

### Two-view 3dMDLab transfer

The five-view fixed-anchor checkpoint produced 10.56% IWD nose-surface error
and 26.09% face-region error, versus 8.15% and 21.01% for Face Studio. Its
width/IWD ratio MAPE was 6.65% versus 6.82%; the interval crossed zero widely.
Fine-tuning the fixed-anchor model on random two-view pairs from training
identities improved these to 9.84% nose surface, 24.06% face region and 6.31%
ratio MAPE. The paired changes versus Face Studio were still +1.70 %IWD nose
surface (95% CI +0.99 to +2.43; all four worse), +3.05 %IWD face region
(+2.01 to +4.05; all four worse), and −0.52 percentage points ratio MAPE
(−8.76 to +7.83; unresolved). This four-person pilot rejects the current
transfer for surface reconstruction; its ratio point estimate is not a
reliable win.

## Decision

Do not adopt either anchor variant. Fixed relative anchors improve several AST
metrics against the previous learned corrector, but not against the Face
Studio whole-face baseline, and they regress the independent scan-surface
metrics. The dynamic branch worsens key nose metrics. This small architecture
change does not close the generalization gap. Keep the existing scan-trained
corrector as research-only, retain all baseline outputs, and prioritize a
larger independent paired real-photo/scan evaluation before another
architecture search.

Detailed JSON and PLY outputs are under
`research-data/glvd-relative-anchor-ablation/` and
`research-data/glvd-dynamic-anchor-ablation/`.

## Training-only residual-scale calibration

I tested whether the fixed-anchor model's scan-surface regression could be
reduced by shrinking its displacement toward the original Face Studio mesh.
The scale grid 0.0 to 1.0 in 0.1 steps was selected on the 46 early-stop
identities only, using the same mean of balanced six-measurement/geometry ratio
and symmetric surface-Chamfer ratio as checkpoint selection. The objective
decreased monotonically from 1.000 at alpha 0.0 to 0.6947 at alpha 1.0; the
training-only rule selected alpha 1.0. Thus this calibration provides no
attenuation and does not change the transfer results. Full grid:
`research-data/glvd-relative-anchor-ablation/training-only-shrinkage-selection.json`.
