# Five-view scan point-map supervision ablation

## Method

The surface-aware projected-vertex corrector was trained with the same 186
RealDenseFace training subjects, 46 subject-disjoint early-stop identities,
11 held-out validation identities, DINOv2 features, and corresponding-vertex,
sampled-surface, smoothness and triangle-validity losses as the existing
corrector. The single change was a 0.1 weight on the calibrated rendered scan
point-map/normal loss. The checkpoint was selected by the existing mean of the
balanced six-metric ratio and sampled surface-Chamfer ratio. I then fine-tuned
that frozen model for two-view inputs by random pair sampling on training
identities; validation selection used views 0 and 4. No 3dMDLab scan data was
used for training or selection.

Reproduce in the repo CUDA environment:

```powershell
research-data/dense-cuda-build-venv/Scripts/python.exe research/train_surface_aware_projected_corrector.py --pointmap-loss-weight 0.1 --surface-loss-weight 0.1 --surface-points 512 --edge-smooth-weight 0.25 --triangle-validity-weight 2.0 --output research-data/five-view-pointmap-ablation/results.json --checkpoint research-data/five-view-pointmap-ablation/best.pt --mesh-dir research-data/five-view-pointmap-ablation/validation-meshes
research-data/dense-cuda-build-venv/Scripts/python.exe research/train_surface_aware_projected_corrector.py --two-view --init-checkpoint research-data/five-view-pointmap-ablation/best.pt --pointmap-loss-weight 0.1 --surface-loss-weight 0.1 --surface-points 512 --edge-smooth-weight 0.25 --triangle-validity-weight 2.0 --output research-data/five-view-pointmap-ablation/two-view-results.json --checkpoint research-data/five-view-pointmap-ablation/two-view-best.pt --mesh-dir research-data/five-view-pointmap-ablation/two-view-validation-meshes
```

The transfer scorers require absolute paths for their output and mesh-directory
arguments when invoked directly on Windows.

## Results

| Model | RealDenseFace whole surface | Face region | AST whole 468 points | AST nose-12 points |
|---|---:|---:|---:|---:|
| Existing corrector, no point-map loss | 27.57 mm | 12.67 mm | 8.142 mm | 4.673 mm |
| Point-map, five-view | 35.89 mm | 10.72 mm | 7.923 mm | 4.535 mm |
| Point-map, two-view fine-tuned | 31.81 mm | 10.58 mm | Not run | Not run |

The dense point-map loss improves the face-region point estimate by 1.96 mm
but worsens whole-surface error by 8.32 mm on the 11 held-out RealDenseFace
scans. The five-view AST transfer slightly reduces error against the prior
corrector, but remains worse than Face Studio (4.569 mm whole, 2.646 mm
nose-12). AST is controlled-render evidence and is not an independent
physical-scan result.
The training-only early-stop selection objective also worsened from 0.658 for
the no-point-map incumbent to 0.719 with dense point-map loss and 0.768 with
the added nasal ROI term.

### Five-view nasal ROI term

I added a nasal ROI point-map/normal term with weight 1.0 inside the same
dense point-map loss, keeping its outer loss weight at 0.1. On RealDenseFace
validation it scored 32.84 mm whole surface and 10.52 mm face region, versus
35.89 and 10.72 mm for dense point-map alone. It still trails the no-point-map
incumbent at 27.57 mm whole surface. All 11 validation meshes had zero
degenerates, flips and area-ratio outliers.

The nasal-ROI five-view AST transfer scored 6.422 mm whole-point error,
3.909 mm on the 12 nose points, and 4.00% width/IOD MAPE. This gives a
promising controlled-render ratio result but is not a surface reconstruction
win; nose-length MAE remained 7.064 mm. On the four-person 3dMDLab pilot, its
two-view fine-tuned variant scored 9.464% IWD nose surface and 28.065% IWD
face region, with 10.618% ratio MAPE. Relative to Face Studio, nose surface
was +1.318% IWD (95% CI +0.340 to +1.840; three of four worse), face region
was +7.055% IWD (+4.023 to +10.087; all four worse), and ratio difference
was unresolved. Thus the AST ratio improvement did not transfer to the
independent scan pilot.

Reproduce the nasal arm and its two-view fine-tuning with:

```powershell
research-data/dense-cuda-build-venv/Scripts/python.exe research/train_surface_aware_projected_corrector.py --pointmap-loss-weight 0.1 --nasal-pointmap-weight 1.0 --surface-loss-weight 0.1 --surface-points 512 --edge-smooth-weight 0.25 --triangle-validity-weight 2.0 --output research-data/five-view-nasal-pointmap-ablation/results.json --checkpoint research-data/five-view-nasal-pointmap-ablation/best.pt --mesh-dir research-data/five-view-nasal-pointmap-ablation/validation-meshes
research-data/dense-cuda-build-venv/Scripts/python.exe research/train_surface_aware_projected_corrector.py --two-view --init-checkpoint research-data/five-view-nasal-pointmap-ablation/best.pt --pointmap-loss-weight 0.1 --nasal-pointmap-weight 1.0 --surface-loss-weight 0.1 --surface-points 512 --edge-smooth-weight 0.25 --triangle-validity-weight 2.0 --output research-data/five-view-nasal-pointmap-ablation/two-view-results.json --checkpoint research-data/five-view-nasal-pointmap-ablation/two-view-best.pt --mesh-dir research-data/five-view-nasal-pointmap-ablation/two-view-validation-meshes
```

The two-view validation meshes had one flipped triangle. Local contraction
removed it with no fallback, with whole-surface error changing from 30.099 to
30.105 mm and face-region error from 10.673 to 10.676 mm. This is a mesh
validity repair only.

The two-view checkpoint transferred to four 3dMDLab scan subjects. Nose
surface error was 9.706% IWD and face-region error 27.207% IWD, compared with
8.146% and 21.010% for Face Studio. Paired candidate-minus-Face-Studio changes
were +1.560% IWD nose (95% subject-bootstrap CI +0.688 to +2.273; 4/4 worse)
and +6.197% IWD face (+3.716 to +8.678; 4/4 worse). Width/IOD ratio MAPE was
7.366% versus 6.824%, an unresolved difference on four people.

The unprojected two-view RealDenseFace validation meshes had one triangle
orientation flip and no extreme area ratios. The existing scan-independent
local contraction removed that flip with no fallbacks and left results nearly
unchanged: 31.82 mm whole surface and 10.59 mm face region. The postprocess
fixes topology; it does not fix accuracy.

## Decision

Reject this point-map weight as a general reconstruction improvement. It
provides a face-region versus whole-surface tradeoff in-domain and does not
transfer to better scan surface accuracy on the small external pilot. This is
an ablation of one loss in the local corrector, not a reproduction of MOCHI.
Full reports, model weights, meshes and per-subject results are under
`research-data/five-view-pointmap-ablation/`.
Nasal-ROI outputs are under `research-data/five-view-nasal-pointmap-ablation/`.
