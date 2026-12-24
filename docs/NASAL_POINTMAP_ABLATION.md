# Nasal Point-Map Supervision Ablation

**Status: development result; not a final benchmark claim.** This records a nose-focused training run intended to test whether registered scan geometry can correct Face Studio's nose length and tip projection while retaining a full mesh output.

## Hypothesis

The surface-aware projected-vertex corrector's existing dense point-map and normal loss treats the face uniformly. Add a smooth, inter-eye-distance-scaled Gaussian weight around the projected nasal bridge, tip, and alar vertices. The mesh still comes from the complete Face Studio topology; the added loss changes training supervision rather than replacing mesh generation. Measurements are computed from the resulting mesh.

The ROI center is the mean projection of Face Studio vertices `[168, 4, 2, 98, 327]`. Its horizontal and vertical Gaussian scales are `0.55 × projected IOD` and `0.70 × projected IOD`. At each calibrated RealDenseFace camera, candidate point positions and normals are compared with registered scan point maps and normals.

## Protocol

- Data: RealDenseFace registered scans. 186 training identities; 46 subject-disjoint early-stop identities; 11 validation identities. These validation identities have been used in prior development and are not an untouched final test.
- Input: two views. Training chooses a random pair from five available views; early-stop and validation scoring use views 0 and 4.
- Initialization: the existing area-guard5 corrector checkpoint.
- Change tested: dense point-map loss weight 0.1, additional nasal ROI weight 1.0, triangle-validity weight 20; existing surface and edge losses retained.
- Selection: existing average of balanced measurement score and sampled whole-surface Chamfer ratio. **The nasal ROI loss was not included in checkpoint selection**, so this is not a nose-optimized selection protocol.
- Evaluation: same scan alignments and metrics as the current surface-aware benchmark. Mesh PLYs and machine-readable results were saved under ignored `research-data/` artifacts.

## Results

| Metric on 11 RealDenseFace validation identities | Face Studio baseline | Candidate | Paired result |
| --- | ---: | ---: | --- |
| Whole-face surface error (mm) | 42.676 | 31.495 | −11.181 mm; 95% bootstrap CI [−12.638, −9.704], candidate better 11/11 |
| Face-region surface error (mm) | 16.919 | 10.619 | −6.300 mm; CI [−6.799, −5.829], candidate better 11/11 |
| Nose length MAE (mm) | 4.049 | 1.014 | −3.035 mm; CI [−3.773, −2.341], candidate better 11/11 |
| Nose tip projection MAE (mm) | 13.240 | 7.650 | −5.590 mm; CI [−6.644, −4.526], candidate better 11/11 |
| Nasal height MAE (mm) | 3.323 | 3.716 | +0.393 mm; CI [−0.181, +1.035], candidate better 5/11 |
| Alar width MAE (mm) | 2.336 | 3.776 | +1.440 mm; CI [−0.574, +3.282], candidate better 3/11 |
| Alar-width / IOD ratio MAPE | 15.087% | 9.435% | −5.652 pp; CI [−9.545, −1.329], candidate better 7/11 |

The candidate also beat UVFaceFusion on face-region surface error (10.619 vs 15.732 mm; 11/11 subjects), but its ratio MAPE was worse (9.435% vs 7.823%; candidate better 4/11, worse 7/11). Against VGGTFace, face-region surface error was lower (10.619 vs 17.073 mm) and ratio MAPE was lower (9.435% vs 12.932%), but the paired ratio confidence interval crossed zero. These are same-cohort comparisons and do not establish general superiority.

### External transfer check

The frozen checkpoint was applied without tuning to the existing four-identity 3dMDLab two-view pilot. Compared with Face Studio, its nose surface error increased by 2.072 percentage points of interocular width (95% paired bootstrap CI [+1.340, +2.578], worse on 4/4 identities); face surface error increased by 5.185 pp (CI [+3.356, +7.856], worse 4/4). Alar ratio error changed by +1.281 pp (CI [−10.560, +11.024], worse 3/4). This is a small diagnostic pilot, but it directly warns that the RealDenseFace validation gain did not transfer to this external capture domain.

## Interpretation and next experiment

The first run's in-domain gain cannot be attributed to the ROI because it also changed two-view training and topology weight. The controlled follow-up below isolates the ROI and finds no reliable gain in the target nose-length or tip metric. The external pilot shows mixed measurement changes and a face-surface regression. The candidate therefore does not establish that Face Studio beats other methods across datasets.

The next useful direction is to inspect failure localization and the relationship between scan visibility, nasal ROI support, and measurement landmarks. Any new loss should be selected against declared nose metrics as well as full-face geometry, while keeping the 3dMDLab pilot diagnostic rather than repeatedly tuning against it. A new, untouched scan cohort is needed for a paper claim.

## Matched nasal-loss ablation (completed)

The controlled pair is now complete. Both arms start from the same area-guard5 checkpoint and use the same seed, two-view sampling, dense point-map weight (0.1), triangle-validity weight (20), and early-stop rule. The sole intended difference is nasal ROI weight 1.0 versus 0.0. Both selected epoch 9. Each arm independently used the same fixed validation identities; paired bootstrap intervals below use 50,000 resamples of the 11 subject-level differences.

| Metric, nasal loss minus control | Mean difference | 95% paired bootstrap CI | Nasal arm better / worse |
| --- | ---: | ---: | ---: |
| Nose length MAE | +0.073 mm | [−0.042, +0.185] | 4 / 7 |
| Tip projection MAE | −0.180 mm | [−0.415, +0.038] | 7 / 4 |
| Nasal height MAE | −0.114 mm | [−0.236, +0.020] | 8 / 3 |
| Alar width MAE | −0.220 mm | [−0.422, +0.021] | 9 / 2 |
| Alar-width/IOD ratio MAPE | −0.041 percentage points | [−0.451, +0.368] | 5 / 6 |
| Whole-face surface error | −0.882 mm | [−1.288, −0.479] | 10 / 1 |
| Face-region surface error | −0.222 mm | [−0.513, +0.015] | 6 / 5 |

None of the four direct nasal measurement differences has an interval excluding zero; nose length was numerically slightly worse with the ROI. The whole-face surface result favors the ROI arm, but this was not a preregistered nose metric, and the checkpoints were independently selected with a criterion that excludes nasal ROI loss. Do not interpret it as proof of a nose-specific effect. Triangle flips remained (2 in the nasal arm, 3 in control).

On the four-person 3dMDLab subject-macro pilot, nasal-minus-control nose surface error was −0.055 pp IWD (CI [−0.207, +0.171], better 3/4); nose-length error was −1.722 pp (CI [−2.414, −0.896], better 4/4); ratio APE was −0.651 pp (CI [−1.058, −0.299], better 4/4). Nasal-height error worsened +0.388 pp (CI [+0.014, +0.762], worse 3/4), tip-protrusion error worsened +0.557 pp (CI [+0.138, +0.864], worse 3/4), and face-surface error worsened +1.057 pp (CI [+0.371, +2.005], worse 4/4). This tiny pilot is diagnostic only and does not reverse the broader transfer concern.

**Conclusion:** the nasal ROI did not demonstrate a reliable improvement in the target nose length or tip metric over dense scan supervision alone. Retain the negative/mixed result and do not promote the ROI loss as the next model default. Full paired artifacts: `research-data/skullptor-normal-estimator/surface-aware-nasal-pointmap-matched-ablation.json` and `research-data/3dmdlab-nasal-pointmap-matched-ablation.json`.

## Reproduction artifacts

- Training code: `research/train_surface_aware_projected_corrector.py`
- RealDenseFace JSON: `research-data/skullptor-normal-estimator/surface-aware-nasal-pointmap-two-view.json`
- Matched competitor JSON: `research-data/skullptor-normal-estimator/surface-aware-nasal-pointmap-two-view-comparison.json`
- 3dMDLab transfer JSON: `research-data/3dmdlab-nasal-pointmap-two-view-transfer.json`
- Dense-only control JSON and matched ablation: `research-data/skullptor-normal-estimator/surface-aware-dense-pointmap-control-two-view.json` and `research-data/skullptor-normal-estimator/surface-aware-nasal-pointmap-matched-ablation.json`
- 3dMDLab control and matched ablation: `research-data/3dmdlab-dense-pointmap-control-two-view-transfer.json` and `research-data/3dmdlab-nasal-pointmap-matched-ablation.json`
- Validation meshes and transfer meshes: sibling `*-meshes/` directories under `research-data/`

