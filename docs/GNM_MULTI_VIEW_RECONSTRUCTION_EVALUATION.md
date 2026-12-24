# GNM multi-view reconstruction evaluation

## Question

Can a recent released parametric head model improve Face Studio's two-photo
reconstruction on the scan references already staged in this repository?

## Method

I ran Google's GNM Head Prediction v4 with its released GLR EdgeXXS landmark
detector and GMR ViT-L regression model. For each 3dMDLab subject, the official
`SINGLE_PERSON_IMAGES` fitting scenario saw the same two photos as Face
Studio. The official 2,000-step same-person fit shared identity across the
photos and fitted expression, pose, and translation per view. Scan files were
not opened by either the single-image runner or the multi-view fitting runner.

The official model and fitting code are available in the
[GNM repository](https://github.com/google/GNM); the project uses the
Apache-2.0 release. The official prediction docs describe the same-person
multi-image scenario and its shared-identity parameterization in the
[prediction README](https://github.com/google/GNM/blob/main/gnm/prediction/README.md).

For scoring, each predicted mesh was similarity-aligned to its corresponding
3dMDLab scan with four scan-defined landmarks: 68-point indices 31, 35, 39,
and 42. The scans were used only after inference. I then measured symmetric
nearest-sample surface error inside a nose-centered 2-IWD region and inside a
scan-defined central-face mask. Face Studio and GNM used the same scan samples,
alignment points, regions, and per-capture seeds. Ratio error compares each
method's predicted alar-width / inner-canthal-width with the scan ratio.

This is a custom diagnostic, not the official ITWMM evaluator. It contains
four independent people and eight scan references, so its results are a
small-cohort transfer check.

## Results

| Metric | GNM shared identity, two photos | Face Studio, two photos | GNM minus Face Studio |
|---|---:|---:|---:|
| Nose surface error (% IWD) | 25.67 | **8.75** | +16.92 [14.32, 19.11] |
| Central-face surface error (% IWD) | 36.70 | **20.79** | +15.91 [12.91, 18.99] |
| Alar ratio MAPE | 8.55% | **6.82%** | +1.72 pp [-6.12, 11.09] |

Intervals are subject-bootstrap 95% intervals for the paired difference. The
exact two-sided sign-flip p-value is 0.125 for both surface comparisons and
0.75 for ratio error, with only four independent subjects. GNM was worse on
the nose and central-face surface for all four subjects; ratio error was mixed.

## Can GLR landmarks help the existing mesh?

I also tested the narrower idea of using GNM's 729-point 2D detector as a
landmark source for Face Studio, without using GNM's predicted 3D mesh. The
GNM `HEAD_SPARSE_68` points were mapped to the GLR's 729 canonical landmark
vertices. On each held-out person, a one-to-one mapping from Face Studio's 468
landmarks to iBUG-68 was learned using only the other three people. Scores use
the official 2D iBUG annotations and the annotated inner-canthal distance;
scans are not used. This is still a four-person annotation pilot.

| 2D detector | Mean 68-point error (% IOD) | Alar-width / IOD MAPE |
|---|---:|---:|
| GNM GLR EdgeXXS | 21.89 | 15.63% |
| GNM GLR ViT-L | 21.76 | 15.79% |
| Face Studio detector, fold-trained 68-to-468 mapping | **13.38** | **10.27%** |

The larger GNM detector barely changed full-set 68-point error and did not
improve the alar ratio. Its paired mean error was +8.38% IOD versus Face Studio
(subject-bootstrap 95% interval [+6.81, +9.96]); its ratio MAPE was +5.53
percentage points (interval [+0.57, +10.16]). With four people these remain
pilot results. The 68-point-to-729 mapping uses nearest canonical vertices;
the median canonical mapping distance was 2.32 mm and the maximum was
13.24 mm. This is an additional limitation, though it does not explain the
large difference by itself.

I tested whether a simple subject-held-out landmark bias correction could
salvage GLR. Inputs were normalized by eye distance; for each fold, the mean
68-point residual was estimated from the other three annotated people and
applied to the held-out person's GLR predictions. The correction did not use
scan geometry. Raw versus corrected GLR ViT-L mean 68-point error changed from
21.76 to 13.09% IOD, and alar-ratio MAPE changed from 15.79 to 7.04%. The
corrected 68-point error was close to the Face Studio detector with its own
fold-trained 68-to-468 mapping (12.01% IOD); corrected ratio MAPE was lower
than Face Studio's corrected 10.63% in this pilot. These estimates use only
four identities and a correction fitted specifically on three of them per
fold, so they are exploratory rather than evidence of generalization.

To check whether this 2D signal transferred to 3D, I inserted the same
fold-specific bias after GLR ViT-L landmarks in GNM's shared-identity
two-photo fitter, then scored the resulting meshes against scans. The bias
was learned from the other three people and no scan data were loaded during
fitting. Results are mixed and do not support adopting the correction:

| Metric | Raw GNM | Bias-corrected GNM | Corrected minus raw (95% subject bootstrap CI) |
|---|---:|---:|---:|
| Nose surface error (% IWD) | 25.67 | 26.67 | +1.00 [+0.52, +1.47] |
| Central-face surface error (% IWD) | 36.70 | 34.22 | -2.48 [-5.64, +0.68] |
| Alar ratio MAPE | 8.55% | 13.42% | +4.87 pp [+0.70, +7.47] |
| Held-out 64-landmark error (% IWD) | 36.54 | 34.13 | -2.42 [-3.24, -1.79] |

The central-face and held-out landmark means decreased, but the nose and ratio
regressed; every corrected surface result remained substantially worse than
Face Studio (8.75% nose and 20.79% central-face error). Four-person
uncertainty is large and the per-fold correction is trained on only three
identities. This demonstrates that a better 2D landmark score does not by
itself establish a better 3D fit.

On subject 1, GNM's 2D fitting objective fell from 36.02 to 1.30 during the
2,000 steps. That lower fitting loss did not translate to better scan geometry.
GNM's sparse 68 landmarks use iBUG ordering; upstream issue 75 identified and
fixed a reversed jaw-boundary block, and the checked-out file has the corrected
sequence. Its held-out 64-landmark error was 36.54% IWD. This supports the
surface result, though it remains a diagnostic because the fit is aligned on
four scan landmarks and the cohort is small. See the
[upstream landmark-order issue](https://github.com/google/GNM/issues/75).

## Decision

GNM's released multi-view fitter is reproducible and useful as a comparison,
but its unadapted output did not improve this project's scan-aligned geometry.
Do not replace or blend it into Face Studio based on this experiment. The
result also shows why lower 2D landmark loss alone is not sufficient evidence
of better 3D reconstruction.

This result does not establish that GNM is generally inaccurate. GNM and
Face Studio were trained on different capture distributions, and this cohort
is small. A proper adaptation would need a larger authorized scan cohort,
subject-held-out training, and scan geometry as the selection target. Neither
the full GNM mesh nor its tested GLR landmark outputs improved this pilot. The
currently identified H3DS v2 and Pixel-Face cohorts require access approval;
Texas 3DFRD remains excluded by project instruction.

## Reproduction

```powershell
research-data\gnm-env\Scripts\python.exe research\run_gnm_gmr_single_image.py `
  --input research-data\3dmdlab-real\captures\1\0.png `
  --output research-data\gnm-3dmdlab\subject001-view0.ply

research-data\gnm-env\Scripts\python.exe research\run_gnm_gmr_multiview_fit.py `
  --input-dir research-data\3dmdlab-real\captures\1 `
  --output-dir research-data\gnm-3dmdlab\subject001-multiview

research-data\gnm-env\Scripts\python.exe research\score_gnm_3dmdlab.py

research-data\gnm-env\Scripts\python.exe research\run_gnm_glr_landmarks_3dmdlab.py
research-data\gnm-env\Scripts\python.exe research\score_gnm_glr_2d_3dmdlab.py

research-data\gnm-env\Scripts\python.exe research\run_gnm_glr_landmarks_3dmdlab.py --preset vit_large
research-data\gnm-env\Scripts\python.exe research\score_gnm_glr_2d_3dmdlab.py `
  --gnm research-data\gnm-3dmdlab\glr-vit_large-ibug68-predictions.json `
  --output research-data\gnm-3dmdlab\glr-vit_large-2d-comparison.json
```

The fitting script was run for subjects 1 through 4. Scan-blind predictions
and the machine-readable scores are in the ignored
`research-data/gnm-3dmdlab/` directory. The scripts are
[`run_gnm_gmr_single_image.py`](../research/run_gnm_gmr_single_image.py),
[`run_gnm_gmr_multiview_fit.py`](../research/run_gnm_gmr_multiview_fit.py),
and [`score_gnm_3dmdlab.py`](../research/score_gnm_3dmdlab.py).
The detector comparison uses
[`run_gnm_glr_landmarks_3dmdlab.py`](../research/run_gnm_glr_landmarks_3dmdlab.py)
and [`score_gnm_glr_2d_3dmdlab.py`](../research/score_gnm_glr_2d_3dmdlab.py).
The fold-specific 2D correction and 3D fit are reproduced by
[`run_gnm_gmr_multiview_fit_biascorrected.py`](../research/run_gnm_gmr_multiview_fit_biascorrected.py)
followed by `score_gnm_3dmdlab.py`:

```powershell
research-data\gnm-env\Scripts\python.exe research\run_gnm_gmr_multiview_fit_biascorrected.py
research-data\gnm-env\Scripts\python.exe research\score_gnm_3dmdlab.py
```

These are research-only experiments. No Face Studio production code or
default reconstruction path was changed, and no overall accuracy improvement
was demonstrated.
