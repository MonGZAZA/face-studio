# Open face data and frontier reconstruction audit

Updated 28 Dec 2026. Goal: find a legally usable, independent scan cohort and a
reproducible recent method for improving Face Studio's full mesh geometry.
Texas 3DFRD is excluded per the project instruction.

## What the recent method suggests

GLVD (NeurIPS 2025) combines iteratively predicted 3D facial keypoints with
per-vertex image-conditioned displacement fields. Vertices are encoded
relative to the current keypoints so local updates are constrained by global
facial structure. The paper reports strong single-view and competitive few-view
results. This is a relevant design direction: a multi-view Face Studio residual
could use local image features and cross-view reprojection evidence while
being regularized by coarse anatomical anchors. It is a method to evaluate,
not evidence that Face Studio is accurate. At this audit, the GLVD project page
links to its paper and results but not a public implementation or checkpoint,
so a fair direct reproduction is not currently available from the project
page. [GLVD paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/60ad54a20c2ee3a2ff414ad664d2af44-Abstract-Conference.html),
[project page](https://crisalixsa.github.io/glvd/).

## Candidate datasets

| Dataset | Useful evidence | Access and limitation | Decision |
|---|---|---|---|
| H3DS v2 | 59 full-head scans with calibrated RGB views, masks, cameras, and a released evaluation package; close match to few-view reconstruction | Requires approved access token and is limited to non-commercial research | Best next benchmark if access can be obtained; GLVD itself evaluates on H3DS |
| NoW validation | iPhone photos plus scan references for 20 validation identities; useful ordinary-photo geometry check | Registration is required; the test scans are withheld | Strong independent single-view check after registration |
| Pixel-Face | Official repository lists 655 training and 200 validation identities, synchronized three-view RGB, scan/registration results, and 8,483 samples; the paper abstract describes a larger release, so counts need confirmation with the authors | The best newly found controlled multi-view scan benchmark match; it is not casual phone capture | Noncommercial research only; signed agreement and email-provided download credentials for about 50 GB |
| UEA 3D Face Database | About 100 people with high-resolution scan meshes and photographs in five directions | Useful identity-matched photo/scan transfer, but not synchronized capture | Noncommercial academic use at an accredited institution; agreement and PI endorsement required |
| NeRSemble SVFR | 391 single-view inputs across 20 identities and a benchmark toolkit for mesh submission/scoring | Dataset access is request-based; benchmark evaluation includes landmark alignment and ICP, so also report fixed-alignment results | Strong later external benchmark, but not local today |
| REALY / Headspace | 100 aligned scans, consistent topology/keypoints and nose, mouth, forehead and cheek masks | Download requires signing the Headspace agreement; images are rendered views | Excellent region-aware geometry evaluation, but controlled-render evidence |
| HSRD-100 | Source camera photos and photogrammetry scans; CC BY 4.0 | 10 people, full-body studio scans rather than a face benchmark; repository is 246 GB. A single pose's LOD0 scan is about 230–325 MB and its source-photo archive about 1 GB | Not a practical primary face cohort; do not fetch the repository wholesale |
| 3DFAW-Video | Real phone video paired with high-resolution 3D face sequences | Requires a signed EULA and is limited to challenge purposes | Potential temporal/multi-view evaluation if terms fit; no public unrestricted use |

Sources: [H3DS access, data and terms](https://github.com/CrisalixSA/h3ds),
[NoW dataset and registration](https://now.is.tue.mpg.de/dataset.html),
[Pixel-Face official repository](https://github.com/zyg11/Pixel-Face),
[UEA 3D Face Database](https://uea3dfaces.wordpress.com/),
[NeRSemble benchmark toolkit](https://kaldir.vc.in.tum.de/nersemble_benchmark/benchmark/docs),
[REALY / Headspace access](https://github.com/czh-98/REALY),
[HSRD-100 files](https://huggingface.co/datasets/digitalrealitylab/HSRD-100),
[3DFAW-Video access terms](https://3dfaw.github.io/).

## Research direction

Keep the best current scan-trained mesh corrector research-only until its
external nasal-surface regression is resolved. The next high-value comparison
is H3DS v2 or NoW validation, with identical input images and frozen baselines.
For any method inspired by GLVD, use progressively updated 3D anchors and
per-vertex image features, but train and select only on existing training
identities. Score whole-face and scan-defined nose surfaces plus mesh-derived
width, length, height and protrusion; preserve fixed-alignment and official
benchmark scores as separate metrics. A dataset agreement or access gate must
be satisfied before using gated data. No SOTA claim follows from the current
AST or four-person 3dMDLab pilot.

## Official implementation and asset recheck (23 Dec 2026)

The official Pixel3DMM project page now links a public code repository. The repository contains its inference/tracking code and two pretrained prior checkpoints, but states that tracking uses FLAME and requires a FLAME account. The local ignored checkout has the normal and UV checkpoints (about 1.47 GB and 2.25 GB); this worktree does not contain the licensed FLAME model assets. Prior runs in this project verified normal/UV prior inference and used UV predictions in Face Studio-specific ablations, but did not reproduce the complete official FLAME fitting pipeline. The complete fit is therefore a concrete next research comparison once the authorized FLAME asset is available. The official benchmark data are still linked as “soon” on the project page, so published evaluation figures cannot be reproduced here from that page alone. See the [official code and setup](https://github.com/SimonGiebenhain/pixel3dmm) and [project page](https://simongiebenhain.github.io/pixel3dmm/).

I also checked the public `CrisalixSA/glvd` repository directly. It contains the Jekyll project page, not the GLVD training or inference implementation, and the project page still links the paper but no model/code. The existing GLVD-inspired Face Studio experiments remain adaptations, not an exact reproduction. See the [public repository](https://github.com/CrisalixSA/glvd) and [NeurIPS paper record](https://proceedings.neurips.cc/paper_files/paper/2025/hash/60ad54a20c2ee3a2ff414ad664d2af44-Abstract-Conference.html).

## GNM Head Prediction multi-view transfer check (24 Dec 2026)

I ran Google's released GNM Head Prediction v4, including its official shared-
identity `SINGLE_PERSON_IMAGES` fitting path, on the same two 3dMDLab photos per
subject used by Face Studio. The released code is Apache-2.0. In this four-
subject pilot, GNM reduced its 2D fitting loss but did not improve scan geometry:
under the same four-landmark scan alignment, nasal surface error was 25.67%
IWD versus 8.75% for Face Studio, central-face surface error was 36.70% versus
20.79%, and ratio MAPE was 8.55% versus 6.82%. These are custom diagnostics,
not official ITWMM scores; only four people were available. Do not substitute
the unadapted GNM output into Face Studio. Reproduction and limitations are in
[`GNM_MULTI_VIEW_RECONSTRUCTION_EVALUATION.md`](GNM_MULTI_VIEW_RECONSTRUCTION_EVALUATION.md).
The GNM GLR EdgeXXS and ViT-L landmark detectors were also worse than
Face Studio's detector on held-out 2D 3dMDLab annotations (21.89 and 21.76%
IOD error versus 13.38%); the higher-capacity detector did not close the gap.
As a follow-up, a fold-specific mean landmark-bias correction trained on the
other three identities reduced GLR ViT-L's held-out 2D error to 13.09% IOD
and alar-ratio MAPE to 7.04% in this four-person pilot. When inserted into the
two-view GNM fitter, however, it only modestly reduced central-face surface
error (36.70 to 34.22% IWD) and raised nasal error (25.67 to 26.67%) and ratio
error (8.55 to 13.42%). All corrected 3D errors remained worse than Face
Studio. This rejects the simple correction as a reconstruction improvement;
it supports testing 2D calibration only as one component of a broader
scan-supervised method. No production code was changed. The paired results and
reproduction command are in the linked GNM evaluation report.
