# Literature search log: cross-view geometric accuracy

Checked **2026-12-21** using public paper/project pages. This is a focused
research-gap search, not a formal systematic review: it targets methods that
combine multi-view face geometry, canonical correspondences, landmark drift,
or measurement accuracy.

## Supplemental 2026 benchmark/prior check (2026-12-22)

The NeRSemble Benchmark v2 introduces an explicit single-view 3-D face
reconstruction track with 391 images from 20 people and multi-view-stereo
point-cloud ground truth. It evaluates posed and neutral reconstruction on
held-out views, rather than anatomical ratios. This is a stronger future
external test for surface fidelity, but it is not a five-photo ratio benchmark
and cannot replace the current endpoint experiment.
[Benchmark](https://kaldir.vc.tum.de/nersemble_benchmark/benchmark/svfr)

The same check confirmed that Pixel3DMM (2025) uses per-pixel UV and normal
priors plus FLAME fitting, FaceLift (ICCV 2025) generates consistent views
before reconstructing 3-D Gaussian splats, and FitDiff (WACV 2025) uses
diffusion to estimate shape and reflectance from one image. These are relevant
geometric priors, but none reports scan-defined nasal-width / inner-eye-width
ratio error under a fixed five-photo protocol.

## Queries and screening

| Query family | Main eligible leads | Why it matters to Face Studio |
|---|---|---|
| `2025 multi-view 3D face reconstruction landmark consistency geometry` | VGGTFace (AAAI 2026), GeoFace (2026), cross-view UV-position consistency | Shared geometry and topology are addressed, but not scan-supervised anatomical ratios |
| `2025 3D facial landmark localization multi-view consistency` | PAL-Net (2025), FaceLift, Zeng et al. | Landmark localization is improved, but the target is generic landmark error rather than four metric endpoints |
| `2024 facial ratio measurement 3D reconstruction multi-view` | No direct five-photo scan-supervised ratio method located | Supports a narrowly scoped gap, not an exhaustive absence claim |
| `2024/2025 multi-view consensus 3D facial landmarks` | Multi-view Consensus CNN / `mvlm`; NeuFace | These enforce scan- or mesh-level consistency, but do not train a five-photo endpoint correction for scan-defined ratios |
| `2025 multi-view face reconstruction deep fusion` | DF-MVR (ICME 2025) | Fuses image features for generic mesh RMSE on Pixel-Face/Bosphorus; no endpoint-level ratio target or subject-held-out ratio protocol |
| `2025 face reconstruction evaluation alignment correspondence benchmark` | M3DFB (FG 2025) | Decomposes error into cropping, correspondence, alignment and scan-distance stages; supports our separation of endpoint/ratio error from surface diagnostics |
| `2025 multi-view head capture calibrated scan five frames` | TEMPEH / FaMoS | Demonstrates calibrated multi-camera head capture with scan supervision and five-frame validation, but uses a synchronized rig and predicts a full FLAME mesh rather than phone-photo endpoint ratios |
| `2025 few-shot face reconstruction keypoint guidance` | GLVD (Guided Learned Vertex Descent) | Uses predicted 3-D keypoints as global guidance for per-vertex refinement and reports one-/three-view results on H3DS; it is a strong neighboring geometry method, but does not target scan-defined anatomical ratios |

## Closest papers read

**VGGTFace** uses frozen VGGT point maps, Pixel3DMM UV coordinates and a
topology-aware bundle adjustment with Laplacian regularization. Its objective
is to fuse dense per-view geometry into a topologically consistent mesh. It is
the closest *reconstruction* baseline, and it is already benchmarked locally;
it does not define a scan-supervised correction of nasal/inner-eye endpoints or
report ratio MAPE.

**GeoFace** jointly generates multi-view RGB images and a canonical FLAME UV
position map with a geometry-guided attention-alignment loss. Its experiments
measure cross-view consistency and reconstruction quality on RenderMe-360 and
NeRSemble. It is relevant evidence that canonical geometry can constrain views,
but it is a generative prior and not a measurement-specific endpoint model.

**High-Quality Full-Head 3D Avatar Generation from Any Single Portrait Image**
uses identity/expression-aware multi-view diffusion and generates 96 orbital
views. It targets full-head visual reconstruction and identity consistency, not
metric scan-defined ratios.

**Single-View 3D Face Reconstruction via Cross-View Consistency Constraints**
uses UV-position, texture and photometric consistency in a two-stage network.
It reports a Florence RMSE comparison, but the evaluated outcome is generic
mesh reconstruction rather than bilateral anatomical endpoint error.

**Multi-view Consensus CNN / mvlm** is a closely related landmarking system:
the released tool generalizes multi-view consensus landmark placement to
several 2-D detectors and predicts landmarks on a 3-D scan. It is evidence that
cross-view consensus is an established direction, so Face Studio must not claim
that consensus itself is novel. The remaining distinction is the target and
protocol: our head predicts scan-defined nasal and inner-eye endpoint offsets
from five ordinary photos and is evaluated by subject-held-out anatomical ratio
error.

**NeuFace** uses a mesh-level multi-view consistency loss for multi-camera face
videos, bootstrapping a confidence-weighted target mesh across views. This is a
strong neighboring formulation, but it optimizes mesh consistency and landmark
reprojection rather than a ratio-specific endpoint correction. It motivates
including a mesh-consistency ablation and reporting transfer separately from
the endpoint result.

**DF-MVR (ICME 2025)** performs weakly supervised multi-view feature fusion and
reports generic reconstruction RMSE on Pixel-Face and Bosphorus. It is relevant
as a reconstruction baseline, but it does not provide the scan-defined
bilateral ratio labels or the five-photo subject-held-out ratio evaluation used
here.

**M3DFB (FG 2025)** argues that reported 3-D face reconstruction error is a
composition of cropping, correspondence, alignment and scan-distance choices.
This directly motivates the branch's separation of fixed-frame surface
diagnostics, ICP-normalized exploratory values, endpoint error and final ratio
error. It is a benchmark/protocol contribution rather than an endpoint
correction method, so it strengthens the evaluation design but is not a direct
algorithmic baseline.

**TEMPEH / FaMoS** provides an important capture-regime control: it uses
calibrated synchronized multi-view images and scan supervision to reconstruct
FLAME heads, with five-frame validation samples. Its setting is a controlled
multi-camera rig, not ordinary phone photos, and its objective is full-mesh
reconstruction. We therefore treat it as evidence for how a high-quality
multi-view upper bound should be collected, not as a directly comparable
ratio method.

**GLVD (Guided Learned Vertex Descent)** combines a learned per-vertex update
field with globally predicted 3-D keypoints and evaluates single-view and
few-view reconstruction on H3DS. It is relevant because it uses global
keypoints as a structural constraint rather than only as a final measurement.
The released paper does not define the four endpoint labels or the fixed
five-photo ratio protocol used here, and no executable GLVD checkpoint is
present in this worktree, so it is recorded as a literature comparator rather
than an unexecuted numerical baseline.

**NeRSemble Benchmark v2** is the closest public evaluation infrastructure for
the single-image part of this project. It provides 391 images from 20 people
and point-cloud ground truth reconstructed from multiple camera views, with
held-out-view evaluation for posed and neutral reconstruction. It directly
addresses surface fidelity, but its task is mesh accuracy and
expression/identity disentanglement rather than anatomical ratio accuracy. It
is therefore a future external benchmark, not a number to mix with AST-Face
ratio MAPE. [Benchmark](https://kaldir.vc.tum.de/nersemble_benchmark/benchmark/svfr)

**DF-MVR** was also checked as a reproducible published baseline. The official
repository and both released checkpoints were obtained, but the inference graph
requires the separately licensed BFM09 `BFM_model_front.mat` and the private
Pixel-Face data layout. Since neither is available in this worktree, no
DF-MVR number is reported. This is a blocked exact reproduction, not an
approximation disguised as a benchmark; the details are in
`docs/DF_MVR_REPRODUCTION_STATUS.md`.

**UEA 3D Face Database** is a dataset candidate rather than an algorithmic
baseline. Its official description reports approximately 100 participants,
neutral photographs in five orientations and Artec Eva scanning-set OBJ meshes
described as ground truth. It is closer to the desired five-view protocol than
NoW, but access requires a signed agreement and the public page does not expose
camera calibration. It should be evaluated as a real-photo transfer set if the
PI-approved archive becomes available; it is not counted in the current
results.

## Updated gap statement

The search found strong neighboring work on dense cross-view geometry,
topology-aware fusion and generated-view consistency. It did not find a paper
that evaluates all of the following together: five ordinary photos of one
person, independent scan-defined nasal and inner-eye endpoints, a learned
cross-view endpoint-drift correction, and subject-held-out ratio error. This is
the defensible scope of the Face Studio contribution; it is not a claim that
cross-view consistency or landmark correction is new in general.

## Sources

- [VGGTFace original paper](https://xufeng.site/publications/2026/mx%20VGGTFace.pdf)
- [GeoFace original paper](https://arxiv.org/abs/2606.27659)
- [High-Quality Full-Head 3D Avatar Generation](https://arxiv.org/abs/2503.08516)
- [Cross-View Consistency Constraints](https://www.sciengine.com/doi/10.3724/SP.J.1089.2024.19772)
- [PAL-Net](https://arxiv.org/abs/2510.00910)
- [FaceLift](https://openaccess.thecvf.com/content/CVPR2024/papers/Ferman_FaceLift_Semi-supervised_3D_Facial_Landmark_Localization_CVPR_2024_paper.pdf)
- [FaceLift (ICCV 2025 reconstruction paper)](https://openaccess.thecvf.com/content/ICCV2025/papers/Lyu_FaceLift_Learning_Generalizable_Single_Image_3D_Face_Reconstruction_from_Synthetic_ICCV2025_paper.pdf)
- [Pixel3DMM (2025)](https://arxiv.org/abs/2505.00615)
- [FitDiff (WACV 2025)](https://openaccess.thecvf.com/content/WACV2025/papers/Galanakis_FitDiff_Robust_Monocular_3D_Facial_Shape_and_Reflectance_Estimation_using_WACV2025_paper.pdf)
- [mvlm / Multi-view Consensus CNN implementation](https://github.com/cvjena/mvlm)
- [NeuFace (TMLR 2024)](https://www.krafton.ai/wp-content/uploads/sites/4/2024/08/neuface_tmlr24.pdf)
- [DF-MVR (ICME 2025)](https://pure.kfupm.edu.sa/en/publications/from-2d-images-to-3d-model-weakly-supervised-multi-view-face-reco/)
- [GLVD (NeurIPS 2025)](https://arxiv.org/abs/2510.06046)
- [NeRSemble geometric benchmark](https://kaldir.vc.cit.tum.de/nersemble_benchmark/benchmark/svfr)
- [M3DFB: 3D Face Reconstruction Error Decomposed](https://arxiv.org/abs/2505.18025)
- [TEMPEH / Instant Multi-View Head Capture](https://openaccess.thecvf.com/content/CVPR2022/html/Choutas_Instant_Multi-View_Head_Capture_Through_Learnable_Registration_CVPR_2022_paper.html)
- [UEA 3D Face Database](https://uea3dfaces.wordpress.com/)

## Focused 2026 update: external ground truth and perceptual head models

**NeRSemble benchmark v2 SVFR** is the most concrete newly verified external single-view geometry route. Its official page describes 391 cropped images from 20 identities and evaluation against high-quality posed/neutral 3D point clouds; the official toolkit gives access through an approval form and documents the download/submission process. This is a strong independent external test for single-view mesh geometry, but it does not directly test the current five-view pipeline or our nasal ratio. Access and terms remain unresolved; the archive is not staged. Candidate classification: benchmark substrate / claim limiter, not a method baseline. [Official benchmark](https://kaldir.vc.in.tum.de/nersemble_benchmark/benchmark/svfr), [official toolkit](https://github.com/tobias-kirschstein/nersemble-benchmark).

**PercHead (CVPR 2026)** is a direct single-image head-reconstruction neighbor with official training/inference code and perceptual DINOv2/SAM2.1 losses. Its reported quantitative table uses rendered-view PSNR, SSIM, LPIPS, DreamSim and ArcFace; the paper text inspected here has no Chamfer or scan-surface accuracy measure. Candidate classification: direct perceptual reconstruction competitor and geometry-claim limiter, but not a verified scan-geometry baseline. [Paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Oroz_PercHead_Perceptual_Head_Model_for_Single-Image_3D_Head_Reconstruction__CVPR_2026_paper.pdf), [project site](https://antoniooroz.github.io/PercHead/).

**High-Fidelity Single-Image Head Modeling with Industry-Grade Topology** (arXiv:2605.04524) uses coarse-to-fine rig/joint/vertex optimization with normal, curvature and conformal constraints. The paper abstract reports a professional-artist user study but no matched scan-distance result. Candidate classification: adjacent topology/geometry regularization work and claim limiter, not a numerical accuracy baseline until scan-ground-truth results are found. [arXiv record](https://arxiv.org/abs/2605.04524).

**Claim impact:** keep the new controlled surface-plus-ratio hybrid result narrowly framed; do not claim SOTA or general superiority. The essential next check is a frozen external 3D-ground-truth test. NeRSemble v2 is promising for single-view geometry after authorized access, while a five-view external capture cohort remains separately needed.
