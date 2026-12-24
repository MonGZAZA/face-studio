# Literature gap for five-photo ratio correction

## What is already established

- **3D-aware multi-view landmark training exists.** Zeng et al. (CVPR 2023)
  synthesize multi-view faces and train a detector with multi-view consistency.
  The target is general 2D/3D landmark detection, not metric ratios from a
  fixed five-photo phone protocol. [Paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Zeng_3D-Aware_Facial_Landmark_Detection_via_Multi-View_Consistent_Training_on_Synthetic_CVPR_2023_paper.pdf)
- **Semi-supervised 3D landmark lifting exists.** FaceLift (CVPR 2024)
  combines a 3D-aware GAN multi-view prior with 2D pseudo-labels from
  in-the-wild videos and uses an uncertainty-aware 2.5D/3D landmark loss.
  It is the closest methodological precedent, but it does not learn a
  scan-supervised correction of ratio endpoints from five phone views.
  [CVF paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Ferman_FaceLift_Semi-supervised_3D_Facial_Landmark_Localization_CVPR_2024_paper.pdf)
- **Cross-view reconstruction constraints exist.** Recent reconstruction work
  uses photometric, texture, and UV-position consistency across views. That
  improves a reconstructed face representation, but it does not evaluate the
  bilateral nasal-width / inner-eye ratio used by Face Studio.
  [Cross-view consistency paper](https://www.sciengine.com/doi/10.3724/SP.J.1089.2024.19772)
- **Uncertainty-aware local refinement exists.** Recent face-alignment work
  uses multi-scale, uncertainty-conditioned refinement to stabilize ambiguous
  landmark cues. This supports using uncertainty as a training weight, but it
  is not a five-view metric calibration method.
  [Pyramidal refinement](https://www.sciencedirect.com/science/article/pii/S0950705125011438)
- **Zero-shot cross-domain landmark guidance is emerging.** VLMark (2026)
  combines coarse geometry from a vision-language model with a specialist
  detector and uses a consistency gate to improve landmark localization without
  target-domain fine-tuning. It is a useful design reference for a domain gate,
  but its benchmarks are 2D landmark NME datasets; it does not estimate a
  scan-defined nasal/inner-eye ratio from five views.
  [arXiv](https://arxiv.org/abs/2612.26847)
- **Dense screen-space priors are now a strong reconstruction baseline.**
  Pixel3DMM (2025) predicts per-pixel UV coordinates and surface normals from
  DINO features, then fits a FLAME model by differentiable optimization. Its
  contribution is dense image-to-surface evidence, not endpoint-specific
  correction. [Paper](https://arxiv.org/abs/2505.00615)
- **RealDenseFace provides a practical dense-prior implementation.** Its
  released predictor produces UV coordinates and relative depth followed by a
  Gauss--Newton FLAME fit. This is the most directly reusable prior for the
  Face Studio pipeline, but its official fit still requires the licensed FLAME
  asset. [Official code](https://github.com/LinzhouLi/RealDenseFace)
- **Evaluation itself is being modularized.** M3DFB (FG 2025) separates mesh
  cropping, correspondence, alignment and scan-distance computation so that
  reported geometric errors can be attributed to a specific evaluation stage.
  This supports our separation of ICP-normalized diagnostics from fixed-frame
  metrics. [Paper and toolkit description](https://pmc.ncbi.nlm.nih.gov/articles/PMC12380054/)

- **Neural parametric heads and geometric pretraining are a newer high-capacity
  direction.** Pix2NPHM (ECCV 2026) predicts neural parametric head-model codes
  from one image using ViTs pretrained on pixel-aligned normals and canonical
  points, then optionally optimizes against those dense cues. Its paper reports
  a 21% gain on the NeRSemble single-view benchmark and a 6% neutral-shape gain
  over the best public method on NoW. This is a strong research lead for richer
  geometry priors, but the official code repository still says “Code Coming
  Soon” and has no release assets, so it is not currently a reproducible
  baseline in this worktree. Its reported benchmark scores also use a different
  single-image protocol and cannot be compared directly with the five-view AST
  ratios. [Paper](https://arxiv.org/abs/2512.17773),
  [official code status](https://github.com/SimonGiebenhain/Pix2NPHM).

- **SHeaP is executable but not the best shape baseline on the current official
  scan leaderboard.** Its released FLAME predictor has already been run here;
  a scan-trained blend lowered held-out RealDenseFace surface error from 4.153
  to 3.954 mm, but the ratio difference was not statistically resolved and the
  transfer to external scans remains mixed. The current NeRSemble board lists
  SHeaP behind RealDenseFace, Pixel3DMM and FlowFace in its single-view L1/L2
  point-to-mesh ranking. This supports keeping it as a valuable shape-prior
  ablation rather than treating it as the target to beat for every metric.
  [Official benchmark](https://kaldir.vc.cit.tum.de/nersemble_benchmark/benchmark/svfr),
  [SHeaP paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Schoneveld_SHeaP_Self-Supervised_Head_Geometry_Predictor_Learned_via_2D_Gaussians_ICCV_2025_paper.pdf).

- **Few-shot learned vertex refinement is a strong neighboring direction.**
  GLVD (NeurIPS 2025) predicts global 3-D keypoints and uses them to guide a
  learned per-vertex descent field for single- and few-view reconstruction on
  H3DS. This supports the hypothesis that global keypoint constraints can
  reduce shape drift, but GLVD does not define scan-supervised nasal/inner-eye
  endpoints or the five-photo ratio objective. It is therefore a comparator
  and possible future backbone, not evidence that endpoint correction has
  already been evaluated. [Paper](https://arxiv.org/abs/2510.06046)

- **Canonical-coordinate prediction is becoming a stronger sequence prior.**
  *Face Anything* (2026) predicts canonical facial coordinates and depth from
  image sequences, explicitly targeting stable correspondence and depth across
  changing views. This is relevant to a future replacement for the frozen
  landmark detector, but its reported task is sequence reconstruction/tracking,
  not scan-defined bilateral ratio measurement from a fixed five-photo set.
  [Paper](https://arxiv.org/abs/2604.19702)
- **New semi-supervised monocular methods still evaluate generic geometry.**
  SS3DFR (2026) introduces 3D landmark and perceptual losses for single-image
  reconstruction. It supports adding a landmark-aware geometric loss, but does
  not test the endpoint correction problem or the nasal-width / inner-eye-width
  ratio used here. [Article](https://doi.org/10.1016/j.jvcir.2026.104784)

## What our search did not find

We found no paper that combines all four of these properties in one evaluated
method: (1) five ordinary phone photos of the same person, (2) scan-defined
bilateral endpoints for nasal width and inner-eye width, (3) a learned
cross-view correction of detector drift, and (4) held-out ratio error on real
photos. Therefore the defensible novelty is **not** “another landmark model”
or a final scalar calibration. It is an endpoint-level, scan-supervised,
 cross-view correction evaluated under the exact five-photo ratio protocol.
The 2026 canonical-coordinate work makes the next extension concrete: replace
or augment sparse landmark lifting with a dense canonical-coordinate/depth prior,
then retain the endpoint-level scan-supervised correction and evaluate whether
the prior reduces cross-view drift. Simply swapping detectors without
scan-supervised endpoint evaluation would not be a sufficient contribution.

## Buildable research method

1. Detect a dense landmark field in each of five views with the same frozen
   baseline detector used by Face Studio.
2. Predict per-view endpoint offsets and confidence for the nasal and inner-eye
   endpoints. The prediction is conditioned on the image crop, yaw estimate,
   visibility, and the other four views.
3. Map the corrected endpoints into a canonical face frame using a rigid
   similarity transform estimated from stable anchors (orbit/forehead/chin),
   not from the two target ratios.
4. Fit one subject-level ratio from the five corrected views using a robust
   Huber consensus objective. The loss has three separately reported terms:
   scan endpoint error, cross-view reprojection consistency, and ratio error.
5. Train and test by subject split. The five views of one person must never be
   split across train and test. Report MAPE, median absolute percentage error,
   p90, endpoint error in millimetres, and a bootstrap confidence interval.

The key ablation is to remove each source of information: no correction,
single-view correction, no confidence weighting, and no cross-view context.
That distinguishes a genuine geometric contribution from a small calibration
effect.

## Updated positioning after the 2025--2026 literature check

The literature now makes two design choices especially important. First, dense
UV/normal/depth predictors such as Pixel3DMM and RealDenseFace should be treated
as geometric evidence providers, not as proof that the final four anatomical
endpoints are accurate. Second, M3DFB's modular evaluation argument supports
reporting the camera-registration, fixed-frame and ICP-normalized results as
separate quantities. The proposed contribution remains the scan-supervised
endpoint layer that consumes those cues and is evaluated on widths and ratios,
not a claim that the dense prior itself is novel.

The focused December 2026 search also checked VGGTFace, GeoFace, a 96-view
portrait-to-head diffusion method, and newer 3-D landmark detectors. These
papers strengthen the neighboring evidence for dense cross-view consistency,
canonical UV geometry, topology-aware fusion and generated-view identity
consistency. None reports the complete target relation used here: five ordinary
photos, scan-defined bilateral nasal/inner-eye endpoints, learned endpoint
drift correction, and subject-held-out ratio error. The exact queries and
screening rationale are preserved in `docs/LITERATURE_SEARCH_LOG.md`.

The newly checked NeRSemble Benchmark v2 narrows the evaluation claim further:
single-view surface reconstruction now has a public multi-view-stereo
point-cloud benchmark, but its outcome is mesh distance on held-out views, not
anatomical ratio error. Face Studio should therefore report both tracks when
NeRSemble access is available: surface fidelity against its point clouds and
ratio fidelity only on a dataset with scan-defined anatomical endpoints. These
metrics should not be pooled or presented as interchangeable.

