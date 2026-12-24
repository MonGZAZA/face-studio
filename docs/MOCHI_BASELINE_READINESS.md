# MOCHI multi-view baseline: evidence and local readiness

## Decision

MOCHI is the strongest recent method to prioritize for a fair multi-view mesh baseline. It predicts a canonical FLAME-topology mesh from calibrated multi-view images. Its method combines volumetric multi-view feature fusion, a PLIKS/FLAME topology regularizer, dense synthetic-trained 2D semantic landmarks, and differentiable point-map and normal-map losses. It also offers optional per-capture test-time optimization (TTO).

The work is published at CVPR 2026 and the official paper/code/checkpoint links are public. Its published results are useful evidence that this architecture family can improve geometry: on the FaMoS official test split, the paper reports mean face-region point-to-surface error of 0.36 mm for image-only MOCHI versus 0.49 mm for TEMPEH; on CoMA zero-shot, 0.79 mm versus 1.13 mm. These are the paper's own capture, crop, mask and surface-distance protocol, and do not rank MOCHI against Face Studio, UVFaceFusion or VGGTFace on this project. They must not be copied into the project scorecard as directly comparable results.

## Critical fairness boundary

The primary comparison must use **images only** for every method. MOCHI-TTO uses the target 3D scan to optimize its refinement module, so a TTO output may be reported only in a separate scan-assisted upper-bound track. It cannot be called a photo-only model prediction or compared to Face Studio's photo-only output as if the inputs matched.

The best staged evaluation cohort for an image-only run is RealDenseFace-Ava256 validation: five calibrated views and registered 5,023-vertex scan meshes are already staged. Use the same complete subjects and exact five image files for MOCHI, Face Studio, UVFaceFusion, VGGTFace and MICA. Since RealDenseFace validation has prior project use, call it an exploratory external-transfer check, not a pristine final test. The 96-subject AST cohort is a secondary controlled-render check and also has prior project use. The four-person 3dMDLab cohort has only two images per person and uncertain camera calibration, so it is not a fair five-view calibrated-camera test.

Report dense scan-to-mesh errors under one locked alignment/crop protocol, separate nose-region error, scan-derived alar-width/IOD, nose length, nasal height and tip protrusion, and topology diagnostics. Compare scan-assisted TTO separately. Apply one common camera/preprocessing policy and count people, not frames or expressions, as independent units.

## Local feasibility audit

The official MOCHI repository is already present twice in the worktree (`work/mochi-audit` and `work/mochi-inspection`). The audit checkout is at `1a44fec` and has no local modifications. It contains the official training and refinement code, but no downloaded pretrained checkpoint. Neither checkout contains `assets/FLAME2023/flame2023_no_jaw.pkl`; no `pretrained_models/global.pth` or `pretrained_models/local.pth` is staged. A repository scan found no other FLAME 2023 pickle in the current worktree.

The public README gives direct Google Drive IDs for global and local pretrained checkpoints, but the install script separately prompts for FLAME-account credentials to fetch FLAME 2023. The code expects Python 3.10 and CUDA 12.4, and the launcher is built around the project's preprocessed multi-view grid layout. Stage 3 is a training/refinement command over a dataset list; stage 4 loads a target scan and performs TTO. There is no ready standalone image-only inference command in the repository. Therefore no checkpoint was downloaded and no experiment was run: the required licensed FLAME asset and an established right to use the model package are absent, and downloading a large checkpoint alone would not unblock inference.

The upstream TEMPEH license states use is limited to non-commercial scientific research/education and prohibits commercial-product use. FLAME has a separate model license and account. Treat MOCHI as a research-only comparator unless the relevant licenses permit the intended use. Do not use its weights or data for product training or deployment based only on the fact that the GitHub repository and checkpoint links are public.

## Experiment path if licensed assets become available

1. Record the exact MOCHI commit and hashes for `global.pth`, `local.pth`, FLAME 2023, and all input images.
2. Build a thin inference adapter for the staged RealDenseFace validation views and their calibrated intrinsics/extrinsics. First verify projected face landmarks and image/camera axes on one subject without reading its scan into inference.
3. Export an image-only MOCHI mesh. Keep scan access in a separate scoring process.
4. Run the same locked subjects and image files through the existing matched baselines. Score dense surface geometry and scan-derived nasal measurements from the output mesh; report subject-paired uncertainty.
5. Only after the image-only run is reproducible, run MOCHI-TTO as a separate scan-assisted upper-bound experiment using identical scans and optimization budgets.

If FLAME/model use cannot be licensed for this research context, remove MOCHI from the executable-comparator shortlist and continue with licensed methods already staged. No current model-superiority claim depends on MOCHI.

## Sources

- [CVPR 2026 paper and full text](https://arxiv.org/abs/2605.01450)
- [Official MOCHI project page](https://filby89.github.io/mochi/)
- [Official implementation and checkpoint instructions](https://github.com/filby89/mochi)
- [FLAME model license page](https://flame.is.tue.mpg.de/license.html)
- [TEMPEH/FaMoS software and data license](https://tempeh.is.tue.mpg.de/license.html)
