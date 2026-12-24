# GLVD reproduction status

## Method screened

GLVD (Guided Learned Vertex Descent, NeurIPS 2025) combines a per-vertex
neural-field update with dynamically predicted 3-D keypoints. The keypoints
provide global structural guidance while relative vertex-to-keypoint encoding
conditions each iterative vertex update. The paper reports single-view and
few-view evaluations on 3DFAW and H3DS.

## Why it is relevant

GLVD is a strong neighboring method for the Face Studio problem because it
uses global 3-D keypoints to constrain local surface refinement. It supports
the hypothesis that endpoint geometry should be corrected in a shared 3-D
frame rather than treated as independent 2-D landmarks.

## Reproduction decision

No numerical GLVD benchmark is reported in this branch. The official project
page provides the paper and qualitative/method description, but no executable
GLVD repository, trained checkpoint, H3DS preprocessing package, or keypoint
template assets. The public LVD repository is not a GLVD implementation and
substituting it would violate the requirement to reproduce the published
algorithm faithfully.

An exact reproduction would require:

1. the authors' GLVD weights for the keypoint and vertex-update modules;
2. the H3DS/3DFAW image, mask, camera and template preprocessing used by the
   paper;
3. the trained camera-pose estimator for multi-view canonicalization; and
4. the paper's registered keypoint/template assets.

The Face Studio endpoint correction remains a separate method: it predicts
scan-supervised offsets for four anatomical endpoints and evaluates a ratio,
whereas GLVD predicts a general surface through iterative vertex descent.

## Sources

- [GLVD project page](https://crisalixsa.github.io/glvd/)
- [GLVD NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/60ad54a20c2ee3a2ff414ad664d2af44-Paper-Conference.pdf)
- [LVD repository (different method)](https://github.com/enriccorona/LVD)


## Repository and asset recheck (23 Dec 2026)

The public `CrisalixSA/glvd` GitHub repository is the Jekyll project page (website source), not GLVD training or inference code; the project page still links no checkpoint. The GLVD experiments in this branch are architecture-inspired ablations, not an exact method reproduction.

Pixel3DMM does have a public official inference/tracking repository. It includes code and prior checkpoints, and its README says the inference path requires FLAME assets obtained through the FLAME account process. The local research checkout has the two prior checkpoints but no licensed FLAME model files. This branch has executed the prior networks and Face-Studio-specific UV/normal diagnostics, not the complete official FLAME fitting procedure. Full Pixel3DMM comparison is the next reproducible frontier baseline after authorized FLAME assets are present. The project page currently links benchmark/data as forthcoming. Sources: [Pixel3DMM official code](https://github.com/SimonGiebenhain/pixel3dmm), [project page](https://simongiebenhain.github.io/pixel3dmm/), [GLVD repo](https://github.com/CrisalixSA/glvd).
