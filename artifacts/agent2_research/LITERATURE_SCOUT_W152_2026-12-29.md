# W152 literature and data scout (2026-12-29)

## Findings

- **Skullptor** (Artru et al., CVPR 2026; [arXiv:2602.21100](https://arxiv.org/abs/2602.21100)) estimates multi-view normals and optimizes a head mesh through inverse rendering. Its published setup assumes known camera poses and shows ten light-stage views, so it does not directly satisfy Face Studio's five uncalibrated RGB-view input contract. The [official project page](https://ubisoft-laforge.github.io/character/skullptor/) documents the pose-aware pipeline. The [official repository](https://github.com/ubisoft/ubisoft-laforge-Skullptor) says the purpose-trained weights are private/not redistributed; no weights or data were fetched.
- **TopoRig** ([Hugging Face dataset card](https://huggingface.co/datasets/SoroushMehraban/TopoRig_Dataset)) is a potentially useful source of RGB and rigged/FLAME-style mesh supervision. Its full release is listed at roughly 112 GiB, so it is not a sensible local or Colab bulk download for this campaign. Fitted/rigged meshes are training labels, not independent physical-surface truth. The card's license and subset/file metadata must be checked by W152 before considering a bounded subset. No data were fetched.
- **RealDenseFace-Ava256** ([Hugging Face dataset card](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256)) is a multiview, calibrated collection with registered FLAME meshes. It may support representation or capture studies but does not provide independent physical ground truth for the required exact 5,023-surface endpoint.
- **HSRD-100** is not treated as newly independent validation: the campaign has already opened a nine-subject pilot, and the remaining identity holdout must stay sealed until a candidate is frozen.
- **Multi4D** is derived from Multiface and therefore is not an independent new cohort for external validation.

## W152 decision

W152 is a metadata-only readiness audit. It will query the four fixed Hub repository metadata endpoints and count image files/aggregate bytes already present in the Colab workspace. It will not download dataset payloads or model weights and will not open locked or external cohorts. A source only advances if access, license, provenance, pairing, and bounded-subset criteria are all satisfied. Otherwise the next experiment must use already staged development data and be explicitly described as development-only.

## Scope boundary

No model improvement is claimed by this scout. The literature leads expose a mismatch: the strongest recent normal-based approach assumes calibrated poses and unavailable trained weights, while available fitted-mesh corpora do not replace independent physical-surface validation.
