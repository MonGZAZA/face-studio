# W160 literature scout — sparse-view UV fusion and multi-view normals

**Search date:** 2026-12-29. **Scope:** open 2024–2026 multi-view face geometry methods that can consume uncalibrated RGB and potentially transfer to the five-view Face Studio contract. Searches used arXiv, official project/GitHub pages, and paper supplements; no dataset bytes or checkpoints were downloaded in this scouting step.

## Candidates

### UVFaceFusion (2026)

- Xin Ming, Yuxuan Han, Junhai Yong, and Feng Xu, “UVFaceFusion: Fast Multi-view Topologically Consistent Face Reconstruction in the Wild via UV-space Neural Fusion,” *ACM Transactions on Graphics* 45(6), Article 233 (December 2026), [arXiv:2607.18798](https://arxiv.org/abs/2607.18798), [official code](https://github.com/grignarder/UVFaceFusion).
- The paper describes VGGT per-view point maps, Pixel3DMM UV correspondences, and a mask-aware UV-space neural fusion network that samples a fixed-topology face mesh. The official preprocessing pipeline takes RGB images and runs the geometry/correspondence models itself; it does not ask the user for camera extrinsics. Its repo is GPL-3.0; VGGT, Pixel3DMM, and downloaded model assets have their own terms and must be audited independently.
- The paper reports the principal configuration with 16 views and under 3 seconds on an RTX 4090. Its supplement evaluates sparse four-view inputs and reports substantial error increase for the 16-view model; a separately retrained four-view model partially recovers that loss. The released repository README says training code remains to be released. A five-view use of the published checkpoint is therefore an unverified transfer setting, not a paper-supported result.
- **Why test:** unlike W159's single-image normal teacher, this is a current multi-backbone, feed-forward, fixed-topology geometry candidate and its input interface is close to the five-RGB-view product contract. It is a research candidate only; the source's headline results do not establish five-view performance on Face Studio.

### Skullptor (CVPR 2026)

- Noé Artru, Rukhshanda Hussain, Emeline Got, Alexandre Messier, David B. Lindell, and Abdallah Dib, “Skullptor: High Fidelity 3D Head Reconstruction in Seconds with Multi-View Normal Prediction,” CVPR 2026, [arXiv:2602.21100](https://arxiv.org/abs/2602.21100), [official Ubisoft La Forge code](https://github.com/ubisoft/ubisoft-laforge-Skullptor), [official project page](https://ubisoft-laforge.github.io/character/skullptor/).
- Its cross-view normal attention is directly relevant to W156–W159. The official README says the trained model cannot be redistributed because it was fine-tuned on private Triplegangers scans; the public inference path can use base DAViD instead. The mesh optimization also expects camera parameters. This blocks a faithful pretrained Skullptor comparison under the present five-view uncalibrated contract without a new, licensed training effort.
- The reported setup is controlled/synchronized capture; the authors identify reflections, blur, and occlusion as limitations. The paper's results on NPHM and Multiface are not Face Studio results.

### MOCHI (CVPR 2026)

- Panagiotis P. Filntisis et al., “Registration-Free Learnable Multi-View Capture of Faces in Dense Semantic Correspondence,” CVPR 2026, [arXiv:2605.01450](https://arxiv.org/abs/2605.01450), [official code](https://github.com/filby89/mochi).
- MOCHI's raw-scan training and point-map/normal supervision are relevant to topology and surface metrics. Its published input setup uses calibrated multi-view images, so its published pipeline does not satisfy the current no-extrinsics interface without a separately validated pose-estimation stage. Do not treat it as a drop-in candidate.

## W160 decision

Prioritize a bounded compatibility run of the public UVFaceFusion checkpoint on five exact W156-selected RDF-232 images per subject. First verify the public assets, licenses, five-view tensor path, available target-scan cache, and model output topology on a small fixed subject subset. Do not fit or tune on those subjects, score no scan endpoint in the feasibility pilot, and keep all large assets on Colab. A successful pilot authorizes a separately frozen full development scan evaluation; it does not establish accuracy.
