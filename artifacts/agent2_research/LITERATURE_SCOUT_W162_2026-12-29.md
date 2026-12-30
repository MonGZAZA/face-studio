# W162 literature scout — next surface-reconstruction candidates

**Search date:** 2026-12-29. **Scope:** face-specific 2025–2026 work with public implementation/assets that could inform five-view uncalibrated Face Studio reconstruction. This is paper and terms triage, not a result on Face Studio data.

## RealDenseFace — best adjacent follow-up

- Linzhou Li, Tianjia Shao, and Kun Zhou, “RealDenseFace: Real-time Monocular 3D Face Reconstruction from Dense UV-space Priors,” arXiv:2608.09238 (2026), [paper](https://arxiv.org/abs/2608.09238), [official code](https://github.com/LinzhouLi/RealDenseFace), [official model card](https://huggingface.co/LinzhouLi/RealDenseFace).
- The method predicts dense UV correspondence and relative-depth maps from one RGB image and fits FLAME with a CUDA Gauss–Newton solver. The repository supports single images and monocular sequences; its NeRSemble multi-view example uses synchronized camera videos. It is not a ready-made uncalibrated five-photo fusion model.
- The code is MIT. The ViT-S/ViT-B weights use the DINOv3 license. The FLAME model is separately licensed and is not redistributed. Any Face Studio evaluation would first require verified access to the exact FLAME asset and terms; existing research-only checkpoint availability does not establish a right to use FLAME.
- **Possible value:** a distinct dense-prior fitting family and FLAME-topology output could provide a surface-oriented candidate or per-view identity-consistency control. A five-view aggregation would be a new Face Studio adaptation, requiring a frozen rule for shared identity and per-view expression. Do not call this published multi-view performance.

## Candidates not promoted to the next direct test

- **FaceLift** ([ICCV 2025 paper](https://openaccess.thecvf.com/content/ICCV2025/html/Lyu_FaceLift_Learning_Generalizable_Single_Image_3D_Face_Reconstruction_from_Synthetic_ICCV_2025_paper.html), [official code](https://github.com/weijielyu/FaceLift)) generates multi-view images and a 3D Gaussian head from one photo. Its representation is not the fixed-topology surface required for the current scan diagnostic; it could be useful later for appearance completion, not a like-for-like surface baseline.
- **GeoFace** ([arXiv](https://arxiv.org/abs/2606.27659)) jointly generates multi-view images and canonical UV geometry from one reference. The task is consistent face generation rather than direct reconstruction of the observed five photos, so its generated geometry would not be a fair primary accuracy candidate.
- **VGGTFace** ([official code](https://github.com/grignarder/vggtface)) reconstructs topologically consistent face meshes from in-the-wild multi-view images, but the authors identify UVFaceFusion as their newer successor with higher reported quality and speed. W160 already evaluated the successor's five-view interface; VGGTFace remains a potential implementation-ablation baseline only if its own checkpoint terms and performance question justify another full run.

## Research decision

Keep W161 as the immediate priority: W160 established 10/10 five-view technical feasibility, and the full RDF-232 development scan diagnostic is now running. Do not begin RealDenseFace inference until FLAME's license/access status is resolved and a five-view aggregation protocol is preregistered. Preserve the current separation between scan-scored development evidence and locked RDF-11/external cohorts.
