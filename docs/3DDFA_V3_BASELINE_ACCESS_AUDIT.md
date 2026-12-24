# 3DDFA-V3 baseline access audit

## Current status

The official 3DDFA-V3 source repository is present under the ignored
`research-data/3DDFA-V3` directory, but its inference assets are not. The local
`assets/` folder contains only the upstream README. Therefore no 3DDFA-V3
inference or accuracy comparison has been run.

The upstream asset index lists a 96.5 MB `net_recon.pth` checkpoint, a 104 MB
`face_model.npy`, and a small camera/crop helper file. The model file is
described by the authors as based on 3DDFA-V3, BFM, Exp_Pca, and Deep3D. The
repository code is MIT licensed, but the asset page does not state a separate
license for those model files. The 3DDFA code license therefore does not by
itself establish permission to use the face-model data.

The Basel Face Model license grants internal, non-commercial research,
evaluation, or testing rights to the licensee. It restricts use to the
licensee and the license terms prohibit creating derivatives from the licensed
data. Because the 3DDFA-V3 face model is described as BFM-based and the
asset-specific terms are not explicit, this project should not download or
use the checkpoint/model bundle unless the applicable license and project
authorization are established.

## Research value if access is established

3DDFA-V3 is a useful 2024 comparison because it combines a parametric face
reconstruction with semantic facial-part segmentation. A fair experiment
would compare its single-image output with Face Studio and other available
baselines on the same held-out photos and scan targets, reporting matched
surface geometry and measurements separately. Its different topology and
single-image protocol mean its published benchmark numbers cannot be copied
into the Face Studio tables as direct comparisons.

## Sources

- [Official 3DDFA-V3 repository and asset instructions](https://github.com/wang-zidu/3DDFA-V3)
- [Official 3DDFA-V3 asset listing](https://huggingface.co/datasets/Zidu-Wang/3DDFA-V3/tree/main/assets)
- [Basel Face Model non-commercial license](https://faces.dmi.unibas.ch/bfm/content/basel_face_model/downloads/BFM_NonCommercial_License_Agreement.pdf)
