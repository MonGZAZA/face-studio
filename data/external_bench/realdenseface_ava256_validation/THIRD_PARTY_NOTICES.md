# Sources and licensing

The source Ava-256 dataset was created by the Codec Avatars Team at Meta Reality
Labs, Meta, and released under Creative Commons Attribution-NonCommercial 4.0
International (CC BY-NC 4.0). Its creators retain their rights in the source data.

- Source: https://github.com/facebookresearch/ava-256
- Datasheet: https://github.com/facebookresearch/ava-256/blob/main/DATASHEET.md
- Original license: https://github.com/facebookresearch/ava-256/blob/main/LICENSE
- License text: LICENSE in this repository
- Canonical license: https://creativecommons.org/licenses/by-nc/4.0/

RealDenseFace processing and registration annotations were prepared by Linzhou Li,
Tianjia Shao, and Kun Zhou, Zhejiang University. Our contributions to this dataset
release are also offered under CC BY-NC 4.0 to the extent that we hold the rights
necessary to do so. This does not replace or expand any third-party rights.

Changes include sample/view selection, the existing linear-to-sRGB image
conversion, FLAME registration with per-frame vertex offsets, geometry export,
bounding boxes, dataset splits, and repackaging. Images and segmentation files
are copied byte-for-byte from the existing RealDenseFace processed training
inputs. The release is a processed subset, not the complete original Ava-256.

The standard FLAME 2023 model is an independent dependency subject to its own
terms: https://flame.is.tue.mpg.de/modellicense.html . Users who reconstruct or
render using that model must obtain it separately and comply with those terms.
No model pickle, template, shape/expression/pose basis, joint regression matrix,
skinning weights, topology, or UV asset is bundled. Dataset licensing does not
grant additional rights to those assets, nor to privacy or publicity rights.

The material is provided without warranties; retain the source license's
disclaimers and notices when redistributing it. No endorsement by Meta or the
FLAME authors is implied.
