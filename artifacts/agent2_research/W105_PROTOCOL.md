# W105 protocol: scout fresh public multi-view 3D face/head benchmarks

## Literature and Hub basis

- Pixel3DMM predicts dense per-pixel normals and UV coordinates from a single image and fits a FLAME model. The published method uses NPHM, FaceScape, and Ava256 registrations; it does not directly solve this project's five-view uncalibrated fusion problem. Its HF weights are listed at 3.72 GB under CC BY-NC 4.0, so no weights are staged in this metadata wave. Sources: [paper](https://arxiv.org/abs/2505.00615), [official code](https://github.com/simongiebenhain/pixel3dmm), [HF weights](https://huggingface.co/SimonGiebenhain/Pixel3dmm).
- HSRD-100's HF card advertises CC BY 4.0, 10 identities × 10 poses, 3D scan LODs, and source photographs from a 112-camera rig. It may provide subject-disjoint five-view image/mesh tuples if the face crops are sufficiently resolved and the mesh supports exact surface scoring. Source: [dataset card](https://huggingface.co/datasets/digitalrealitylab/HSRD-100).
- Multi4D advertises 8,004 raw scans across six Multiface subjects but about 44 GB and a research-only copyleft license; it may be too costly and subject-limited. RealDenseFace-Ava256 has an available validation slice already used in this project; the HF card lists 23.1 GB overall and says FLAME topology is separately licensed. Sources: [Multi4D](https://huggingface.co/Ubisoft/ubisoft-laforge-multi4D), [RealDenseFace](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256).

## Hypothesis

The strongest next external benchmark candidate is HSRD-100 if a minimal, ungated, CC BY 4.0 subset can supply exactly five source RGB views per identity plus a usable scan surface without camera metadata entering inference. A scan-only bundle is insufficient; source photos and surface mesh must be matched by pose and identity.

## L4 metadata audit

- On Colab Pro L4, query the Hugging Face Hub API for repository privacy/gating/license, tree entries, and exact byte sizes for HSRD-100, Multi4D, RealDenseFace-Ava256, and Pixel3DMM weights. Do not download any data, images, meshes, or model weights.
- For HSRD-100, estimate the smallest one-pose-per-person subset that includes the five-camera photos and highest practical scan LOD. Report bytes per artifact type and whether source-photo files and mesh files are paired by pose.
- Fail the benchmark candidate if gated, license-incompatible, missing camera RGB, mismatched pose/mesh, unresolvable face-region alignment, no continuous triangle surface, or the smallest useful subset exceeds the bridge's documented staging limits. Never use Texas 3DFRD.

## Decision boundary

This is a metadata-only feasibility result. It cannot support a reconstruction accuracy claim. A passing candidate requires a separate prespecified five-view uncalibrated-input protocol, held-out identities, exact surface alignment/scoring, and GPU evaluation before any download or benchmark run.
