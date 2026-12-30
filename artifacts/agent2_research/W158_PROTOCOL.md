# W158 protocol: Pixel3DMM normal-checkpoint L4 feasibility pilot

## Question

Can the author's Pixel3DMM normal checkpoint be obtained from its official model repository, verified against the independently reported digest, loaded using the official project code on the Colab NVIDIA L4, and run on one existing RDF-232 RGB image to produce a finite normal tensor in its documented FLAME coordinate convention?

## Frozen method

- Require NVIDIA L4/CUDA before any checkpoint operation.
- Download only `normals.ckpt` from `SimonGiebenhain/Pixel3dmm`; do not fetch `uv.ckpt`, FLAME/MICA assets, or datasets.
- Require the expected 1,469,022,184-byte payload and SHA-256 `e856799d55db54c7537c8ee3c5a4938c13cc0b24082ce7e4e7f35f0d0f0e28da`. If either differs, stop and report the mismatch.
- The official Lightning checkpoint contains serialized OmegaConf hyperparameters. After the source and frozen size/SHA checks pass, call the official loader with `weights_only=False` explicitly; do not use that mode for any unverified artifact.
- Load the official Pixel3DMM code and checkpoint in Colab ephemeral storage. Run one RDF-232 development RGB image with a 512-square runtime smoke input and record the exact preprocessing/mask choice. The pilot does not count as faithful model evaluation if project-required face crop or segmentation cannot be reproduced.
- Require a finite output tensor with three normal channels and report shape, vector-norm statistics, active execution device, checkpoint digest, and elapsed time. Collect only a small JSON record.

## Pass/fail and scope

- Pass establishes model/code/runtime feasibility and verifies the artifact contract. It makes no normal-accuracy, cross-view consistency, scan-accuracy, or production claim.
- Fail on non-L4 runtime, missing required code/assets, hash/size mismatch, load failure, invalid output, or CPU-only execution.
- No locked/external cohorts, scan target access, model tuning, or checkpoint copy to Windows/Drive.

## Execution amendment (2026-12-29)

The first preregistered run verified and downloaded the official author checkpoint, then exited before model construction because PyTorch 2.14 defaults to weights-only loading and rejected the stored OmegaConf metadata. No inference occurred and no result was collected. The rerun uses the explicit, source-and-checksum-gated `weights_only=False` option already specified above; all inputs, endpoints, and pass criteria remain unchanged.
