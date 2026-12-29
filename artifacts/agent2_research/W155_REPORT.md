# W155 — DAViD asset and L4 inference feasibility

## Asset and contract audit

- Official sources confirm DAViD is a single-image human surface-normal estimator. Its Base ONNX is listed at 428.42 MB and MIT licensed. Skullptor's multi-view optimizer expects known camera parameters, and its purpose-trained checkpoint is not redistributable.
- The corrected Colab inventory checked the existing W155 evaluator's model path, prepared-data path, Face Studio model roots, research artifacts, Drive data/models/artifacts, and NVMe cache. No exact DAViD or Skullptor model was staged; no prepared `skullptor-realdenseface` directory was staged.
- Static Face Studio source inspection found that `FusionResult.alignments` exposes a per-view similarity rotation inferred during landmark fusion. Its documented direction maps canonical fused positions into the observation frame. This is a potential no-extrinsics orientation signal. DAViD's output-axis convention relative to that frame remains unverified.

## Stage 1 inference pilot

Colab job `20261229_062939_agent2_w155_david_single_image_gpu_pilot` exited 0 on NVIDIA L4. It installed ONNX Runtime GPU 1.30.0, fetched the official Microsoft DAViD Base ONNX to Colab's ephemeral workspace, and ran one existing RDF-232 RGB image.

- Model bytes: 449,232,211; SHA-256: `3d37ecc812b6b50a09c514f3c8c8ad95da5cd6ae9b68c425bc52f1c9cd78c344`.
- CUDA 13.0; active ONNX session providers: CUDA and CPU fallback; first-call latency 1.280 seconds.
- Input was `1×3×512×512` BGR float32 in `[0,1]`; output was finite `1×3×512×512`, with mean and median vector norms both 1.0 after the model output check.
- The ONNX model was not collected to Windows or Drive. Only the small JSON record was collected.

## Decision and limits

Stage 1 **passed** as an inference feasibility check. It does not show that normals have the correct axis orientation for Face Studio, agree across views, or improve any mesh or scan endpoint. No camera extrinsics, scan labels, locked data, or external cohorts were opened. The DAViD branch remains research-only pending W156's five-view, landmark-pose canonical consistency pilot.

## Evidence

- Protocol: [`W155_PROTOCOL.md`](W155_PROTOCOL.md)
- Runtime result: [`agent2_w155_david_single_image_gpu_pilot.json`](../agent2_colab_explorer/agent2_w155_david_single_image_gpu_pilot.json)
- Corrected asset inventory: [`agent2_w155_david_asset_contract_audit.json`](../agent2_colab_explorer/agent2_w155_david_asset_contract_audit.json)
- Job: `20261229_062939_agent2_w155_david_single_image_gpu_pilot`, exit 0, L4, 106.28 seconds.
