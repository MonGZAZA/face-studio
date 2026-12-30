# W155 protocol: DAViD normal-teacher inference feasibility

## Stage 1 question

Can the official Microsoft DAViD Base per-image normal model run on the Colab Pro L4 with the CUDA provider, producing a finite `(1,3,512,512)` output from one existing RDF-232 development RGB image under the model card's BGR `float32` `[0,1]` input convention?

## Hypothesis and decision

The CUDA 13 Colab L4 can execute the official 428.42 MB MIT-licensed Base ONNX after installing a compatible ONNX Runtime GPU package remotely. Pass requires the model size to match the official artifact scale, a recorded SHA-256, active `CUDAExecutionProvider`, exact output shape, and finite values. Fail if the official asset cannot be fetched, the hash/size is inconsistent, the CUDA provider cannot initialize, or output shape/values are invalid.

## Data, storage, and boundary

- Use one existing W5 RDF-232 development RGB image; do not read a scan, locked RDF-11, or external cohort.
- Download the model only from the official Microsoft DAViD Azure endpoint into `/content/workspace/.cache/agent2_w155/` on Colab. Do not collect the model to Windows or Drive.
- All compute stays on Colab Pro NVIDIA L4. Collect only a small JSON record containing asset size/hash, provider, timing, and output sanity fields.
- This is an execution feasibility check only. It cannot establish normal accuracy, axis convention, cross-view consistency, reconstruction gain, or production value.

## Follow-up gate

Only after Stage 1 passes, preregister a separate multi-view experiment. It must establish the camera-space normal convention and use only the landmark-derived Face Studio per-view alignment under exactly five uncalibrated RGB views. No camera extrinsics may enter as model inputs. Scan scoring requires a separate leakage-safe protocol and null controls.
