# W158 — Pixel3DMM normal teacher L4 feasibility

## Outcome

The second W158 attempt passed the preregistered one-image feasibility check on Colab Pro NVIDIA L4. The first attempt exited before inference because PyTorch's weights-only default rejected serialized OmegaConf metadata; after recording that failure, the rerun called the official loader with `weights_only=False` only after verifying the author-hosted artifact's frozen hash and byte count.

- Checkpoint: **1,469,022,184 bytes**, SHA-256 `e856799d55db54c7537c8ee3c5a4938c13cc0b24082ce7e4e7f35f0d0f0e28da`, fetched from the author repository and retained on Colab ephemeral storage.
- Official code revision: `fcd1fa973c7715b02a8948dfc679dff53cf85924`.
- Runtime: PyTorch `2.14.1+cu130`, NVIDIA L4 (`22.03 GiB`), two-pass horizontal-flip TTA; **0.408 s** measured inference.
- Output: finite `(1,1,3,512,512)` normal tensor; mean raw norm `0.8562`, median `0.8395`. The official evaluation path normalizes vectors; the next consistency runner will normalize before angular scoring.
- The model card/project source states Pixel3DMM normals use FLAME coordinates. No Face Studio pose rotation was applied.

## Claim boundary

The smoke input was one source photo resized directly to 512×512 with an all-foreground mask. Official Pixel3DMM preprocessing normally supplies a face crop and parser mask, so this pilot does **not** validate faithful preprocessing or accuracy. No scan target, locked/external cohort, or production code was used. Only the small JSON result was collected; no checkpoint or image payload was copied to Windows/Drive.

## Evidence

- Preregistration: [`W158_PROTOCOL.md`](W158_PROTOCOL.md), including the recorded loader amendment.
- Result: [`agent2_w158_pixel3dmm_normal_gpu_pilot.json`](../agent2_colab_explorer/agent2_w158_pixel3dmm_normal_gpu_pilot.json)
- Successful job: `20261229_065629_agent2_w158_pixel3dmm_normal_gpu_pilot_rerun`, exit 0, 27.89 seconds bridge time.
- Initial load failure: `20261229_065411_agent2_w158_pixel3dmm_normal_gpu_pilot`, exit 1 before inference; no result collected.
