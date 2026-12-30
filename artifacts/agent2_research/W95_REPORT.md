# W95 report: DenseMarks multiview teacher feasibility

## Question

Can the released DenseMarks teacher process the five RGB views selected by W92 at 512×512 on the Colab Pro L4, and do its published row-aligned canonical anchors beat a shuffled-anchor control on held-out RealDenseFace validation images?

## Run and outcome

The first setup attempt stopped before inference because it used the Hugging Face revision string as a GitHub source revision. That setup error was corrected by resolving and recording the two repositories' revisions separately. The retry, `20261228_211527_agent2_w95_densemarks_multiview_feasibility_retry1`, exited 0 on the NVIDIA L4.

All 195 selected images (13 subjects × 3 deterministic frames × 5 W92 image-only yaw-quantile views) were decoded, detected, and inferred: 195/195, with no failures. Runtime was 41.76 seconds inside the script (52.2 seconds wall time for the bridge job). Peak allocated/reserved CUDA memory was 0.602/0.697 GiB. Per-image inference latency was 25.08 ms median and 26.14 ms p95. The checkpoint was 507,813,448 bytes and remained on Colab ephemeral storage. Checkpoint revision: `a6a3fe0698481df514314e230f0d24a98eb1fe06`; DenseMarks code revision: `aa67a5dc62339a1176f3cfac3b8d9a5800d65f36`; DINOv3 code revision: `6876159a11b4df116f30f667f8c9888617df0751`.

Mean per-image row-aligned anchor L2 error was 0.04256 in the learned unit cube, versus 0.29427 after deterministic within-image target-row permutation. The paired subject-level difference (aligned minus shuffled) was −0.25172, with a 10,000-resample subject-cluster bootstrap 95% CI [−0.25727, −0.24648] across 13 subjects. All 13 subject means favored the aligned labels. Mean same-frame cross-view anchor spread was 0.04953 L2. This is evidence that the released model and its own published landmark convention run compatibly on this input pipeline; the target convention is not independent ground truth.

## Decision and limits

The runtime and support gates passed. This is a teacher-inference feasibility result only. It does not validate Face Studio reconstruction, true 3D correspondence, continuous-surface RMS, triangle flips, or physical scan accuracy. The validation cohort's registered FLAME surfaces still lack triangle topology and remain unsuitable for the campaign's required physical-surface claim. No production code or weights were changed.

## Evidence

- Result: [`agent2_w95_densemarks_multiview_feasibility_result.json`](../agent2_colab_explorer/agent2_w95_densemarks_multiview_feasibility_result.json)
- Progress: [`agent2_w95_densemarks_multiview_feasibility_progress.json`](../agent2_colab_explorer/agent2_w95_densemarks_multiview_feasibility_progress.json)
- Prespecified design: [`W95_PROTOCOL.md`](W95_PROTOCOL.md)
- Model source: [DenseMarks paper](https://openreview.net/forum?id=KOvRxAMBzV), [official implementation](https://github.com/diddone/densemarks), [model card](https://huggingface.co/diddone/densemarks)
