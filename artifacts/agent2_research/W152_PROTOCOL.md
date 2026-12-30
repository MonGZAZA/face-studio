# W152 protocol: raw-image and public head-data readiness audit

## Question

Do the newly surfaced TopoRig/Skullptor leads provide an ungated, size-feasible source of usable 3D head supervision, and does the current Colab workspace contain raw RGB images needed to evaluate a new detector, depth, or normal model under the five-uncalibrated-view contract?

## Frozen scope

Query Hugging Face metadata only for `SoroushMehraban/TopoRig_Dataset`, `digitalrealitylab/HSRD-100`, `LinzhouLi/RealDenseFace-Ava256`, and `Ubisoft/ubisoft-laforge-multi4D`. Read public repository metadata and count/size information; for any repo marked gated, record that fact and do not inspect its files. Do not fetch dataset payloads or model weights. Inventory loose RGB image files and RGB members inside existing TAR/ZIP archives under the Colab workspace's `research-data`, `data`, and `artifacts/agent2_colab_explorer` roots. Read archive member headers only; do not extract or decode member payloads and do not print subject-level paths.

## Decision criteria

An experiment-data candidate must be publicly ungated, have an explicit license suitable for the stated noncommercial research use, provide image/geometry pairing with known provenance, and fit a bounded subset without downloading a full multi-dozen-GiB repository. Rigged or FLAME-fitted meshes may be training supervision but do not count as independent physical-surface truth. Existing HSRD identity holdout stays unopened until a candidate is frozen.

## Compute and output

Metadata-only job on the Colab Pro NVIDIA L4 through `research/colab_bridge.py`; no training or dataset download. Save one JSON summary and a Markdown literature/data scout. Failure condition: no new source satisfies the requirements or usable image inputs are absent from existing workspace files and archives; in that case pick the next experiment only from already staged data and report the limitation.

## Literature basis

The new relevant model lead is Skullptor (Artru et al., CVPR 2026, arXiv:2602.21100), which uses sparse multi-view normal prediction and inverse-rendering mesh optimization. Its published project requires camera poses and demonstrates ten light-stage views; the official code says its purpose-trained model uses private training data and is not redistributed. This audit determines whether a compatible data path exists before considering any reproduction. See [`LITERATURE_SCOUT_W152_2026-12-29.md`](LITERATURE_SCOUT_W152_2026-12-29.md).
