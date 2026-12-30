# W105 — Public face dataset metadata scout

## Question

Can a public, permissively licensed dataset provide a small, subject-disjoint set of five RGB views and matched continuous scan surfaces for independent Face Studio evaluation, without using camera calibration at inference?

## Procedure

Queried Hugging Face repository metadata and file-tree metadata on the Colab Pro NVIDIA L4 for HSRD-100, Multi4D, RealDenseFace-Ava256, and Pixel3DMM. The HSRD pass also read its 48,523-byte `manifest/files.csv` into memory to inspect paths and declared sizes. No dataset payload, image, mesh, checkpoint, or weight file was downloaded. Job: `20261228_223509_agent2_w105_hsrd_manifest_audit`; exit code 0; runtime 12.68 s.

## Findings

- **HSRD-100:** public, ungated, CC BY 4.0. Its manifest contains 600 entries across scans, LODs, and source material, but every CSV `size` is zero. The Hub tree API returned 50 directory entries and no file entries. This pass therefore cannot estimate a minimal subject subset's storage, establish exact photo/scan pairing, or verify usable face-only surface alignment. Keep it as a candidate pending a metadata-only path audit or a bounded staging plan.
- **Multi4D:** metadata API returned HTTP 401 without credentials. No files were accessed; license, size, and independent-cohort status were not revalidated in this job.
- **RealDenseFace-Ava256:** public, ungated, CC BY-NC 4.0. Hub tree listed 41 files totaling 3,663,094,004 bytes. Existing validation identities have already been used in this project, and its fitted FLAME targets do not supply independent physical-scan truth; do not call it a fresh external surface benchmark.
- **Pixel3DMM:** public, ungated, CC BY-NC 4.0. Two checkpoints total 3,715,816,761 bytes. The method predicts dense normals/UV and fits FLAME from one image; it is a method lead, not a drop-in five-view true-surface solution.

The Hugging Face HSRD card reports a repository footprint around 246 GB, far above 17 GB of free local storage. This figure is card-level context, not a measured subset size. The W105 transfer copied only the small JSON result; no large data reached C: or the Drive bridge.

## Decision

No new external benchmark is cleared for download or evaluation. HSRD remains the best metadata candidate because it advertises multi-camera RGB and scan LODs under CC BY 4.0, but W105 lacks sufficient per-file size and pairing evidence. Multi4D remains inaccessible to the unauthenticated API. Continue development-only hypothesis work under the existing RDF protocol; do not retune on RDF-11 or previously opened external cohorts. A future HSRD feasibility step must use manifest/path metadata or a tiny approved metadata sample first and must report exact five-view plus mesh storage before staging any payload.

## Reproducibility and limits

Runner: [`agent2_w105_public_face_dataset_scout.py`](../../scripts/agent2_research/agent2_w105_public_face_dataset_scout.py). Result: [`agent2_w105_public_face_dataset_scout_result.json`](../agent2_colab_explorer/agent2_w105_public_face_dataset_scout_result.json). This is repository metadata feasibility only: no accuracy result, no model change, no download, and no claim that HSRD passes the five-view protocol. Sources: [HSRD-100 card](https://huggingface.co/datasets/digitalrealitylab/HSRD-100), [Multi4D card](https://huggingface.co/Ubisoft/ubisoft-laforge-multi4D), [RealDenseFace card](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256), [Pixel3DMM paper](https://arxiv.org/abs/2505.00615), [Pixel3DMM code](https://github.com/simongiebenhain/pixel3dmm), [Pixel3DMM weights](https://huggingface.co/SimonGiebenhain/Pixel3dmm).

## W106–W108 correction and follow-up

W106's path-scoped Hub query resolved the W105 metadata limitation: exact file sizes are available below the HSRD subject/pose paths, including `Photos.zip` (1,166,678,818 B) and `Scan-LOD2.zip` (23,356,602 B) for HSR0040-Body-004. W107 verified the archive contents and selected five RGB-only views for one pose. W108 then passed joint five-view model execution feasibility on L4. These later findings supersede W105's statement that exact sizes could not be established for this one pose; they do not yet establish a complete multi-identity evaluation protocol or surface accuracy. Details: [`W106_W107_REPORT.md`](W106_W107_REPORT.md), [`W108_REPORT.md`](W108_REPORT.md).
