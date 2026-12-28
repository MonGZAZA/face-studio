# Agent 2 Wave 33: Public GitHub dataset audit

**Date:** 2026-12-28
**Colab job:** `20261228_024013_agent2_wave33_github_public_dataset_audit`
**Hardware:** NVIDIA L4, 22.03 GB VRAM
**Outcome:** no eligible paired RGB and registered-scan source found; no payload downloaded.

## Method

Queried the public GitHub repository search API with eight face-mesh, 3D-scan, multiview, and reconstruction phrases. The job found six unique repositories, inspected five recursive repository trees, and manually reviewed four broad metadata candidates. One repository tree (`reedsfeed/Paperpals3D`) returned HTTP 409 and could not be inspected. Search requests had no failures. The script downloaded no face images, videos, scans, archives, or model weights. Extension-based tree signals were treated as leads only.

## Candidate dispositions

| Candidate | Evidence | Decision |
| --- | --- | --- |
| [kaist-ami/NeuFace](https://github.com/kaist-ami/NeuFace) | Official code provides FLAME tracking scripts for separately obtained MEAD and CelebV-HQ videos. Its README explicitly says the original videos/images are not provided. The tree contains templates, UV masks, and FLAME assets, but no raw video. | Exclude: no delivered paired RGB plus independent registered scan truth; input data have separate access terms. |
| [davidecoluzzi/Shape-and-action-unit-extraction-of-3D-human-face-meshes-by-multilinear-dimensionality-reduction](https://github.com/davidecoluzzi/Shape-and-action-unit-extraction-of-3D-human-face-meshes-by-multilinear-dimensionality-reduction) | Repository description reports 360 Kinect 3D face representations from 20 people. Tree inspection found 8,756 entries, dominated by a committed Python virtual environment; no relevant geometry file was identified by the audit. No repository license metadata was present. | Exclude: no paired RGB evidence and no clear dataset reuse terms. |
| [sepahead/cobot-atlas](https://github.com/sepahead/cobot-atlas) | Search/tree heuristic surfaced robot, animal, and synthetic object meshes. | False positive; unrelated to human face evaluation. |
| [BettyJiang815/ebc-3dmesh](https://github.com/BettyJiang815/ebc-3dmesh) | Six-entry mesh-quality evaluation repository, no face data or geometry payload in inspected tree. | Exclude: not a face cohort. |
| [reedsfeed/Paperpals3D](https://github.com/reedsfeed/Paperpals3D) | Recursive Git tree request returned HTTP 409. | Inaccessible in this pass; no data fetched. |

## Follow-up lead: CRBP

The [CRBP project page](https://sahil301290.github.io/CRBP-3D-to-2.5D/) describes six fixed rendered viewpoints for 105 Bosphorus subjects and distribution through IEEE DataPort (DOI `10.21227/4qns-ys45`). It also states that use is subject to the underlying Bosphorus database license and asks users to secure Bosphorus access. This is a promising standardized multiview derived set, but it is not original captured RGB, the source cohort is gated, and access/licensing eligibility has not been established. Wave 34 checks only public access metadata; it does not download the dataset.

## Reproducibility and limits

- Script: `research/agent2_wave33_github_public_dataset_audit_l4.py`
- Collected result: `artifacts/agent2_colab_explorer/agent2_wave33_github_public_dataset_audit_result.json`
- L4 runtime recorded by result: 76.12 seconds; exit code 0.
- GitHub repository search and tree heuristics are incomplete and can return false positives. A tree-level absence signal does not prove that an external dataset cannot be obtained.
- No model was trained or evaluated in this wave. **No model improvement was demonstrated.**
