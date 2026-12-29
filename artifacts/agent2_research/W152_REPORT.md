# W152 report: public data and raw RGB readiness

## Execution

The first job, `20261229_053121_agent2_w152_public_data_readiness`, completed on the NVIDIA L4 in 3.108 seconds but counted only loose image files. That omission led to an incorrect broad statement that no raw RGB inputs were staged. The archive-aware correction, `20261229_054024_agent2_w152_archive_aware_readiness_correction`, inspected TAR/ZIP member headers without extracting payloads and supersedes the initial inventory. Neither job fetched dataset payloads or model weights, and neither opened a locked or external accuracy cohort.

## Results

| Repository | Public / gated | Hub license metadata | Result |
|---|---|---|---|
| TopoRig_Dataset | public / ungated | `other` | 1,235 listed siblings; Hub API did not provide sizes. License and subset suitability remain unresolved. |
| HSRD-100 | public / ungated | CC BY 4.0 | 1,305 listed siblings; Hub API did not provide sizes. Prior path-scoped W106–W115 work is more informative: a one-pose pilot and nine-identity scan evaluation already exist, with registration/alignment caveats. |
| RealDenseFace-Ava256 | public / ungated | CC BY-NC 4.0 | 1,056 listed siblings; Hub API did not provide sizes. The already staged 13 validation TARs contain the RGB inputs described below. Registered FLAME data remain unsuitable as independent physical-surface truth. |
| Ubisoft Multi4D | request returned HTTP 401 | unknown | No file metadata was inspected. |

The corrected inventory found 0 loose image files, but found **13 archives totaling 1,069,783,040 bytes** under `/content/workspace/data`. Their headers list **37,270 RGB image members** with **1,041,073,149 declared uncompressed bytes**; archive scanning reported zero errors. No image bytes were extracted in this audit. The staged RealDenseFace RGB inputs therefore are available for a bounded experiment without another download. The W95/W92 and W107/W115 historical runs remain valid for their stated scopes.

## Decision

W152 found no new dataset cleared for bulk staging. TopoRig remains unsuitable for a bounded acquisition decision until its `other` license and per-file/subset sizes are resolved. HSRD is still the strongest scan-paired lead, but it is not unexplored: W115 already evaluated nine identities and W119–W122 documented registration/alignment limitations. Multi4D remains unavailable to this unauthenticated metadata request. W152 does verify the already staged RealDenseFace archive set and supports W153's bounded selector-coverage experiment. No new accuracy claim or candidate promotion follows from W152.

## Mission status update

The broad mission remains active. Wave 3 has partial teacher feasibility and a failed joint synthetic normal/depth pretraining gate (W67/W69); the gated W68 transfer was not run. Wave 6 has synthetic fixed-photo burst studies (W70–W79) and synchronized-camera selector simulations (W92/W123), but no live handheld phone sweep. W152's zero image-file count is scoped to its three roots and is not evidence that prior experiments had no RGB inputs. See [`OBJECTIVE_REQUIREMENTS_AUDIT_W152.md`](OBJECTIVE_REQUIREMENTS_AUDIT_W152.md) and the cited wave reports for limits.

## Evidence

- Result JSON: [`agent2_w152_public_data_readiness_result.json`](../agent2_colab_explorer/agent2_w152_public_data_readiness_result.json)
- Protocol: [`W152_PROTOCOL.md`](W152_PROTOCOL.md)
- Literature/data scout: [`LITERATURE_SCOUT_W152_2026-12-29.md`](LITERATURE_SCOUT_W152_2026-12-29.md)
- Earlier HSRD evidence: [`W106_W107_REPORT.md`](W106_W107_REPORT.md), [`W108_REPORT.md`](W108_REPORT.md), and `W115_REPORT.md` through `W123_REPORT.md`.
