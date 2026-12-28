# Agent 2 Wave 34: CRBP public access metadata

**Date:** 2026-12-28
**Colab job:** `20261228_024539_agent2_wave34_crbp_access_audit`
**Hardware:** NVIDIA L4, 22.03 GB VRAM
**Outcome:** distribution landing pages respond, but access and source-license eligibility remain unverified; no payload downloaded.

## Method and observations

The L4 script made streaming HTTP requests and closed each response without reading its body. The CRBP project page returned HTTP 200. The DOI `10.21227/4qns-ys45` redirected once to the IEEE DataPort record, which returned HTTP 200; the direct DataPort URL also returned HTTP 200. These are landing-page responses only and do not establish anonymous file access, permitted reuse, or source-dataset license compatibility. The attempted Bosphorus project URL failed DNS resolution; this is an endpoint failure, not evidence that the dataset is unavailable.

No images, meshes, archives, or other dataset payloads were read or downloaded. `payloadDownloads=0`; the request error was recorded in the collected JSON. Job exit code was 0 and script runtime was 6.76 seconds.

## Disposition

CRBP remains a promising six-view rendered derivative described as covering 105 Bosphorus subjects. Its own project page says use is subject to Bosphorus licensing and that users should secure source-database access. Until source access and permission are established, do not use CRBP for training or evaluation and do not infer that HTTP 200 means files are downloadable. The fixed rendered views may also differ from original captured RGB and from the required registered-scan protocol.

## Reproducibility

- Script: `research/agent2_wave34_crbp_access_audit_l4.py`
- Result: `artifacts/agent2_colab_explorer/agent2_wave34_crbp_access_audit_result.json`
- No model was trained or evaluated. **No model improvement was demonstrated.**
