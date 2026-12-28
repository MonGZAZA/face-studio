# Agent 2 Wave 38: CMU archive metadata search

**Date:** 2026-12-28
**Colab job:** `20261228_030116_agent2_wave38_cmu_archive_metadata_search`
**Hardware:** NVIDIA L4, 22.03 GB VRAM
**Outcome:** no direct CMU cohort deposit found in the queried DataCite, Zenodo, and Figshare metadata; access remains unverified.

## Method and results

Queried three DataCite title/creator expressions, three Zenodo expressions, and two Figshare terms for the thesis/paper names, author, face geometry, iPhone capture, and Artec scans. No dataset payload or file URL was retrieved. `payloadDownloads=0`; job exit code was 0 after 58.02 seconds.

- DataCite: one exact paper-title expression returned the arXiv paper record, one creator/title expression returned zero, and one exact-title query returned HTTP 500. The latter is an API failure, not a zero-result finding.
- Zenodo: two exact title queries returned zero. A broad query returned 124,325 records; the 25 returned hits were noisy and unrelated. This broad result cannot support a conclusion about deposit absence.
- Figshare: both focused terms returned zero records.

## Disposition

No archive result provides a direct cohort distribution path. Combined with Wave 37’s author-repository inspection, the CMU cohort remains promising technically but is not publicly accessible through a verified route in this audit. Because one DataCite query failed and the broad Zenodo query was low precision, absence is not proven. Do not fetch data or request access until an official route and terms are identified.

## Reproducibility

- Script: `research/agent2_wave38_cmu_archive_metadata_search_l4.py`
- Result: `artifacts/agent2_colab_explorer/agent2_wave38_cmu_archive_metadata_search_result.json`
- No model was trained or evaluated. **No model improvement was demonstrated.**
