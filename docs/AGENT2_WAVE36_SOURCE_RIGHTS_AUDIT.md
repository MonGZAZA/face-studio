# Agent 2 Wave 36: Direct source and rights verification

**Date:** 2026-12-28
**Colab job:** `20261228_025348_agent2_wave36_dataset_source_rights_audit`
**Hardware:** NVIDIA L4, 22.03 GB VRAM
**Outcome:** DAD-3DHeads access gate confirmed; structured-light Figshare item has no attached data; a stronger CMU capture cohort surfaced for Wave 37.

## L4 metadata audit

The script queried public metadata endpoints only and fetched no dataset payloads. All five requests succeeded; job exit code was 0, script runtime 8.61 seconds, and `datasetPayloadDownloads=0`. No access request was submitted.

### DAD-3DHeads

The Hugging Face dataset API reports `gated="manual"`, `license=cc-by-nc-sa-4.0`, and archive entries for train, validation, and test. Its access prompt requires an institutional email and acceptance of noncommercial research/education terms, individual responsibility and indemnity, no distribution beyond the researcher’s immediate group, and permission revocable by the provider. The public dataset page is reachable, but the data are gated. The official dataset page and repo confirm 44,898 single-image examples with 3D head annotations; the annotations are fitted FLAME-style geometry, not independent scan truth for the full cohort. The paper describes validation against separate NoW/Stirling scan benchmarks on a selected subset. This source is not a replacement for identity-disjoint five-view scans and cannot be accessed under the current public-only audit.

### Structured-light Figshare candidate

The Figshare API confirms the record “3D Facial Plastic Surgery Simulation: Based on the Structured Light” is CC BY 4.0 metadata with an empty `files` list. It is a publication record, not a downloadable scan cohort.

### New candidate: CMU monocular-video face geometry cohort

The [CMU thesis](https://publications.ri.cmu.edu/storage/publications/2019/07/MSR_Thesis_Shubham_Agrawal.pdf) and [WACV paper](https://openaccess.thecvf.com/content_WACV_2020/papers/Agrawal_High_Accuracy_Face_Geometry_Capture_using_a_Smartphone_Video_WACV_2020_paper.pdf) describe 200 iPhone X video sequences from 100 subjects, 50–80 keyframes per sequence, and high-accuracy Artec Eva scans for 10 subjects. The capture is a moving-camera profile-to-profile sweep, which is close to the five-view input protocol and has genuine scan-based evaluation for the 10-subject subset. The thesis says the dataset is made available, but the official publication page and thesis text inspected so far do not provide a direct download location or explicit dataset license. Treat this as a promising but unverified access lead. Wave 37 checks the authors’ public code/repository metadata only; no face payload is accessed.

## Reproducibility

- Script: `research/agent2_wave36_dataset_source_rights_audit_l4.py`
- Result: `artifacts/agent2_colab_explorer/agent2_wave36_dataset_source_rights_audit_result.json`
- No model was trained or evaluated. **No model improvement was demonstrated.**
