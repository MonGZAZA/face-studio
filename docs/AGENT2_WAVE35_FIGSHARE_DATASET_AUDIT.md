# Agent 2 Wave 35: Figshare public face dataset audit

**Date:** 2026-12-28
**Colab job:** `20261228_024905_agent2_wave35_figshare_face_dataset_audit`
**Hardware:** NVIDIA L4, 22.03 GB VRAM
**Outcome:** no eligible paired RGB and registered-scan cohort established; no payload downloaded.

## Method

Queried the Figshare public articles search API with eight terms covering 3D face scans, facial meshes, multiview data, registration, RGB, 4D faces, reconstruction ground truth, and Kinect. The pass found 161 unique article records and fetched detail metadata for the top 30. It recorded titles, descriptions, licenses, file names, and sizes; it did not fetch file URLs or payloads. There were no search or detail API failures. The Colab L4 job exited 0 after 59.24 seconds; script runtime is recorded in the job logs. `payloadDownloads=0`.

## Strongest face-related records

| Figshare record | Metadata evidence | Disposition |
| --- | --- | --- |
| [3D Facial Plastic Surgery Simulation: Based on the Structured Light](https://figshare.com/articles/journal_contribution/3D_Facial_Plastic_Surgery_Simulation_Based_on_the_Structured_Light/27565959) | CC BY 4.0 metadata, but the record has no attached files. Its paper describes a 10-subject structured-light system and multi-angle acquisition. | Paper/metadata lead only; no dataset payload to inspect and no evidence of a released paired cohort. |
| [DAD-3DHeads paper record](https://figshare.com/articles/journal_contribution/DAD-3DHeads_a_large-scale_dense_accurate_and_diverse_dataset_for_3D_head_alignment_from_a_single_image/23491079) | Record contains the paper PDF and carries “Copyright not evaluated”; it is not the dataset distribution. | Exclude as a data source. The benchmark is single-image annotations, and this Figshare item does not provide the data. |
| [3D Facial scan with annotated landmarks](https://figshare.com/articles/figure/3D_Facial_scan_with_annotated_landmarks_/3771972) | CC BY 4.0, but only a figure image is attached. | Figure, not scan cohort. |
| [Fetal face shape model from segmented 3D ultrasound](https://doi.org/10.5522/04/23717376) | CC BY 4.0 record lists mesh/shape-model archives and a patient metadata table. The source paper says ultrasound images are not public for privacy reasons; de-identified segmented meshes are available. | Not eligible: no captured RGB input, fetal cohort and shape-model derivative do not match the adult multiview face benchmark. No files were downloaded. |
| “Face to face: anthropometry-based interactive face shape modeling using model priors” | CC BY 3.0 paper PDF only. | Paper record, not a paired image/scan dataset. |

The remaining inspected records were unrelated biomedical scans, facial genetics/papers, cadaver demonstrations, or isolated figures. Search-result counts are metadata discovery counts; they do not imply 161 datasets.

## Conclusion and limits

Figshare metadata search did not establish a source with eligible identity-disjoint captured RGB views, registered scan truth, and clear compatible rights. No source was staged. The result does not prove that no relevant dataset exists outside the returned top 30 or on another repository. No model was trained or evaluated. **No model improvement was demonstrated.**

## Reproducibility

- Script: `research/agent2_wave35_figshare_face_dataset_audit_l4.py`
- Result: `artifacts/agent2_colab_explorer/agent2_wave35_figshare_face_dataset_audit_result.json`
- API: public Figshare v2 article search and article-detail metadata endpoints.
