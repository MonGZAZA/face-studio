# Agent 2 Waves 30–31: Public 3D Face Dataset Access Audit

**Date:** 2026-12-28
**Branch:** `research/accuracy-noncommercial`
**Goal status:** active; no qualifying new source found
**GPU protocol:** Colab Pro NVIDIA L4, invoked only through `research/colab_bridge.py`

## Scope and decision rule

Look for an additional source suitable for independent Face Studio evaluation: face/head RGB views paired with registered 3D ground truth, enough synchronized views for a five-view protocol, traceable source terms compatible with this research, and usable subject separation. Metadata or a republished archive alone does not establish these properties. Gated datasets were not downloaded, and no payload was downloaded in either wave. Texas 3DFRD remained excluded. No source was staged and no model was trained.

## Wave 30 — Hugging Face public metadata refresh

Script: `research/agent2_wave30_hf_dataset_refresh_l4.py`
Result: `artifacts/agent2_colab_explorer/agent2_wave30_hf_dataset_refresh_result.json`
Colab job: `20261228_021425_agent2_wave30_hf_dataset_refresh`

The L4 job queried 24 terms, discovered and inspected 21 public repository metadata records, downloaded zero payloads, skipped one gated repository, and reported no API failures. It found zero qualifying candidates.

Notable near-misses:

- `MahdiGhafourian/rendered_mini_FaceScape_db` exposed a 694,085,159-byte ZIP and an HF MIT tag, but no inspectable image/geometry file inventory or README proof of rights and synchronized views. The official FaceScape terms require a signed license request, restrict use to internal non-commercial research/evaluation/testing, and restrict publication of portraits and rendered models except the publishable list. The repack was therefore not accepted as an independently licensed source.
- `deyang2000/render_meshfleet` exposed a 1.57 GB archive, but it is a vehicle mesh dataset and out of scope.
- `SiddharthMaramreddy/aahq-face-landmarks-full-mesh` had a large Parquet artifact and no explicit license; the repository metadata did not establish separate RGB and registered 3D data or a usable schema. Not accepted.
- `AxonData/3d_cloth_face_mask_spoofing_dataset` contains face-mask attack videos under CC BY-NC-4.0, but has no ground-truth 3D face geometry. Not suitable for this task.
- `t-martyniuk/DAD-3DHeadsDataset` was gated; no access attempt or download was made.

## Wave 31 — Extended public Hugging Face search

Script: `research/agent2_wave31_hf_extended_access_audit_l4.py`
Result: `artifacts/agent2_colab_explorer/agent2_wave31_hf_extended_access_audit_result.json`
Colab job: `20261228_022121_agent2_wave31_hf_extended_access_audit`

The L4 job ran 32 targeted searches covering FaceHD-100, Uniss-MDF, FaMoS/TEMPEH, REALY/HeadSpace/LYHM, mobile 3D face capture, registered meshes, and previously searched face datasets. Four repositories matched the public HF API queries; all four metadata records were inspected. There were zero candidate repositories, zero gated or failed lookups, zero query errors, and zero payload downloads. The four matches were unrelated Brazilian celebrity training archives, MeshFleet, a FaceScape repack archive, and a 3D cloth-mask video dataset.

The public-source checks explain why several scientifically relevant datasets were not staged:

- **REALY:** offers aligned scans and rendered multi-view images, but its official repository says the benchmark is now merged with HeadSpace and requires signing the provider agreement before download. It is skipped under the no-gated-access rule.
- **FaMoS:** its official TEMPEH page describes 95 subjects and about 600,000 registered FLAME-topology meshes, but requires registration and agreement to the license before download. It is skipped.
- **FaceHD-100:** the CVPR paper describes 2,000 meshes and multi-view images from 100 subjects. The project homepage currently labels the dataset “Coming soon,” so there is no accessible payload to audit or stage.
- **Uniss-MDF:** the public project README describes synchronized mobile 2D/3D data and about 80,000 samples from over 100 subjects, but the repository provides no dataset payload or license/access instructions. The source is not treated as open merely because its descriptive code repository is public.
- **FaceScape:** the current official page lists 16,940 downloadable expression models, but access requires sending a completed license agreement. Its non-commercial and portrait publication restrictions also make it unsuitable for a freely redistributed repack. No request was made.

## Reproducibility and outcome

Before the Wave 31 submission, `colab_bridge.py status` reported an existing bridge folder, recent worker heartbeat, NVIDIA L4 with 22.03 GB VRAM, idle status, and empty queue. The required smoke test passed: CUDA available, BF16 4096×4096 measured 74.1 TFLOPS, and all three pre-staged `.npz` caches were present. Wave 31 ran unbuffered on that L4 and exited 0 in 24.01 seconds total (13.84 seconds measured script runtime). Its result JSON was collected back to the repository.

No datasets were downloaded, no evaluation metrics were generated, and no model improvement is claimed. This is a source-discovery result, not evidence for or against model accuracy. Existing Agent 1 reconstruction/model source was not changed. The main unresolved experimental gap is an independently accessible, permission-compatible source pairing suitable RGB views with registered 3D ground truth. Continue with official/provider and alternate-registry metadata searches; if a candidate requires access approval or a license not already available, skip it and continue.

## Primary references checked

- [Official FaceScape project and current access terms](https://nju-3dv.github.io/projects/FaceScape/)
- [Official REALY repository data preparation and access agreement instructions](https://github.com/czh-98/REALY/blob/master/README.md)
- [Official TEMPEH/FaMoS dataset page](https://tempeh.is.tuebingen.mpg.de/index.html)
- [FaceHD-100 project page](https://younglbw.github.io/HRN-homepage/)
- [CVPR 2023 HRN paper describing FaceHD-100](https://openaccess.thecvf.com/content/CVPR2023/papers/Lei_A_Hierarchical_Representation_Network_for_Accurate_and_Detailed_Face_Reconstruction_From_In-the-Wild_Images_CVPR_2023_paper.pdf)
- [Uniss-MDF public project repository](https://github.com/CVLab-Uniss/Uniss-MDF)
