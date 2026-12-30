# W62 — Public 3D face/head dataset and literature scout

**Date:** 2026-12-28  
**Status:** metadata review completed locally; no archives, models, or papers downloaded. The planned Colab metadata job could not be queued because the Drive bridge write failed with `OSError: [Errno 28] No space left on device`. A subsequent bridge status read failed with the same error while reading the worker heartbeat. The last local disk check showed less than 0.5 GB free on both `C:` and `G:`; no existing bridge files were removed.

## Method

- Queried the public Hugging Face dataset API for eight terms: `3d face`, `face scan`, `3d head`, `FLAME face`, `multiview face`, `FaceScape`, `RealDenseFace`, and `Ava256`.
- Queried the arXiv Atom API for three reconstruction phrases and retained records published in 2024–2026.
- Collected repository metadata, `gated`/`private` status, card license, timestamps, tags, and file names only. No file bytes were fetched.
- Results are in [`agent2_w62_scout_result.json`](agent2_w62_scout_result.json). Keyword search found 16 HF listings, 14 marked non-private and ungated by the API; that count does not mean 14 are licensed or compatible. It returned 65 arXiv records with no API errors.
- The Colab worker had previously passed `status` and the one-per-session smoke test on NVIDIA L4 (22.03 GB VRAM). The failed W62 submit did not queue a job. Recheck worker status only after restoring free space on both local `C:` and the Drive bridge volume.

## Best candidate: Ava-256 / RealDenseFace

The author-associated `LinzhouLi/RealDenseFace-Ava256` and `myned-ai/Ava256-FLAME-GNM` repositories are public and ungated according to the live Hub API. Both identify the license as CC BY-NC 4.0. The RealDenseFace card describes 256 subjects, 15,345 frames, and 367,983 RGB images, with registered FLAME vertices, camera metadata, and a 23.1 GB total repository. The Ava256-FLAME-GNM card lists 7.64 GB and 17,821-vertex world-coordinate meshes; it depends on separately licensed FLAME and GNM model topology files.

**Research fit:** usable candidate for isolated noncommercial training or representation experiments after a rights and provenance review. Five RGB views can be selected while withholding camera IDs and calibration from the model input. The published registrations are fitted FLAME/GNM outputs, not an independent physical scan reference. They cannot stand in for the project's registered 5,023-vertex scan-surface truth or validate a claimed physical-surface gain. The RealDenseFace card also says its automatic registrations can contain errors; the GNM card documents inherited registration errors and large neck error in turned poses. These caveats must remain attached to any derived result.

**Storage constraint:** the 7.64 GB derivative and 23.1 GB source exceed the current bridge's available space. Do not download until the Drive bridge has capacity. Any experiment using CC BY-NC data must remain research-only and must not flow into production weights or assets.

## Rejected or limited candidates

- `t-martyniuk/DAD-3DHeadsDataset` is marked `gated=manual`; skip it without requesting or bypassing access. This matches the prior access audit.
- FaceScape has strong multi-view geometry, but its official page requires a signed license agreement and email request. It restricts use to internal noncommercial research and limits which samples may appear in publications. It is not an ungated Hub substitute, and no request was sent.
- `WestonBond/3D-FaceShell` and `pablovela5620/facescans` have no clear license in the Hub card metadata; exclude them until rights are clarified.
- `tfnn/thispersondoesnotexist_to_triposr_6748_3D_Heads` is listed as CC0 but is generated/synthetic. Treat as a possible synthetic robustness source only after provenance and mesh quality review, not as measured face ground truth.
- Face-depth and face-preference search hits are not compatible surface-reference cohorts based on their names/card metadata alone. Anti-spoofing masks and resin-mask listings are different tasks.

## Recent papers worth tracking

- **RealDenseFace (arXiv:2608.09238, Aug 2026):** dense UV correspondence and relative-depth priors with a tailored Gauss–Newton fitter; the paper reports 80+ FPS online tracking. It is monocular and its dataset target is FLAME registration, so it is a prior/teacher lead rather than a direct five-view uncalibrated true-surface benchmark.
- **SHELLS (arXiv:2605.31283, May 2026):** hierarchical coarse-guided surface sampling for dense multi-view head meshes, with synthetic-only training claimed by the authors. The paper reports lower memory use and faster inference than volumetric baselines. Its camera/projection assumptions and topology/output compatibility need review before adapting it to Face Studio.
- **Skullptor (arXiv:2602.21100, CVPR 2026):** cross-view surface-normal prediction followed by inverse-rendering refinement. Its project page specifies light-stage images and known camera poses; the open-source repository says the purpose-trained model was trained on private data and cannot be redistributed. Direct use therefore violates the current uncalibrated input contract and does not provide transferable pretrained weights.
- **High-Quality 3D Head Reconstruction from Any Single Portrait Image (arXiv:2503.08516, Mar 2025):** reports a digital-human corpus of 227 sequences, 96 viewpoints, and 21,792 frames. The paper describes generated multi-view portrait data; this scout found no evidence that it provides an ungated, licensed physical scan benchmark.

## Decision and next step

No new ungated dataset found in this pass meets all of: five-view RGB input suitability, clear rights, subject-disjoint provenance, and independent physical scan truth compatible with the project's surface metric. Ava-256 is the strongest *training* candidate, not a true-surface evaluation cohort. Keep the existing RDF/AST/3dMDLab/Multiface/Pan Shot protocols for current comparisons. Revisit Ava-256 only after bridge storage is restored and research-only license isolation is confirmed; continue searching for a genuinely open scan-reference cohort before adding an external surface leaderboard row. The campaign is paused because both the local system volume and Drive bridge volume had under 0.5 GB free; user cleanup or specific authorization to archive/delete identified old bridge results is needed before continuing.

## Follow-up literature and dataset leads (2026-12-28)

After the first metadata pass, a fresh public-source search surfaced two candidates relevant to future waves. These were reviewed from their public cards only; neither was downloaded or added to the benchmark.

- **HumanStereo** ([dataset card](https://huggingface.co/datasets/asergiu/HumanStereo)): 128 synthetic identities, an identity-disjoint train/validation/test split, stereo RGB, metric depth, normal maps, masks, and calibration metadata; the full release is about 1.2 TB and its small preview is listed as under 4 GB. It is CC BY-NC 4.0 and generated from commercially licensed RenderPeople scans. This is a plausible research-only synthetic teacher/pretraining source, not real-capture surface truth. Each session is a stereo pair; it does not directly provide the campaign's five-view uncalibrated input or an independent registered 5,023-vertex scan target. Any future fit must construct exactly five RGB inputs while withholding calibration and must keep its synthetic/NC provenance explicit.
- **Multi4D / FaceSnap** ([dataset card](https://huggingface.co/datasets/Ubisoft/ubisoft-laforge-multi4D)): 8,004 per-frame meshes from six Multiface subjects, reconstructed from 28–36 cameras per subject, about 44 GB total. The card states a research-only copyleft license and says the meshes derive from Multiface, which has separate terms. It is therefore neither an independent identity cohort from the existing Multiface benchmark nor an ungated unrestricted dataset. Its calibrated dense-view sequence is useful only for a separately labeled research diagnostic after the inherited license is reviewed; it cannot be added as independent external evidence.
- **MOCHI** ([arXiv:2605.01450](https://arxiv.org/abs/2605.01450)): registration-free dense-correspondence training from raw scans with calibrated multi-view images, pointmap and surface-normal losses, plus test-time optimization. Its stated camera calibration and multi-view setup do not meet Face Studio's uncalibrated five-RGB input contract as-is. It is a method lead for topology/normal-loss ideas, not evidence of expected gains on this project.
- **Scale-encoded multi-view normal integration** ([arXiv:2603.20337](https://arxiv.org/abs/2603.20337)): explicitly models pixel footprint across camera distances to address cross-view normal inconsistency. The paper targets known multiview normal observations; transfer to Face Studio would first need an uncalibrated-view ablation and a clear path from predicted normals to the existing topology without flips.

### W63 L4 metadata result

The Colab L4 Hub metadata audit measured `asergiu/HumanStereo` at **1,195,720,483,897 bytes (~1,113.6 GiB)** and `asergiu/HumanStereoPreview` at **4,080,972,154 bytes (~3.80 GiB)**. Both API records were public, ungated, and CC BY-NC 4.0. The preview Dataset Viewer exposes 2,876 index rows in a ~0.38 MB parquet representation, but does not expose original-file size; the full dataset's viewer split/size endpoints returned HTTP 501. The API metadata file inventory reported 17,261 preview files, with per-file sizes. No preview, shard, image, model, or paper bytes were downloaded. The 3.80 GiB preview fits the 17.17 GiB C: and 16.31 GiB bridge free-space readings at audit time, but it is not staged until subject/session labels and target alignment are audited. Multi4D Hub detail returned HTTP 401 in the same job; its public card was separately reviewed.

A second metadata-only L4 query grouped files by subject and session: **103 subjects**, **1,438 sessions**, 5–23 sessions per subject (median 14). Every inventory session has paired RGB, metric depth, normals, masks, and calibration. All 103 subjects have at least three complete RGB pairs. There are **no mesh files** in the preview. It can supply five RGB samples per subject, but not a common registered surface target. Its label semantics therefore support a possible depth/normal auxiliary teacher study, not external surface-score validation.

### Next bounded wave proposal: HumanStereo feasibility audit

Next, use the public Hub file inventory and a small metadata-only inspection to count subjects, sessions, and label types. If that is insufficient, stage only the 3.80 GiB preview on Colab, not on Windows, and inspect its labels. The audit fails for benchmark use if it cannot produce identity-disjoint five-view inputs and an explicitly valid geometry target. Even if feasible, it remains a synthetic, research-only training/teacher candidate; it cannot replace RDF-232/RDF-11 or count as real physical-surface validation. The bridge currently has enough space for the preview, but no preview bytes have been staged.
