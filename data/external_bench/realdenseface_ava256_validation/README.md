# RealDenseFace-Ava256 validation subset

- Source: [Hugging Face dataset card](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256), derived from [Ava-256](https://github.com/facebookresearch/ava-256).
- Split: validation only, 13 held-out subjects. No training subjects were staged.
- Contents: 13 subject image archives, per-subject registered FLAME NPZs, frame/image/camera metadata, schema, license, notices, and the publisher checksum list. 18,635 RGB observations across 777 frames; 24 camera views per full frame, with some incomplete frames in one subject archive.
- Verification: 47 files; 1,191,608,182 bytes; all files match the publisher SHA-256 list (the checksum file itself is recorded by hash in the ingest report).
- License: CC BY-NC 4.0. Research/non-commercial use only. Do not publish raw portraits, crops, or derived identifiable renderings. Retain the bundled `LICENSE` and `THIRD_PARTY_NOTICES.md`.
- Ground truth boundary: `vertices_world` is a registered fitted FLAME surface in millimeters (5,023 vertices per frame), not an independent physical scan. The NPZ does not include triangle faces; exact mesh-surface metrics may require a separately licensed FLAME topology/model. Do not label point-cloud comparisons as scan RMS.
- Input boundary: camera calibration metadata is retained for provenance and evaluation audits only. Any Face Studio selector evaluated here must choose exactly five RGB views without feeding camera IDs, intrinsics, or extrinsics to the reconstruction.

The dataset is locally excluded from Git to prevent accidental publication or a large repository commit.
