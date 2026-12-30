# W90 report: external RGB and registered-surface dataset scout

## Candidate

[RealDenseFace-Ava256](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256) is publicly visible, ungated, and licensed CC BY-NC 4.0. Its validation split contains 13 subjects and 18,635 RGB observations. The dataset card documents 667×1024 JPGs, camera metadata, per-frame registrations, and registered mesh vertices; it warns that registration and segmentation are generated automatically and can contain errors. The split is subject-disjoint from its 243-subject train split. [Dataset card](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256)

One Colab L4 probe downloaded a single validation subject and inspected its archive: 60 frame directories, 24 JPG views per frame at 667×1024, and a 5,023-vertex `vertices_world` array for each registered frame. Probe binaries were deleted after inspection. The validation-subset image archives and registrations were HEAD-sized at 1,147,987,823 bytes (about 1.069 GiB), before small metadata files, so 17 GB is enough for this validation-only slice.

## Limits

The target is a fitted FLAME registration, not an independent physical scan. The registration NPZ contains vertices but no face topology; use it as a registered vertex/shape proxy unless a separately licensed FLAME topology is available. Do not report its errors as 5,023-vertex physical scan RMS. Camera calibration is available in metadata but must not enter the five-view reconstruction input. The CC BY-NC license keeps the data in non-commercial research use; raw portraits and identifiable outputs must not be published.

## Decision

Proceed with the validation-only 13-subject slice, subject-disjoint from training, and preserve all 24 camera images per frame so image-only selectors can be studied. No train split is needed. W91 staged the exact subset and verified its publisher checksums.

## Other candidates checked

- [FaceScape](https://nju-3dv.github.io/projects/FaceScape/) has multi-view RGB, camera metadata and reconstructed shapes, but access requires a license request, and the provider restricts applications to researchers/faculty at universities or research institutes. It is not an immediately ungated alternative.
- [Multiface](https://github.com/facebookresearch/multiface) has 13 identities, multi-view images and tracked meshes under CC BY-NC 4.0, but its full dataset is 65 TB and even its mini-dataset is 16.2 GB. RealDenseFace's validation slice is a much smaller fit for the current disk budget.
- [RealX3D](https://huggingface.co/datasets/ToferFish/RealX3D) has real images and laser-scan-derived depth/geometry, but it is a general object-scene benchmark rather than a facial capture cohort.
