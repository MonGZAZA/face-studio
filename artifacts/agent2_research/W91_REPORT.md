# W91 report: RealDenseFace validation-only ingest

## Execution

Colab Pro NVIDIA L4 job `20261228_201414_agent2_w91_realdenseface_validation_ingest` completed with exit code 0. It downloaded only the 13-subject validation split of the public, ungated RealDenseFace-Ava256 dataset and checked 47 files against the publisher's `checksums.sha256`. The Colab bridge initially omitted six large archives during local collection despite listing them as collected; those exact six files were copied from the bridge mirror, and a second local audit verified all 47 files against their recorded SHA-256 values.

The local cohort occupies 1,191,608,182 bytes (1.1098 GiB) under `data/external_bench/realdenseface_ava256_validation/` on D:. The files are excluded from Git locally to prevent accidental publication. C: was not used for dataset storage.

## Contents and boundaries

The subset contains 13 validation subjects, 18,635 JPG observations over 777 frames, 13 registered FLAME NPZs, frame/image/camera metadata, schema, checksum list, license and third-party notices. Per-frame registrations provide 5,023 `vertices_world` points in millimeters, but they are automatic fitted FLAME surfaces, not physical scans, and the NPZ does not include triangle faces. Do not label an external point metric as physical 5,023-scan RMS. The dataset is CC BY-NC 4.0 and remains non-commercial research material.

One subject archive has 57 frames; another has some frames with fewer than 24 images (minimum 15), still above the five-view requirement. Any W92 manifest must preserve actual per-frame coverage and exclude frames with fewer than five usable, detected views. Camera metadata may be retained for audit but not supplied to the five-view selector.

## Evidence

- Colab ingest result: [`../agent2_colab_explorer/agent2_w91_realdenseface_validation_ingest_result.json`](../agent2_colab_explorer/agent2_w91_realdenseface_validation_ingest_result.json)
- Local data description: [`../../data/external_bench/realdenseface_ava256_validation/README.md`](../../data/external_bench/realdenseface_ava256_validation/README.md)


## Local storage note

The project copy occupies 1.1098 GiB on D:. During bridge collection, C: free space fell from 34.88 to 33.76 GiB, consistent with a Google Drive Desktop cache copy of similar size. The duplicate `collected` folder remains in the bridge job because the automatic file-action review rejected its recursive cleanup; the rejection did not affect the verified D: copy. No further cleanup attempt was made.
