# W161 protocol — UVFaceFusion full RDF-232 development surface diagnostic

## Question

Can the official UVFaceFusion 16-view checkpoint, used without retraining on exactly five uncalibrated RGB photos per subject, produce complete fixed-topology meshes for all RDF-232 development identities, and what is their scan-surface discrepancy after a frozen similarity registration?

## Frozen inference

- Include every subject in the W156 RDF-232 development manifest (expected 232). Use its exact five selected RGB view IDs; preserve subject and view hashes in the run manifest. The first-ten compatibility pilot is not used to select this cohort.
- Run pinned UVFaceFusion `f2b55d6f85393fe9a562fba89418c93b4dce9f5b`, Pixel3DMM `fcd1fa973c7715b02a8948dfc679dff53cf85924`, and Facer `ddd35c76ff840174b8a5403ad1c1255e37b8782b`, with all three frozen checkpoints verified by bytes and SHA-256. Use the released fusion checkpoint without retraining or tuning.
- Input only the five source RGB images. No camera IDs, camera extrinsics, depth, landmarks, scan vertices, or scan-derived features enter inference. Store images, maps, models, and meshes on Colab; collect only compact manifests and metrics.
- Run sequentially with one subject per inference batch. Require 232/232 outputs, finite vertices, valid triangle indices, and the same vertex/face counts as W160's fixed topology (6,986 vertices, 13,632 faces). If any subject fails, report coverage and do not silently replace subjects.

## Frozen scan diagnostic

- Use only `tr_verts`, `tr_sids`, and `faces` from `artifacts/v9_campaign/rdf_5023_scan_cache.npz`. Assert the 232 inference identities match the train split. Do not read `va_verts`/`va_sids`, RDF-11, or external cohorts.
- Register each predicted point set to its corresponding scan by the established dense-surface diagnostic: center both clouds; isotropically scale the prediction to match target RMS radius; then run one-start, 30-iteration trimmed rigid point-to-point ICP, retaining the nearest 90% pairs at each iteration. Enforce a proper rotation (no reflection). Stop when the change in trimmed mean distance is under `1e-8` in cache units. No scan-based model or threshold tuning.
- After registration, use libigl point-to-triangle distances in both directions: all predicted mesh vertices to scan triangles and all scan vertices to predicted triangles. Report directional means, symmetric mean (average directions), symmetric RMS, and pooled p95. Convert cache units to mm using the repository's established factor of 10. Report the fitted initial scale and ICP iteration count for audit.
- Give subject-level values and a 10,000-resample subject bootstrap 95% CI for each cohort mean (fixed seed `20261229`). This is a development-set diagnostic after per-subject ICP, not a held-out generalization estimate. No model comparison or promotion claim is made in W161.

## Decision boundary

W160 passed technical feasibility: 10/10 exact five-view subjects emitted finite meshes with common topology on L4. W161 tests full development coverage and measures a registered dense-surface discrepancy. The result does not establish improvement over Face Studio's existing model, performance on RDF-11 or external cohorts, or deployability. A model comparison requires a separately frozen baseline and identical surface-distance/registration implementation.
