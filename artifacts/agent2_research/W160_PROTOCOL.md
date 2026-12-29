# W160 protocol — UVFaceFusion five-view compatibility pilot

## Question

Can the publicly released UVFaceFusion inference stack, with its released checkpoint and no retraining, accept exactly five distinct RGB images selected under the existing image-only W156 policy and emit a finite fixed-topology face mesh on the Colab Pro L4?

## Frozen pilot

- Use the exact five W156-selected source view IDs. Pilot subjects are the first ten numerically sorted RDF-232 subject IDs present in both the W156 selection and the staged RGB manifest. The subset is fixed before inference; no scan outcomes are used for selection.
- Use only source RGB images. UVFaceFusion's published preprocessing generates VGGT point maps and Pixel3DMM UV maps and face masks. Do not provide camera IDs, extrinsics, depth sensors, or scan-derived inputs. Use the released fusion checkpoint as-is; do not retrain, fine-tune, tune thresholds, or modify the network architecture.
- Record official repo commit, checkpoint source and SHA-256, upstream license evidence, installed package versions, input view count, output mesh shape/finiteness, retained face topology, inference time, peak VRAM, and per-subject failures. Save only a compact JSON to the local worktree; model weights, per-view maps, and meshes remain on Colab.
- Check target-cache and baseline availability as an asset-only audit. Do not compute or report scan metrics in this pilot.

## Decision rule

Proceed to a separately frozen full 232-subject scan evaluation only if all ten subjects complete with exactly five unique source photos, the output has the documented common topology and finite coordinates, the authorized checkpoint is available with a verifiable digest, and the L4 run fits within available memory. A failure closes this exact frozen-checkpoint five-view path; it does not authorize ad-hoc view padding, retraining, or checkpoint substitution in W160.

## Scope boundary

Feasibility only. No accuracy, robustness, baseline-ranking, promotion, or production claim; no RDF-11 or external-cohort access. The five-view use of a model principally reported at 16 views is an out-of-configuration transfer test, and results must be described accordingly. See [`LITERATURE_SCOUT_W160_2026-12-29.md`](LITERATURE_SCOUT_W160_2026-12-29.md).
