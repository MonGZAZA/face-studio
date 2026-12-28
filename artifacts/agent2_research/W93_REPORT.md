# W93 report: selector-to-production reconstruction feasibility

## Question

Can the Face Studio production reconstruction path consume the five selected RGB views and be evaluated on the staged RealDenseFace validation set under the required continuous 5,023-vertex surface metric?

## Findings

The source audit confirms that Face Studio's reconstruction interfaces accept landmarked RGB views and the CGF production bridge explicitly selects five pose-diverse observations for its refinement. However, the Colab worker's pre-existing project tree is not a byte-identical copy of this Agent 2 checkout:

| Asset | Local checkout | Colab workspace | Match |
|---|---|---|---|
| `src/reconstruct/fusion.ts` | present | present | SHA-256 matches |
| `src/data/canonicalFace.ts` | present | present | SHA-256 differs |
| `src/reconstruct/cgfProduction.ts` | present | absent | no |
| `src/research/cgfNetProd.ts` | present | absent | no |
| `public/models/cgf-net-v11.2.bin` | present | absent | no |

The worker does have Node v22.23.5, npm, Vite, and the project package file. This verifies a JavaScript runtime exists, but not that it can reproduce the exact current production model from the existing remote workspace.

The RealDenseFace validation NPZ supplies per-frame `vertices_world` fitted FLAME points, but no triangle faces. Its bundled third-party notice explicitly says the standard FLAME model, topology, and related assets are not included and remain subject to a separate model license. No authorized topology asset was found in this checkout's research/data artifact paths during this audit.

## Decision

No reconstruction was run. No 468-to-5,023 nearest-vertex or other point-cloud result is reported as continuous-surface RMS. W93 therefore produces no geometry result, no triangle-flip result, and no production promotion decision.

To reopen this benchmark, two inputs are needed: (1) a controlled way to stage and execute the exact read-only Face Studio source and v11.2 weights on Colab, and (2) an independently authorized FLAME topology or a public validation benchmark that includes usable surface triangles. The research campaign can continue on separate questions that do not depend on those inputs.

## Evidence

- L4 runtime probe: [`../agent2_colab_explorer/agent2_w93_runtime_probe.json`](../agent2_colab_explorer/agent2_w93_runtime_probe.json).
- Colab source inventory: [`../agent2_colab_explorer/agent2_w93_production_source_hashes.json`](../agent2_colab_explorer/agent2_w93_production_source_hashes.json).
- Dataset rights and topology notice: [`../../data/external_bench/realdenseface_ava256_validation/THIRD_PARTY_NOTICES.md`](../../data/external_bench/realdenseface_ava256_validation/THIRD_PARTY_NOTICES.md).
- W92 coverage-only result: [`W92_REPORT.md`](W92_REPORT.md).
