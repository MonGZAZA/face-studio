---
name: face-studio-3d-metrology
description: Research and audit Face Studio 3D face reconstruction, facial proportions, and true-surface accuracy using traceable public literature and authorized scan datasets. Use for 3D metrology, dataset discovery, paper review, benchmark design, or reconstruction ablations.
---

# Face Studio 3D metrology

Read the project `AGENTS.md`, relevant model code, data manifests, and prior benchmark reports before designing a comparison. Use the Hugging Face, paper-search, EDA, and statistical-analysis skills when installed and relevant.

For Agent 2 research, treat `src/**`, `public/models/**`, `research/colab_bridge.py`, and `research/cgf_net.py` as read-only. Put new code in `scripts/agent2_research/`, campaign state/results/checkpoints in `artifacts/agent2_research/`, and approved external benchmark data in `data/external_bench/`. Prefix all jobs and artifacts `agent2_`. Keep the work on the requested noncommercial research branch and do not merge or publish a production change as part of research.

## Discover evidence and data

- Search arXiv and primary sources for methods and benchmark protocols. Record title, authors, date/version, venue or preprint status, DOI/arXiv id, and a direct source link. Separate a paper's reported claim from what this project verifies.
- For Hugging Face or other public 3D face data, inspect the dataset card, license, access conditions, subject/scan counts, modalities, annotation meaning, identity overlap risk, and download size before using it. A public listing is not proof that redistribution or model training is permitted.
- Do not fetch gated data, bypass access controls, or move user captures to external services. Preserve source files and record checksums and provenance for approved data.
- Resolve project labels such as RDF-11 or RDF-232 from their manifests; never infer cohort size, subject count, or meaning from a short label.
- Follow the campaign's declared input contract: exactly five uncalibrated RGB views, with no camera extrinsics, camera IDs, or depth input. Keep RDF-232 subject-disjoint GroupKFold development folds separate from locked RDF-11 validation and the external cohorts. Never use Texas 3DFRD.

## Design a fair 3D comparison

- Define the target quantity and coordinate system before scoring. Keep units, scale, orientation, masks, correspondence, and registration rules explicit. Registration must use only allowed reference regions and must not align away the region being evaluated.
- Compare the unmodified Face Studio baseline against one clearly specified change at a time. Keep preprocessing, subjects, scans, alignment, and scoring identical across arms. Include a reference or oracle only when its provenance and role are stated.
- Split by subject, not image or scan. Fit normalization, calibration, thresholds, and model choices only on training/validation subjects. Freeze them before the final held-out evaluation.
- Report facial ratio error and true-surface metrics separately. State the metric formula, normalization (including the definition of IWD when used), direction of improvement, and any excluded or invalid scans. Do not treat a dense mesh or a visually plausible render as ground truth.
- Compute paired per-subject differences. Report sample counts, central estimates, uncertainty intervals, and failures; bootstrap subjects rather than correlated views. Avoid significance or improvement claims when intervals and protocol do not support them.
- Run explicit shuffled/null falsification controls. Assert and report triangle-flip counts; any nonzero count fails the geometry gate. Keep `refRatio`, `baryRef`, `tgtRatio`, and continuous 5,023-vertex surface RMS as separate outcomes when the referenced benchmark artifacts define them. Use 10,000-resample paired subject bootstrap intervals for the declared primary comparisons, and record the random seed.

## Keep conclusions bounded

Provide a compact table of baseline, candidate, paired change, uncertainty, and evaluated cohort. Record exact artifact paths and commands. Distinguish exploratory diagnostics from preregistered/confirmatory outcomes, and research-only candidates from shipped production behavior. Describe data limitations, domain shifts, and the next experiment that would most reduce uncertainty.

For any training or evaluation requiring high-performance GPU compute, use the project's Colab L4 bridge according to `AGENTS.md`; do not substitute a local GPU run.
