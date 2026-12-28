**Correction (Wave 49):** Wave 48 marker-specific labels and intervals grouped positions despite varying marker IDs and are invalid. Its subject-average 90/92 result remains valid. See `docs/AGENT2_WAVE49_MARKER_SIGNAL_ASSOCIATIONS.md`.

# Wave 48: Per-marker 3DWF correction effect

**Result:** the fixed-five perspective correction improved the aggregate auxiliary surface metric across almost all subjects and at every marker. **Job:** `20261228_035050_agent2_wave48_3dwf_marker_effect` (exit 0), Colab NVIDIA L4, 22.03 GB. This is evaluation-only; there was no fitting, threshold tuning or model selection on 3DWF.

## Subject-level effect

Across 92 identities, the corrected mesh changed subject-averaged symmetric Chamfer by −0.3550 pp IOD [−0.3946,−0.3157] versus B0 (10,000 paired subject bootstrap). Correction improved 90 subjects and worsened 2. Subject-level delta p10/median/p90 were −0.597/−0.359/−0.085 pp. The aggregate result is therefore not driven by one or two subjects, although per-subject benefit varies.

## Marker-level paired effects

Marker 1: -0.437 pp IOD [-0.487, -0.386], 88 improved / 4 worsened subjects.
Marker 2: -0.434 pp IOD [-0.491, -0.375], 81 improved / 11 worsened subjects.
Marker 3: -0.466 pp IOD [-0.521, -0.412], 89 improved / 3 worsened subjects.
Marker 4: -0.290 pp IOD [-0.346, -0.233], 78 improved / 14 worsened subjects.
Marker 5: -0.148 pp IOD [-0.213, -0.082], 57 improved / 35 worsened subjects.

Surface-to-cloud and cloud-to-surface components both improved at each marker. The weakest benefit was marker 5, with 57 improved and 35 worsened subjects; markers 1–4 had stronger mean gains. All marker-level paired 95% CIs remained below zero. The marker ordering is descriptive and does not imply a clinical or phone-capture interpretation.

Zero retained triangle flips. Metric is the 3DWF auxiliary symmetric Chamfer normalized by source eye-anchor distance, with five source-provided registered marker clouds. It is not exact 5,023-vertex scan distance or clinical validation. Full per-marker/per-subject summaries are in `artifacts/agent2_colab_explorer/agent2_wave48_3dwf_marker_effect_result.json`; script: `research/agent2_wave48_3dwf_marker_effect_l4.py`.

## Next question

Wave 49 will test whether the weaker marker-5 response is associated with observable input pose/scale or landmark-quality summaries, using only post-hoc correlation on this evaluation cohort. It will not fit a correction or threshold on 3DWF. The aim is to identify a follow-up signal to test on RDF subject folds.
