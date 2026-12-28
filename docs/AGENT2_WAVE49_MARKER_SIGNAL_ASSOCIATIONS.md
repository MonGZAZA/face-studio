# Wave 49: Matched marker and input associations

**Status:** exploratory, evaluation-only. Job `20261228_050544_agent2_wave49_marker_signal_retry2` completed on Colab NVIDIA L4. Matched each target scan to an input view using marker ID and excluded missing pairs. Five observable summaries were correlated with per-marker corrected-minus-B0 symmetric Chamfer/IOD. Counts for markers 1–9: 92, 84, 75, 84, 57, 31, 26, 8, 3. Zero retained triangle flips.

Marker 5: normalized IOD Spearman ρ=0.086 (unadjusted p=0.525), absolute yaw ρ=−0.024 (p=0.859), absolute pitch ρ=0.264 (p=0.047), n=57. Marker 1 normalized IOD ρ=−0.336 (p=0.0011), n=92; marker 4 ρ=−0.291 (p=0.0072), n=84. These are exploratory associations among 45 marker-signal combinations; p-values are unadjusted and correlated. Small groups, particularly n=3, are unstable. No cause or transfer to real phone video has been established.

**Correction to Wave 48:** its per-marker table grouped scan positions rather than matching marker IDs, because target ordering varies across subjects. Its marker-specific labels, intervals, and marker-5 interpretation are invalid. The subject-average 90/92 result remains valid because it averages each subject's five scans irrespective of their marker IDs. Wave 49 uses matching IDs but conditions on a selected matching view and is subject to selection bias; its marker means are not replacements for an all-subject marker comparison.

The first retry exposed the marker-order issue; this corrected retry succeeded. 3DWF labels were used only for post-hoc associations, not fitting or threshold tuning. Full JSON: `artifacts/agent2_colab_explorer/agent2_wave49_marker_signal_associations_result.json`.
