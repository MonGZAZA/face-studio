# W92 report: external five-view angle-coverage feasibility

## Result

The prespecified 90% input-support gate passed. Across the 13 RealDenseFace-Ava256 validation identities, 776 of 777 registered frames (99.87%) had at least five RGB views with detected face landmarks. MediaPipe processed all 18,635 RGB images; 14,360 produced valid face landmarks. One registered frame did not meet the five-view gate.

The image-only selector chose five distinct views nearest the 5th, 27.5th, 50th, 72.5th and 95th percentiles of a 2D-landmark yaw estimate. Calibration and registration were joined only after selection to compute the largest circular camera-azimuth gap in the registered FLAME local XZ plane. The control averaged ten fixed-seed, without-replacement random five-view draws for every valid frame.

| Endpoint | Yaw quantiles | Ten-draw random mean | Paired difference (yaw − random) |
|---|---:|---:|---:|
| Largest circular azimuth gap, frame-average across 776 frames | 261.21° | 278.66° | −17.44° subject-weighted |

The paired subject-cluster bootstrap (13 subjects, 10,000 resamples) gave a 95% CI of [−19.14°, −15.82°]. The per-frame difference favored yaw on 714/776 frames. Each of the 13 subject-level mean differences favored yaw; per-subject results are preserved in the machine-readable result.

## Interpretation and limits

Yaw quantiles improved this angular-coverage endpoint relative to random selection on this synchronized fixed-camera rig. Absolute coverage remained poor: the yaw-selected sets left a 261.21° mean largest uncovered azimuth gap. This is a substantial blind sector, so the result does not establish a good five-view capture, a better reconstructed face, improved physical-surface accuracy, or performance on handheld phone capture.

The selector used only detected image landmarks and image-content hashes for deterministic ties. Camera IDs and calibration were used only for the post-selection evaluation. The registered target is an automatically fitted FLAME surface, not an independently measured physical scan. W83/W84’s separate synthetic fixed-photo geometry tests favored random selection over yaw selection; W92 does not overturn that result because it measured camera-angle coverage only on an external synchronized rig.

No production code was changed and no capture policy is promoted. A meaningful next experiment must connect selected RGB views to the actual Face Studio inference path and measure reconstruction against an appropriate independent surface reference; the current dataset’s FLAME fits are insufficient to claim physical-scan accuracy. Handheld capture and a true-surface benchmark remain necessary for product conclusions.

## Reproducibility

- Colab Pro NVIDIA L4 job: `20261228_204352_agent2_w92_uncalibrated_five_view_selection_feasibility` (exit 0; runtime 372.05 s; 22.03 GiB reported VRAM).
- Protocol: [`W92_PROTOCOL.md`](W92_PROTOCOL.md).
- Full frame, subject, and bootstrap evidence: [`../agent2_colab_explorer/agent2_w92_uncalibrated_five_view_selection_feasibility_result.json`](../agent2_colab_explorer/agent2_w92_uncalibrated_five_view_selection_feasibility_result.json).
- Progress gate: [`../agent2_colab_explorer/agent2_w92_uncalibrated_five_view_selection_feasibility_progress.json`](../agent2_colab_explorer/agent2_w92_uncalibrated_five_view_selection_feasibility_progress.json).
- Dataset provenance and restrictions: [`../../data/external_bench/realdenseface_ava256_validation/README.md`](../../data/external_bench/realdenseface_ava256_validation/README.md).
