# W92 protocol: external uncalibrated five-view angle coverage

## Question

On real synchronized 24-camera face captures, does selecting five views by image-estimated yaw quantiles provide better angular coverage than five random views? This is a capture-selector feasibility test, not a reconstruction accuracy claim.

## Data and unit of analysis

Use only the 13 subject-disjoint RealDenseFace-Ava256 validation identities staged under `data/external_bench/realdenseface_ava256_validation/`. For each registered frame, enumerate available RGBs and match its `frame_id` to the per-subject registration row. Keep each frame only when at least five views decode and produce valid face landmarks. The frame is paired across selectors; statistical resampling is by subject (13 clusters), never by treating the 777 frames as independent subjects.

## Frozen selectors

1. **Yaw quantiles:** run FaceLandmarker on each RGB image. Derive yaw only from 2D face landmarks. Select five distinct camera images nearest to five equally spaced quantiles of detected yaw for that frame, with deterministic tie-breaking from image content hash.
2. **Random control:** draw five distinct detected views without replacement for each of ten fixed seeds per subject/frame.

No camera IDs, intrinsics, extrinsics, registration targets, or subject identity may enter selector decisions. IDs are retained only for frame grouping and evaluation joins. The selector receives exactly five RGB views downstream.

## Primary evaluation-only metric

Use the registered frame head center, root pose, and camera extrinsics only after selection. Transform each camera center into the registered FLAME local face frame (root axis-angle pose); compute its horizontal azimuth in local XZ about the head center. Primary endpoint is the largest circular azimuth gap among the five selected views (smaller is better). Compare yaw-quantile selection with the per-frame mean across ten random draws, then aggregate within subject and use 10,000 paired subject-cluster bootstrap resamples. Report all per-subject coverage distributions, missing-detection counts, and marginal 95% CIs. Calibration is an evaluation-only oracle and is never passed to the selector or reconstruction.

## Gates and claim limits

Require at least 90% of registered frames to retain five valid detected views; report the exact denominator and missingness by subject. If that gate fails, stop before any geometry analysis. This experiment tests angle coverage only. The target is a fitted FLAME registered vertex surface, not a physical scan, and W92 makes no reconstruction error claim. Do not promote a capture policy from this 13-subject rig study; confirm on true handheld phone sweeps and physical-scan benchmarks.

## Execution record

Completed on Colab Pro NVIDIA L4 as job `20261228_204352_agent2_w92_uncalibrated_five_view_selection_feasibility` (exit 0, 372.05 s). The 90% detection gate passed: 776/777 frames (99.87%) had at least five detected views. The complete per-frame result and bootstrap summary are in [`../agent2_colab_explorer/agent2_w92_uncalibrated_five_view_selection_feasibility_result.json`](../agent2_colab_explorer/agent2_w92_uncalibrated_five_view_selection_feasibility_result.json); interpretation and limitations are in [`W92_REPORT.md`](W92_REPORT.md).
