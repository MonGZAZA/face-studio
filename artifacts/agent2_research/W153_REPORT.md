# W153 report: quality-weighted submodular five-view selection

## Execution and support

Colab Pro NVIDIA L4 job `20261229_054819_agent2_w153_submodular_yaw_coverage` exited 0 in 393.94 seconds. FaceLandmarker decoded 18,635 RGB files and detected 14,360. The preregistered support gate passed on 776/777 registered frames (99.87%) over 13 validation identities. Every scored frame yielded five distinct RGB selections per policy. RDF-11 and established physical-scan cohorts were not opened.

## Frozen policy

The greedy monotone facility-location objective weighted each detected candidate by its log-Laplacian sharpness rank, mapped from its within-frame 5th–95th percentile range to `[0.5,1.0]`. View similarity was `exp(-abs(yaw_i-yaw_j)/20 degrees)`. The selector used only RGB-derived yaw, face-ROI sharpness, and RGB hashes; camera geometry and fitted FLAME pose were joined only after selection for coverage scoring. Comparators were W92 fixed yaw quantiles, W123 sequential yaw-gap, and ten fixed-seed random selections.

## Results

Primary estimand is facility-location minus W92 quantile in per-subject mean maximum circular camera-azimuth gap at five views; negative favors facility-location.

| Contrast | K=5 mean difference | Paired subject bootstrap 95% CI |
|---|---:|---:|
| Facility-location − W92 quantile | **−4.3665°** | **[−6.1926°, −2.6450°]** |
| Facility-location − W123 sequential gap | **−25.0976°** | **[−27.6697°, −22.9376°]** |
| Facility-location − ten-draw random mean | **−21.9473°** | **[−23.7298°, −20.2211°]** |

Each contrast used 10,000 paired subject-cluster bootstrap resamples over 13 identities. The K=2–4 intervals and all frame-level results are in the collected JSON. Descriptive absolute frame-mean K=5 gaps were 256.83° for facility-location, 261.21° for quantiles, 281.93° for W123, and 278.79° for the random mean. Mean selected quality weights were 0.818, 0.757, 0.749, and 0.752, respectively.

The preregistered primary coverage result is positive on this fixed synchronized camera set. Its 4.37° gain over W92 is modest relative to the remaining 256.83° blind sector. This does not show better reconstructed geometry or real handheld phone capture. The fitted FLAME target is not physical-surface truth.

## Decision

Retain the quality-weighted facility objective as a research selector candidate for a geometry-linked development test. Do not promote it to Face Studio or call it a successful capture policy yet. The next experiment must measure its selected views through an authorized reconstruction path and appropriate geometry endpoint, or continue with another unmet mission item if that path cannot be established. This result closes only one fixed-rig coverage comparison.

## Evidence

- Protocol: [`W153_PROTOCOL.md`](W153_PROTOCOL.md)
- Result and progress: [`agent2_w153_submodular_yaw_coverage_result.json`](../agent2_colab_explorer/agent2_w153_submodular_yaw_coverage_result.json), [`agent2_w153_submodular_yaw_coverage_progress.json`](../agent2_colab_explorer/agent2_w153_submodular_yaw_coverage_progress.json)
- Bridge record: `done.json` records exit code 0 and NVIDIA L4.
- Literature context: QCS-VGGT studies quality plus coverage for scene reconstruction; VIN-NBV warns that maximizing coverage alone is not equivalent to maximizing reconstruction quality. These are cross-domain motivation, not face-specific validation: [QCS-VGGT](https://www.mdpi.com/2079-9292/15/23/5727), [VIN-NBV](https://arxiv.org/abs/2505.06219).
