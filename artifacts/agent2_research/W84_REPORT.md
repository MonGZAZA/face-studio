# W84 — Five-seed random distinct-source selector sensitivity

## Decision

The one-draw W83 result was not a lucky random seed: all five prespecified random draws had lower mean exact-surface scan RMS than the yaw-quantile selector, and yaw minus the per-subject mean of the five random draws was +0.1670 mm (95% CI [+0.0308,+0.3036]). This supports rejecting the tested yaw-quantile selector on this synthetic RDF-232 replay. It does not establish that random selection is the best general or real-capture policy; all five draws share the same fixed-photo dataset, and no locked or external cohort was evaluated.

## Execution and evidence handling

- Colab Pro NVIDIA L4, 22.03 GiB VRAM; successful job `20261228_190808_agent2_w84_random_distinct_selector_seed_sensitivity_retry2`, exit 0, bridge elapsed 419.90 s (script-reported 385.39 s).
- 232 subjects, same five-view yaw arm and five fixed subject-specific random seeds (`SEED + subject*211 + draw*7919`); each random arm selected five distinct source photos.
- 10,000 paired subject-bootstrap resamples for each arm and the per-subject random-seed mean. Within-subject spread was computed across the five random draws.
- Topology guard checked 1,392 meshes (six arms × 232); zero retained triangle flips.
- The bridge's requested collection paths did not match the generated result filenames, so it reported `collected_files: []`. The exact result JSON printed by the successful L4 process was parsed from that job's `stdout.log` into the local artifact below. The W84 builder was corrected to emit filenames matching the bridge collection paths for later runs.

## Yaw minus random

| Endpoint | Five-draw mean difference | Paired 95% CI |
|---|---:|---:|
| Whole-face RMSE | +0.0946 mm | [+0.0090,+0.1830] |
| Nose RMSE | +0.0499 mm | [−0.0481,+0.1486] |
| Exact 5,023-surface RMS | +0.1670 mm | [+0.0308,+0.3036] |
| `refRatio` APE | +0.0828 percentage points | [−0.2335,+0.4039] |
| `baryRef` APE | +0.2355 percentage points | [−0.0788,+0.5712] |

All five random draws had lower mean scan RMS than yaw: yaw-minus-random scan differences were +0.1812, +0.1169, +0.2302, +0.1078, and +0.1990 mm. The per-seed 95% CIs excluded zero for draws 0, 2, and 4; draws 1 and 3 were inconclusive. Within-subject seed SD averaged 0.7317 mm for scan RMS, showing substantial subject-level sensitivity to which five photos were chosen. The random-draw population means ranged from 21.1505 to 21.2729 mm scan RMS, versus 21.3807 mm for yaw.

## Claim boundary

This is synthetic pose/blur/eye-line stress replay over fixed RDF source photos, not real phone capture. No RDF-11 or external cohorts were used; no production code or weights changed. Next, W85 will test an image-only within-photo quality score while holding the five source-photo IDs fixed, so sequence-index cues cannot masquerade as a deployable capture-quality signal.

Full per-subject measurements, selected IDs/yaws, five seed comparisons, bootstrap intervals, and topology details: [`agent2_w84_random_distinct_selector_seed_sensitivity_result.json`](../agent2_colab_explorer/agent2_w84_random_distinct_selector_seed_sensitivity_result.json). Protocol: [`W84_PROTOCOL.md`](W84_PROTOCOL.md).

## Scope clarification from the W87/W88 audit

W84 inherited the per-source representative helper that uses the known synthetic blur/eye-region slot labels. Because yaw and all five random draws share those same oracle-cleaned representatives, the within-benchmark source-ID contrast remains conditional on oracle cleaning, but it cannot establish a deployable image-only or real-capture selector. W85/W86 had a different and more serious issue: their image-only arms were compared against a baseline that directly used those labels; W88 is the leakage-free replacement for that comparison.
