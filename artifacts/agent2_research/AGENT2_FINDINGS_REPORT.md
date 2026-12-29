# Face Studio Agent 2 research findings

## Decision on CGF-v12

The latest campaign produced no candidate that qualified for v12. On the same 232 development subjects, every W164 arm increased whole-face, nose, and physical scan error relative to the frozen W100 CGF-v11.2 reference. The condition selector increased scan RMS by **0.842 mm**, with a 95% confidence interval of **+0.583 to +1.106 mm**. It also performed about the same as a control that shuffled the image quality scores within each subject. The original-input replay reproduced W100, and the input-swap experiment showed the same direction of regression with models trained on the original inputs. The exact contributions of view choice, detection and feature construction remain unresolved.

The work produced research runners, protocols, input caches, fold checkpoints, and analysis artifacts. The candidate checkpoints failed promotion and the web app still uses its existing production assets. The latest experiments did not measure browser latency, export a deployable v12 model, or run a prospective handheld capture study.

This report covers the W160–W167 work in detail and names the earlier results that shaped it. The companion experiment record includes the individual recorded outcomes across the campaign. See [Campaign experiment record](AGENT2_EXPERIMENT_RECORD.md), [research backlog](HYPOTHESIS_BACKLOG.md), and [leaderboard](LIVE_LEADERBOARD.md).

## What the benchmark measured

- **RDF-232** is the 232-subject RealDenseFace development cohort. The CGF comparison used five subject-disjoint folds. An out-of-fold prediction comes from a model whose training partition excludes that subject.
- Each reconstruction received exactly five uncalibrated RGB inputs. A five-frame synthetic selection can reuse the same original photo more than once. W164 recorded this separately from the five-frame count. The trajectory replay applied simulated scale changes, blur, and eye-region perturbations to existing photos.
- Whole-face and nose RMSE describe errors at the corresponding landmarks. The W164 scan metric measures reconstructed points against the continuous triangle surface of each registered 5,023-vertex scan. W163 proposed a different dense, bidirectional metric on registered surfaces.
- `refRatio` APE uses the dataset reference ratio. `baryRef` APE uses the corresponding ratio derived from target mesh landmarks. `tgtRatio` in the W164 JSON is the reconstructed ratio itself, dimensionless, computed from the distance between landmarks 129 and 358 divided by the distance between 133 and 362. A change in that raw ratio has no inherent direction of improvement.
- W164 used paired differences per subject and 10,000 bootstrap resamples for 95% intervals. Positive candidate-minus-reference errors indicate degradation. The scorer checked each candidate against its saved Stage 1 topology reference. W100's flip count comes from its original result summary because its out-of-fold cache did not retain that reference.
- Heavy runs used the Google Colab Pro NVIDIA L4 worker through the Google Drive bridge. RDF-11 and the external cohorts stayed closed for the W160–W167 candidates. Earlier campaign tests W103 and W104 had already used those cohorts for a separate frozen candidate.

## Earlier findings that shaped this work

| Research path | What was measured | What it established |
|---|---|---|
| W27–W29 capture selectors and iris shrinkage | Earlier runs appeared to favor some selections | The fusion API expected normalized landmarks and those runners supplied pixel coordinates. The geometry, ratio, and downstream selector results were excluded. W164 corrected this boundary. |
| W70–W78 local burst consensus | W77 reduced synthetic scan RMS by 1.353 mm versus raw and reached 92.84% support | Its reference ratio APE rose by 0.693 percentage points, with a confidence interval above zero. W78's anchor preservation increased ratio errors. |
| W79–W88 landmark augmentation and view selection | Multi-scale crops, horizontal flip, epipolar denoising, distinct-source sampling, and eye openness and sharpness ablations | No validated reconstruction gain cleared the gates. W88 found a ratio-only benefit for eye openness alongside worse geometry means. |
| W95–W96 DenseMarks | 195/195 images ran and matched canonical anchors better than a shuffled anchor control | The anchor result established learned correspondence behavior. The demonstrated stereo path required calibrated cameras. |
| W98–W104 residual refinement | Shuffling subject-specific SH9 features reproduced their scan gain. W102's non-nasal mean correction cut scan RMS by 0.377 mm on RDF-232 and W103 measured a 0.355 mm gain on locked RDF-11. | W104 measured regressions of +0.239 mm in AST-Face whole error and +0.739 percentage points in Pan Shot ratio MAPE. The candidate failed external transfer. |
| W141–W151 view weighting | Upweighting distinct views improved scan RMS by 0.183 mm, and fresh permutation controls supported a smaller scan advantage. | The target-derived ratio gate remained inconclusive. Anchor transfer and input-only routing did not clear the full set of gates. |
| W153–W154 coverage and quality | The facility policy improved yaw coverage. Its scan contrast against the quality shuffle was −0.0428 mm with CI [−0.1578, +0.0669]. | Coverage is a separate endpoint. The quality weighting had inconclusive scan evidence and failed geometry noninferiority. |
| W155–W159 normal teachers | DAViD ran, but the tested axis mapping made normals less consistent. Pixel3DMM's matched normal disagreement was 28.441° versus 54.352° under shuffled landmark correspondence. | Pixel3DMM passed its correspondence consistency test under the tested crop. This experiment had no physical scan endpoint. |

## W160–W163 dense reconstruction route

### W160 five-view UVFaceFusion pilot

Ran ten prespecified RDF-232 subjects with five W156-selected photos each. The first attempt failed at missing `igl`. After fixing that dependency in the isolated Python environment, all ten subjects produced finite meshes with valid indices and a common 6,986-vertex, 13,632-triangle topology. The pilot took 280.35 seconds, or 310.11 seconds through the bridge, and peaked at 10,810 MiB of GPU memory. It established five-view execution. The pilot had no scan scores and the published 16-view results do not transfer to these five-view inputs.

The run used verified UVFaceFusion, VGGT, and Pixel3DMM weights. The exact asset sizes, hashes, isolated environment details, and job records are preserved in the individual report. VGGT and Pixel3DMM weights were listed under noncommercial terms and the separate UVFaceFusion checkpoint terms were unresolved. See [W160](W160_REPORT.md).

### W161 full development attempt

The fixed five-view pipeline produced meshes for 231 of 232 subjects. Subject 209's third input produced an empty or missing Facer mask. Two targeted retry attempts failed at missing `facer` or `validators` in the base environment, and the retry using the correct isolated environment reproduced the original mask failure. No alternate photo was substituted. Inference took 6,788.38 seconds, bridge time was 6,845.89 seconds, and observed GPU peak was 12,306 MiB. The full-coverage scorer did not run. See [W161](W161_REPORT.md).

### W162 research scout

Reviewed RealDenseFace for dense UV/depth priors and FLAME fitting, FaceLift for a Gaussian head representation, GeoFace for generated views and geometry, and VGGTFace as an earlier multi-view comparator. RealDenseFace would require a new five-photo aggregation protocol and verification of the FLAME asset terms. The scout was a paper, asset and input-contract review. See [W162 scout](LITERATURE_SCOUT_W162_2026-12-29.md).

### W163 full and partial scan comparison

The protocol froze a common registration and scoring procedure for UVFaceFusion and W100. It called for matching RMS radius, trimmed rigid ICP, 20,000 area-weighted predicted-surface samples, bidirectional point-to-triangle distances, paired bootstrap intervals, and a paired sign-flip null. The full test required 232 paired meshes. A separate 231-subject diagnostic would have explicitly excluded subject 209 and recorded the missing coverage.

Neither comparison reached scoring. The full run lacked subject 209, and the 231 meshes had stayed on the prior Colab runtime. A read-only check after the reset found the expected mesh directory absent. W163 has no comparative surface score and supplies no evidence for ranking UVFaceFusion against CGF-v11.2. See [full protocol](W163_PROTOCOL.md) and [partial protocol](W163_PARTIAL_DIAGNOSTIC_PROTOCOL.md).

## W164 training on selected views

Rebuilt the five-view fusion, leave-one-out meshes, aligned landmarks, rays, visibility, and 20-channel features from selected RGB detections. The code sends normalized landmarks to `fuseShape` and keeps a pixel-space copy for feature calculations. The frozen cache held seven arms with finite `(232, 5, 8, 20)` feature arrays. Its manifest records no scan or locked-cohort reads during input construction. Development targets were attached later for fold training and evaluation.

Trained on the condition selector, five distinct yaw-quantile source views (uniform W156), uniform trajectory sampling, three random draws, and a condition-selector control with shuffled quality scores. W156 selected five distinct source photos for all 232 subjects. The condition selector averaged 3.64 distinct sources and picked five for 29 subjects. Uniform trajectory averaged 3.02 and picked five for zero subjects. All seven training arms completed and their subject IDs, targets, and fold assignments matched W100.

The topology audit used each arm's saved Stage 1 mesh as its reference. This fixed an audit ambiguity because reapplying the guard can further damp small positive-area triangles. All evaluated arms retained zero flips. W164 failed the required 0.30 mm scan improvement, whole and nose noninferiority at +0.05 mm, both ratio non-regression gates, and the requirement that the condition selector beat the shuffled-quality control on scan RMS.

The condition-minus-shuffle scan delta was **−0.0068 mm** [−0.2011, +0.1922]. The condition-minus-W100 whole and nose deltas were **+1.6759 mm** [+1.3871, +1.9774] and **+2.4312 mm** [+2.0661, +2.8171]. Its reference ratio APE delta was +0.0656 percentage points [−0.4662, +0.6051], and its target-mesh reference APE delta was +0.8880 percentage points [+0.4084, +1.3593]. Even uniform W156, the lowest-scan W164 arm, increased scan RMS by 0.8152 mm [+0.5927, +1.0311].

See [W164 protocol](W164_PROTOCOL.md), [individual report](W164_REPORT.md), [full paired audit JSON](agent2_w164_v12_paired_gate_audit.json), and [per-subject metric arrays](agent2_w164_v12_paired_metrics.npz).

## W165 original-input replay

Reran the original trainer with the original W100 cache and redirected the output paths. The L4 job exited 0 after 242.29 seconds through the bridge. Whole, nose, and scan errors were **5.51759056 / 2.19032145 / 4.50670299 mm**, with zero reported flips. That reproduction checks the original trainer and data path. W164 changed several input quantities together and the replay cannot distinguish their individual effects. See [W165 report](W165_REPORT.md).

## W166 hold training inputs fixed and swap inference inputs

Retrained on W100's original inputs, then swapped the held-out inputs to each W164 policy. The first launch rejected the saved arm order, so the retry checked arm membership and uniqueness independently of order. The retry passed the original prediction parity check at absolute tolerance `1e-6` and printed all seven scores.

| Inference inputs | Whole RMSE (mm) | Nose RMSE (mm) | Scan RMS (mm) | Reported flips |
|---|---:|---:|---:|---:|
| Condition | 8.2977 | 5.9674 | 5.6282 | 0 |
| Uniform W156 | 7.7452 | 5.4264 | 5.3227 | 0 |
| Uniform trajectory | 8.0502 | 5.5215 | 5.7168 | 0 |
| Random 1 | 8.3034 | 5.6910 | 5.9660 | 0 |
| Random 2 | 8.2184 | 5.6068 | 5.8599 | 0 |
| Random 3 | 8.1741 | 5.6375 | 5.8372 | 0 |
| Shuffled quality | 8.4070 | 5.7766 | 5.6076 | 0 |

The reporting code referenced `original_sha` outside the injected runner's namespace and exited 1 after scoring. The bridge collected no prediction files or interval report. The table is therefore a record of streamed means. Every arm was worse than W100 on all three reported errors even when training used the original inputs. See [W166 report](W166_REPORT.md).

## W167 trace the source photo IDs

The first Colab run stopped because the original alternative-five baseline manifest was absent. A bounded inventory confirmed it was missing from the inspected directories. Wave57 supplied 232 rows of five source IDs, but its earlier fusion replay failed mesh parity on every subject. I used the IDs as a provisional comparison and measured 1.509–2.905 shared source IDs per subject across the seven W164 policies. The condition selector averaged 2.595 and matched all five Wave57 IDs for zero subjects. The retry in Colab stopped before scoring because its local-only Wave57 replay report had not been staged. The restricted scope of the local comparison leaves exact W100 photo provenance unresolved. See [W167 report](W167_REPORT.md).

## W164 numerical appendix

### Absolute means

| Arm | Whole RMSE (mm) | Nose RMSE (mm) | Scan RMS (mm) | refRatio APE (%) | baryRef APE (%) | tgtRatio |
|---|---:|---:|---:|---:|---:|---:|
| v11_2 | 5.51759 | 2.19032 | 4.50670 | 9.80186 | 4.51726 | 1.10801 |
| condition | 7.19346 | 4.62149 | 5.34826 | 9.86748 | 5.40530 | 1.09825 |
| uniform_w156 | 7.12935 | 4.55071 | 5.32193 | 9.75618 | 5.05586 | 1.10809 |
| uniform_trajectory | 7.36260 | 4.68241 | 5.52878 | 9.80990 | 5.32160 | 1.10840 |
| random1 | 7.42328 | 4.79169 | 5.49297 | 9.78480 | 5.17613 | 1.10440 |
| random2 | 7.41808 | 4.82944 | 5.48792 | 9.64307 | 4.97521 | 1.10461 |
| random3 | 7.18478 | 4.51999 | 5.33028 | 9.37343 | 5.05961 | 1.10066 |
| shuffled_quality_null | 7.20030 | 4.61693 | 5.35509 | 9.78209 | 5.46086 | 1.10115 |

### Candidate minus W100

Each cell gives a mean difference and paired 95% interval. Changes in APE are in percentage points.

| Arm | Whole RMSE (mm) | Nose RMSE (mm) | Scan RMS (mm) | refRatio APE (%) | baryRef APE (%) | tgtRatio |
|---|---:|---:|---:|---:|---:|---:|
| condition | +1.67587 [+1.38714, +1.97744] | +2.43117 [+2.06615, +2.81706] | +0.84156 [+0.58335, +1.10599] | +0.06562 [-0.46620, +0.60510] | +0.88804 [+0.40843, +1.35926] | -0.00976 [-0.01600, -0.00355] |
| uniform_w156 | +1.61176 [+1.37385, +1.85877] | +2.36039 [+2.03135, +2.69556] | +0.81522 [+0.59273, +1.03112] | -0.04568 [-0.50279, +0.42580] | +0.53860 [+0.15393, +0.92809] | +0.00008 [-0.00508, +0.00543] |
| uniform_trajectory | +1.84501 [+1.58652, +2.11238] | +2.49209 [+2.16479, +2.83667] | +1.02208 [+0.78113, +1.26793] | +0.00804 [-0.54682, +0.55583] | +0.80434 [+0.35247, +1.25804] | +0.00039 [-0.00606, +0.00694] |
| random1 | +1.90569 [+1.61173, +2.21333] | +2.60137 [+2.23688, +2.97934] | +0.98627 [+0.71546, +1.26762] | -0.01706 [-0.57141, +0.52890] | +0.65887 [+0.19707, +1.12398] | -0.00361 [-0.00955, +0.00250] |
| random2 | +1.90049 [+1.64145, +2.16945] | +2.63911 [+2.29013, +2.99657] | +0.98122 [+0.73802, +1.23316] | -0.15879 [-0.68449, +0.38130] | +0.45796 [+0.02955, +0.88949] | -0.00340 [-0.00932, +0.00261] |
| random3 | +1.66719 [+1.44083, +1.90527] | +2.32967 [+2.01332, +2.65293] | +0.82358 [+0.60937, +1.03704] | -0.42843 [-0.96310, +0.09408] | +0.54235 [+0.13781, +0.95709] | -0.00735 [-0.01337, -0.00135] |
| shuffled_quality_null | +1.68271 [+1.43531, +1.94506] | +2.42661 [+2.08044, +2.78410] | +0.84839 [+0.62032, +1.08431] | -0.01977 [-0.58159, +0.55141] | +0.94360 [+0.49247, +1.40999] | -0.00686 [-0.01337, -0.00024] |

### Condition selector minus each control

Each cell gives a mean difference and paired 95% interval. Changes in APE are in percentage points.

| Arm | Whole RMSE (mm) | Nose RMSE (mm) | Scan RMS (mm) | refRatio APE (%) | baryRef APE (%) | tgtRatio |
|---|---:|---:|---:|---:|---:|---:|
| uniform_w156 | +0.06411 [-0.14720, +0.28401] | +0.07079 [-0.21775, +0.36849] | +0.02633 [-0.16825, +0.23225] | +0.11130 [-0.35982, +0.58305] | +0.34944 [-0.07386, +0.79340] | -0.00984 [-0.01526, -0.00454] |
| uniform_trajectory | -0.16914 [-0.42999, +0.10301] | -0.06092 [-0.41133, +0.27830] | -0.18052 [-0.43037, +0.06734] | +0.05758 [-0.47591, +0.61817] | +0.08370 [-0.38913, +0.57689] | -0.01015 [-0.01656, -0.00396] |
| random1 | -0.22981 [-0.47721, +0.01546] | -0.17020 [-0.48175, +0.14677] | -0.14471 [-0.36239, +0.07164] | +0.08268 [-0.41027, +0.56862] | +0.22917 [-0.19874, +0.65426] | -0.00615 [-0.01160, -0.00066] |
| random2 | -0.22462 [-0.46011, +0.00960] | -0.20794 [-0.50520, +0.08599] | -0.13967 [-0.35535, +0.08241] | +0.22441 [-0.25867, +0.71196] | +0.43008 [+0.00644, +0.86448] | -0.00636 [-0.01171, -0.00092] |
| random3 | +0.00869 [-0.21805, +0.24228] | +0.10150 [-0.20092, +0.41988] | +0.01798 [-0.18517, +0.22150] | +0.49405 [-0.00451, +0.99180] | +0.34569 [-0.09425, +0.78207] | -0.00241 [-0.00817, +0.00332] |
| shuffled_quality_null | -0.00684 [-0.22834, +0.21721] | +0.00456 [-0.28415, +0.29699] | -0.00683 [-0.20114, +0.19224] | +0.08539 [-0.40100, +0.58021] | -0.05556 [-0.48871, +0.37868] | -0.00290 [-0.00855, +0.00274] |
