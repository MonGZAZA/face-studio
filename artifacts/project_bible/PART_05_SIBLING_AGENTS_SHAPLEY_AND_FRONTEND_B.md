# PART 05 — Sibling Agents, Shapley/NBV & Frontend Architecture — Sub-Volume B (2/3)

- **Generated:** `2026-12-29T15:39:21.786919+00:00`
- **Project:** Face Studio (`d:\chom\face-studio`, branch `research` / `research/accuracy-noncommercial`)
- **Self-Contained Notice:** All tables, equations, code signatures, tensor metadata, and metrics are embedded directly inside this volume.

---

## 5.2 Agent 2 Live Leaderboard

**Correction (Wave 49):** Wave 48 marker-specific labels and intervals grouped positions despite varying marker IDs and are invalid. Its subject-average 90/92 result remains valid. See `docs/AGENT2_WAVE49_MARKER_SIGNAL_ASSOCIATIONS.md`.

# Agent 2 Colab L4 live leaderboard

## Wave 25 nested temporal policy selection (2026-12-28)

Five-fold RDF-232 subject GroupKFold selected the condition policy in every fold using training-only paired-bootstrap gates (whole, nose, exact scan). OOF candidate-minus-matched-off: whole −2.476 mm [−2.895, −2.064], nose −2.415 [−2.829, −2.000], scan −1.858 [−2.172, −1.542]. Ratio APE changes were inconclusive. Frozen condition policy on locked RDF-11 did not replicate: whole +0.797 mm [−0.996, +2.664], nose +0.531 [−1.249, +2.353], scan +0.583 [−0.775, +1.997]. External fixed-five 3DWF was carried from Wave 24 (−0.355 pp IOD; not used for selection). Zero final flips. Synthetic fixed-photo resampling only; no promotion. Job `20261228_011750_agent2_wave25_nested_policy_selection`; full report in `AGENT2_FINAL_SUMMARY.md`.

## Wave 26 locked correction and policy decomposition (2026-12-28)

The Wave 18 correction improved RDF-232 whole/nose/scan under uniform, determinant and condition, but increased their locked RDF-11 means under all three policies. Locked mean deltas were +2.155/+2.362/+1.636 mm (uniform), +1.056/+0.861/+0.696 (determinant), and +0.797/+0.531/+0.583 (condition); all locked CIs crossed zero. This points to correction transfer failure, not a demonstrated condition-selector fix. Off-mode condition-minus-uniform on RDF-232 was −0.573/−0.550/−0.513 mm whole/nose/scan; the locked comparisons were inconclusive. Zero final flips; synthetic only; no promotion. Job `20261228_012242_agent2_wave26_locked_policy_diagnostic`; details in `AGENT2_FINAL_SUMMARY.md`.

## Wave 27 random 5-of-30 comparison (2026-12-28)

On RDF-232, subject-seeded random-five corrected candidates beat uniform by −1.077 mm whole [−1.482, −0.665], −0.642 nose [−1.032, −0.240], and −0.800 scan [−1.114, −0.479]. Condition candidates beat random by another −1.426 whole [−1.817, −1.036], −1.796 nose [−2.203, −1.376], and −1.189 scan [−1.490, −0.892]. Locked condition-minus-random intervals crossed zero; correction on random frames regressed locked whole/nose/scan by +2.581/+1.963/+1.980 mm with CIs above zero. Fourteen no-face frame rejections across 1,229 random attempts; 243 subjects each got five valid views. Zero final flips. Synthetic only; selector win is not externally confirmed. Details and seed-level rows are in the Wave 27 result/inputs and final summary.

## Wave 28 random-seed stability (2026-12-28)

Across three independent random five-of-thirty draws per subject, condition-minus-random-average RDF-232 candidate error remained −1.516 mm whole [−1.832, −1.196], −1.738 nose [−2.054, −1.412], and −1.225 scan [−1.472, −0.979]. Condition beat every random seed separately on all three geometric metrics. Random-average also beat uniform on whole/nose/scan. Locked RDF-11 condition-minus-random intervals crossed zero (−1.007/−0.768/−0.887 mm). Zero final flips; synthetic only; no promotion pending independent capture evidence. Job `20261228_013829_agent2_wave28_random_seed_stability`; full details in `AGENT2_FINAL_SUMMARY.md` and result JSON.

## Wave 29 nested fallback-strength sweep

Tested β={0,.25,.5,.75,1} for perspective-on iris distance on uniform, determinant, condition and three random temporal policies, selecting per policy inside RDF-232 folds. All beta candidate meshes were bit-identical on all 1,458 rows (max coordinate difference 0.0), so this grid did not meaningfully vary the estimate. Condition and random selected the beta-0 tie in all folds; determinant fell back to perspective-off for 139/232 OOF subjects. The locked regression persisted at condition +0.797/+0.531/+0.583 mm and random seed 0 +2.581/+1.963/+1.980 mm whole/nose/scan. Zero final flips on included RDF cohorts. No promotion; 3DWF fixed-five carried from Wave24, not re-scored. Full detail in `AGENT2_FINAL_SUMMARY.md`.

## Waves 30–31 public dataset access audit

Two Colab L4 metadata-only searches covered 24 then 32 Hugging Face queries. Wave 30 inspected 21 repositories; Wave 31 inspected all four returned matches. Neither wave found a candidate with substantiated paired RGB and registered face geometry plus usable access terms. No data payloads were downloaded. Gated DAD-3DHeads was skipped; official checks found REALY and FaMoS require agreements, FaceHD-100 remains “Coming soon,” and Uniss-MDF has no public payload/access terms in its repository. FaceScape requires a signed license and restricts use/publication. No model result or accuracy change is claimed. See `docs/AGENT2_WAVE30_31_DATASET_ACCESS_AUDIT.md`.

## Wave 32 public Zenodo catalog audit

The final L4 API pass inspected 39 Zenodo records from 14 focused queries; manual review rejected all 15 broad metadata leads for the required identity-disjoint five-view RGB plus registered scan benchmark. One CC BY 4.0 3DMD sequence contains 433 mesh/texture frames but only one speaker in a temporal sequence, so it cannot support the project’s multi-view subject-level accuracy evaluation. Other hits used MediaPipe pseudo-labels, synthetic imagery, numeric-only landmarks, non-face anatomy, or unrelated archives. No payload was downloaded or staged, and no model accuracy claim is made. NoW, UEA and Florence require sign-in or signed agreements and were skipped. Details: `docs/AGENT2_WAVE32_ZENODO_DATASET_AUDIT.md`.

## Wave 12 single-pass perspective approximation

Doubling iris-estimated `distanceCm` halves the perspective lift in one exact `fuseShape` pass. Locked RDF-11 versus cached B0: whole RMSE −0.842 mm [−0.944, −0.737], nose −0.718 [−1.272, −0.143], exact scan −1.056 [−1.185, −0.924], `refRatio` APE −1.240 pp [−1.810, −0.706]. `baryRef` remains inconclusive. Final flips 0 (13 pre-guard). External 3DWF and one-pass runtime are pending.

## Wave 11 JavaScript latency gate

The γ=.5 two-fusion blend measured p50 136.89 ms and p95 142.43 ms over 240 Node/Vite samples on the L4 host, above the 95 ms Tier A budget before topology guarding. One fusion alone had p95 about 71 ms; interpolation itself was under 1 ms. This is a Node host proxy, not mobile/browser latency. No product change; a single-pass perspective-strength approximation is the next R&D question.

## Wave 9 perspective blend (2026-12-27)

Exact default-prior `fuseShape` perspective-off reproduced cached B0 exactly. Five RDF-232 folds independently selected γ=.5 under a bootstrap gate requiring whole, nose and exact scan improvements. Locked RDF-11 versus B0: whole −0.827 mm [−0.930, −0.722], nose −0.718 mm [−1.246, −0.180], exact scan −1.021 mm [−1.133, −0.898], refRatio APE −1.176 pp [−1.747, −0.663]; baryRef was inconclusive at −0.461 pp [−1.234, +0.271]. Zero final flips. Browser latency remains unmeasured and Agent 1 fusion source is read-only.

## Wave 10 external 3DWF surface validation

Fixed RDF-selected γ=.5 improved symmetric mesh/point-cloud distance on 92 evaluation-only identities from 11.499% IOD to 11.159% IOD: −0.340 pp [−0.379, −0.301], 10,000 paired bootstraps. 16 pre-guard flips were removed; final retained flips were zero. No fitting or tuning used 3DWF. Full details are in `AGENT2_FINAL_SUMMARY.md`.

## Wave 8 asymmetry preservation audit (2026-12-27)

Compared raw CGF-v9 and the OOF-trained DINO student against registered RDF scans using reciprocal canonical mirror pairs (220 whole-face, 38 nose). Whole-face asymmetry error worsened on RDF-232 OOF by +0.059 mm [+0.035, +0.086]; nose was inconclusive at −0.002 mm [−0.013, +0.009]. Locked RDF-11 was inconclusive for whole (+0.071 [−0.017, +0.199]) and nose (+0.026 [−0.023, +0.068]). The student is not promoted for asymmetry preservation. The B0-relative guard repaired 1 train and 3 locked pre-guard flips; final flip counts were zero. This metric describes geometric asymmetry only. Full details are in `AGENT2_FINAL_SUMMARY.md`.

## Latest Wave 5 condition-number check (2026-12-27)

Condition-number selection beat uniform on the 232-subject synthetic fixed-camera sweep after the B0-relative topology guard: whole-face RMSE −0.367 mm [−0.526, −0.208], nose RMSE −0.274 mm [−0.414, −0.137], 10,000 paired-subject bootstrap resamples, zero flips across 696 predictions. Locked RDF-11 was inconclusive: whole −0.240 mm [−0.982, +0.523], nose −0.055 mm [−0.847, +0.622], zero flips across 33 predictions. No promotion. Captured phone video, local burst fusion, frozen CGF-v5 inference and exact scan-surface distance remain open. Full details and artifacts are in `AGENT2_FINAL_SUMMARY.md`.

## Completed: 3DWF auxiliary five-view surface evaluation

Bridge job `20261227_144913_agent2_3dwf_surface_models_bridge2` completed on Colab Pro NVIDIA L4 with exit code 0. Cohort: 92 evaluation-only identities, five RGB views and five native point clouds each. Metric is symmetric sampled-mesh/point-cloud distance as a percentage of source eye-point distance; 10,000 paired subject-bootstrap resamples. This is auxiliary, not the exact RDF triangle metric or clinical ratio validation.

| Model | Mean symmetric distance (% IOD) | Paired delta vs B0 [95% CI] | Retained flips |
|---|---:|---:|---:|
| B0 | 11.499 | reference | 0 |
| VGGTFace-LapBA | 11.356 | −0.143 [−0.175, −0.113] | 0 |
| CGF-v6 Full | 12.284 | +0.785 [+0.568, +1.008] | 0 |
| Wood-Prob3DMM-MV | 12.481 | +0.982 [+0.822, +1.139] | 0 |
| CGF-v8 Full | 12.704 | +1.205 [+1.036, +1.375] | 0 |
| CGF-v9 Full | 12.928 | +1.429 [+1.237, +1.617] | 0 |
| UV-GeoMLP-Fusion | 13.833 | +2.334 [+2.164, +2.495] | 0 |

L4 reported 22.03 GiB; peak CUDA allocated memory was 149.65 MiB. No model is declared a general winner. Full protocol and caveats: `AGENT2_FINAL_SUMMARY.md` and `../external_benchmarks/EXPANDED_BENCHMARK_REPORT.md`.

## Run history

| Job ID | Outcome |
|---|---|
| `20261227_144600_smoke_test` | L4/CUDA/BF16/cache smoke test passed, exit 0 |
| `20261227_144913_agent2_3dwf_surface_models_bridge2` | complete, 92 subjects, seven models, exit 0 |
| `20261227_144023_attempt1` | failed before scoring: import path |
| `20261227_144129_attempt2` | failed before scoring: NumPy 2 ndarray compatibility |
| `20261227_144344_attempt3` | failed before scoring: legacy feature helper NumPy 2 compatibility |
| `20261227_144727_agent2_3dwf_surface_models_bridge` | failed before scoring: stale Drive payload hash |

The scorer and entrypoint now contain Agent 2-local compatibility and payload hash wait fixes. Successful output: `agent2_3dwf_surface_result.json`; predictions: `agent2_3dwf_model_predictions.npz`.

## Wave 1: mirror-equivariant multi-scale TTA on 3DWF

L4 jobs `20261227_151117_agent2_w1_flip_tta_3dwf_r2`, `20261227_151935_agent2_w1_tta_fuseshape_3dwf`, and `20261227_152614_agent2_w1_tta_surface_3dwf_r2` completed. Exact production `fuseShape` was used for raw and TTA input meshes, full plus five leave-one-view-out variants (1,104 calls). All rows below are 92 paired subjects, symmetric mesh/point-cloud distance normalized by source eye-point distance. Lower is better; these results are auxiliary and nonclinical.

| Frozen model | Raw | TTA | Paired TTA − raw pp [95% CI] | Retained flips |
|---|---:|---:|---:|---:|
| B0 | 11.499 | 11.429 | −0.070 [−0.103, −0.037] | 0 |
| CGF-v6 Full | 11.965 | 11.789 | −0.176 [−0.303, −0.051] | 0 |
| CGF-v8 Full | 12.256 | 12.128 | −0.128 [−0.261, −0.0002] | 0 |
| CGF-v9 Full | 12.434 | 12.335 | −0.099 [−0.243, +0.042] | 0 |
| VGGTFace-LapBA | 11.358 | 11.302 | −0.056 [−0.087, −0.024] | 0 |

Paired subject bootstrap: 10,000 resamples. TTA B0 had 45 pre-guard flips over 26 subjects; the topology guard retained zero and mean alpha was 0.877. CGF-v6/v8 and LapBA CIs exclude zero, v9 does not. Raw 2D detector baseline-to-TTA RMS shift was 0.947 px; 373 views had all six variants, 87 had some missing variants, and 7 used baseline because no complete mirror pair was available. This pilot does not establish RDF scan RMSE, clinical ratio accuracy, or broad transfer. Exact 3DWF native target format lacks 5,023 topology and clinical anchors.

First-pass TTA was incomplete under an overly strict all-six gate; retry retained successful paired variants and achieved 460/460 baseline detections. First surface-scoring launch stopped before scoring due to a nested-module import path; retry completed. No result from those failed launches was treated as a benchmark.

## Wave 1 locked RDF-11 TTA evaluation

Jobs `20261227_153757_agent2_w1_flip_tta_rdf11_r2`, `20261227_153920_agent2_w1_tta_fuseshape_rdf11`, and `20261227_154458_agent2_w1_tta_surface_rdf11` completed on the NVIDIA L4. This is the 11-identity locked cohort, separate from RDF-232 training. MediaPipe baseline detections succeeded for 55/55 views; all six variants succeeded on 53 views and two views had incomplete augmented coverage. TTA mean baseline-to-consensus landmark RMS shift was 2.447 px. Exact production `fuseShape` generated raw and TTA full/LOO meshes (132 calls). The scorer guarded outputs against triangle flips and compared whole/nose 468-target RMSE, predicted-to-registered-5,023-triangle one-way distance, and two separately defined ratios. Deltas below are TTA minus raw; lower is better; units are mm except ratio APE (percentage points). Each interval is a paired subject bootstrap with 10,000 resamples.

| Model | Whole RMSE delta [95% CI] | Nose RMSE delta [95% CI] | Predicted-to-scan RMS delta [95% CI] | Reference-ratio APE delta [95% CI] | Barycentric-target APE delta [95% CI] |
|---|---:|---:|---:|---:|---:|
| B0 | +0.000 [−0.072, +0.072] | +0.052 [−0.052, +0.165] | −0.004 [−0.081, +0.074] | −0.462 [−1.044, +0.084] | +0.020 [−0.530, +0.625] |
| CGF-v6 | −0.176 [−0.881, +0.507] | +0.020 [−0.410, +0.412] | −0.173 [−1.065, +0.668] | −0.161 [−1.187, +0.841] | +0.039 [−0.920, +0.978] |
| CGF-v8 | −0.083 [−0.702, +0.510] | +0.052 [−0.263, +0.323] | −0.055 [−0.851, +0.621] | −0.263 [−1.151, +0.579] | +0.133 [−0.712, +0.879] |
| CGF-v9 | −0.461 [−1.397, +0.352] | −0.111 [−0.625, +0.339] | −0.599 [−1.865, +0.450] | −0.434 [−1.468, +0.566] | +0.376 [−0.675, +1.305] |
| VGGTFace-LapBA | +0.023 [−0.123, +0.169] | +0.067 [−0.115, +0.251] | −0.007 [−0.167, +0.152] | −0.575 [−1.410, +0.185] | −0.076 [−0.901, +0.699] |


Every interval crosses zero. This small locked cohort therefore does not demonstrate an accuracy gain from TTA. No model retained a triangle flip. `predTo5023TriangleRmseMm` is one-way predicted-vertex-to-scan-triangle RMS, not a symmetric surface metric. Full subject-level values and the topology audit are in `agent2_wave1_flip_tta_rdf11_surface_result.json`; frozen predictions are in the paired NPZ. The worker reports MediaPipe LiteRT/XNNPACK on CPU on the L4 host; the frozen model and dense-scan computations ran on CUDA. The first RDF-11 detector attempt failed during output aggregation due to a 92-row hardcoded buffer; the corrected manifest-sized retry is the only reported result.

## Wave 4: public dataset metadata discovery

L4 jobs `20261227_154939_agent2_w4_hf_dataset_hunter` and corrected retry `20261227_155110_agent2_w4_hf_dataset_hunter_r2` queried 16 targeted terms and audited metadata for 19 unique Hugging Face dataset repositories. No dataset payloads were downloaded. The first pass found repository IDs but encoded the namespace slash in detail URLs and got HTTP 400; the corrected retry used slash-preserving URLs and had zero metadata errors.

The audit found `WestonBond/3D-FaceShell` has public metadata (`gated=false`, `private=false`), image and 3D modalities, 304 repository files, and 150 paired PNG/PLY filename pairs. Its license metadata is absent, and the listing indicates one image and one PLY per indexed identity; it is not a five-view clinical benchmark. Do not stage or use it until its terms and source documentation are verified. `csbhr/FFHQ-UV` reports MIT metadata but its visible files are UV/latent archives, not a scan-backed five-view set. `t-martyniuk/DAD-3DHeadsDataset` is manually gated, consistent with the prior HTTP 401 access check. Other query matches include generated preference/depth datasets or collections without verified synchronized five-view RGB and registered dense clinical targets. Thus no qualifying dataset was established in this pass. Machine-readable metadata and file samples: `agent2_wave4_hf_dataset_audit.json`; discovery code: `research/agent2_wave4_dataset_hunter_l4.py`.

## Wave 1: RDF-232 B0-only TTA OOF surface comparison

Jobs `20261227_160726_agent2_w1_flip_tta_rdf232_b0_r3`, `20261227_161224_agent2_w1_tta_fuseshape_rdf232_b0`, and `20261227_161753_agent2_w1_tta_surface_rdf232_b0_r2` completed on the L4. The payload included exactly the 232 subject IDs in the training geometry cache; the 243-row raw image manifest contains 11 other identities, which were excluded from this payload. Only RGB images, the canonical mirror map, and detector model were staged for TTA: no scan targets, calibration, or camera IDs. The deterministic production `fuseShape` baseline has no learned fit, so this is an OOF-compatible B0 comparison only. It does not report CGF-v6/v8/v9 OOF performance.

All 1,160 baseline detections succeeded. The six augmentations were all available on 1,134 views; 26 views had incomplete augmented coverage. Mean detector baseline-to-TTA RMS shift was 2.475 px and mean variant disagreement was 3.065 px. Exact production `fuseShape` made 2,784 calls for raw/TTA full and five leave-one-view-out cases. The TTA topology guard saw 94 pre-guard flips across 45 subjects, retained mean alpha 0.924, and left zero flips. Values below are per-subject means; deltas are TTA minus raw. Ratios are APE percentages and ratio deltas are percentage points. CIs are 10,000-resample paired subject bootstraps.

| Metric | Raw B0 | Guarded TTA B0 | Paired delta [95% CI] |
|---|---:|---:|---:|
| Whole mapped-468 RMSE, mm | 10.490 | 10.466 | −0.024 [−0.078, +0.033] |
| Nose mapped-468 RMSE, mm | 4.707 | 4.666 | −0.041 [−0.120, +0.040] |
| Predicted-vertex to exact 5,023-scan triangle RMS, mm | 10.876 | 10.805 | −0.072 [−0.132, −0.011] |
| Native reference-ratio APE, % | 12.423 | 12.392 | −0.032 [−0.196, +0.132] |
| Mapped-target (`baryRef`) ratio APE, % | 5.604 | 5.643 | +0.039 [−0.109, +0.189] |

Only the one-way dense scan distance interval excludes zero, indicating a small B0 surface-distance reduction on these 232 subjects. Whole and nose landmark errors and both ratio metrics remain inconclusive. The topology guard affects the evaluated TTA mesh, so this result describes guarded outputs. The locked RDF-11 comparison did not show a separated interval; do not generalize this RDF-232 train-cohort result to new identities or to a learned CGF model. The MediaPipe LiteRT/XNNPACK detector ran on CPU on the L4 host; exact scan-distance scoring ran on L4 CUDA. Results: `agent2_wave1_rdf232_tta_b0_surface_result.json`; B0 meshes: `agent2_wave1_rdf232_tta_b0_surface_predictions.npz`.

The first two detector launches failed before inference because Google Drive Desktop had not propagated the 656 MB payload and its manifest to the Colab mount within the fixed wait. The third run used the known archive SHA-256 directly and waited for the large archive; it passed SHA verification and completed. The first surface scorer launch had a missing `scripts` import path; adding the explicit research/scripts paths fixed the retry.

## Wave 1: fold-isolated CGF-v9 TTA on RDF-232

L4 job `20261227_162521_agent2_w1_tta_cgf_oof_rdf232` completed five independent subject-disjoint GroupKFold runs (fold sizes 47, 47, 46, 46, 46; each trained on the other 185/186 identities). In each fold, v9 Stage 1 and the 5,023-scan Stage 2 were retrained from raw fold-train cache inputs only. The model was then evaluated on held-out raw full-resolution detections and held-out TTA detections. The locked RDF-11 identities were absent. No held-out targets or scans entered training, and no camera calibration or camera IDs entered inference. The exact raw/TTA held-out predictions were scored with 10,000 paired subject-bootstrap resamples.

| Metric | Raw fold model | Guarded TTA fold model | Paired TTA − raw [95% CI] |
|---|---:|---:|---:|
| Whole mapped-468 RMSE, mm | 6.085 | 6.232 | +0.146 [+0.019, +0.273] |
| Nose mapped-468 RMSE, mm | 2.663 | 2.792 | +0.129 [+0.039, +0.225] |
| Predicted-vertex to exact 5,023-scan triangle RMS, mm | 5.375 | 5.518 | +0.142 [−0.029, +0.314] |
| Native reference-ratio APE, % | 10.571 | 10.698 | +0.127 [−0.119, +0.370] |
| Mapped-target (`baryRef`) ratio APE, % | 4.695 | 4.744 | +0.049 [−0.170, +0.265] |

Lower is better. TTA significantly worsened whole and nose mapped-target RMSE in this fold-isolated v9 run. Scan-surface and ratio intervals cross zero. This is the learned-model comparison needed to avoid applying full-RDF checkpoints in-sample; it is a negative/falsification result. The topology guard retained zero flips. Before the guard, raw fold predictions had 277 candidate flips over 97 subjects; TTA had 364 over 115 subjects. Fold-weighted retained alpha was 0.835 raw and 0.803 TTA. The result therefore compares guarded outputs, and the extra guard activity under TTA is relevant to the regression. L4 runtime was 214.7 s; worker job elapsed 226.2 s.

Result and per-subject/fold metrics: `agent2_wave1_rdf232_tta_cgf_oof_result.json`; compact fold predictions: `agent2_wave1_rdf232_tta_cgf_oof_predictions.npz`. Fold checkpoints are separately written for resume under `agent2_wave1_rdf232_tta_cgf_oof_folds/`. No Tier-A change is promoted from TTA. The next Wave 1 opportunities remain the cross-view rank-4/epipolar denoiser and open detector consensus; the six-wave goal stays active.

## Wave 1: fold-isolated rank-4/Sampson denoising on RDF-232

Jobs `20261227_164132_agent2_w1_rank4_epipolar_rdf232_payload2`, `20261227_164310_agent2_w1_rank4_fuseshape_rdf232`, and `20261227_164758_agent2_w1_rank4_cgf_oof_rdf232` completed on the NVIDIA L4. Per-subject rank-4 weak-perspective fitting with Huber IRLS and pairwise normalized eight-point/Sampson weighting used no camera calibration, camera IDs, or fitted cross-subject parameters. Its mean centered cross-view RMS decrease was 0.000144 normalized units, a consistency diagnostic. Production `fuseShape` replay covered all 232 exact cache identities, raw/candidate, full fusion and five leave-one-view-out sets (2,784 calls).

The accuracy comparison retrained v9 Stage 1 and 5,023-scan Stage 2 in each subject-disjoint fold on raw training subjects only; rank-4 was used only at held-out inference. RDF-11 was excluded. Deltas below are rank-4 minus raw; each interval is a 10,000-resample paired subject bootstrap.

| Metric | Raw fold model | Guarded rank-4 fold model | Paired delta [95% CI] |
|---|---:|---:|---:|
| Whole mapped-468 RMSE, mm | 6.085 | 6.292 | +0.207 [+0.069, +0.346] |
| Nose mapped-468 RMSE, mm | 2.663 | 2.650 | −0.013 [−0.090, +0.064] |
| Predicted vertex to exact 5,023-scan triangle RMS, mm | 5.375 | 5.620 | +0.244 [+0.057, +0.433] |
| `refRatio` APE, % | 10.571 | 10.218 | −0.353 [−0.601, −0.105] |
| `baryRef` APE, % | 4.695 | 4.675 | −0.019 [−0.234, +0.199] |

`refRatio` is the native scan reference ratio; `baryRef` is calculated on the registered mapped target; `tgtRatio` is measured on the predicted mesh at the same four anchors. APE versus `refRatio` and `baryRef` is reported separately. Whole RMSE and scan distance worsened with intervals above zero; native reference-ratio APE improved; nose and `baryRef` intervals crossed zero. This is a mixed result and does not support promotion as a general accuracy gain. Rank-4 proposals triggered the topology guard on 102 subjects (352 candidate flips), versus 277 raw candidate flips; fold-weighted alpha was 0.804 for rank-4 and 0.835 for raw. Retained flips were zero. Runtime was 212.8 seconds. The locked RDF-11 rank-4 test, Wave 1 detector consensus, and Waves 2, 3, 5, and 6 remain.

## Wave 1: four-of-five LTS rank-4/Sampson challenger

The LTS variant chose four of five views per RDF-232 subject by minimum robust rank-4 residual, then applied Sampson and Huber weighting within the selected views before projecting all five. It omitted view 0 or 4 for 81 subjects each. Mean centered cross-view RMS worsened from 0.03054 to 0.03555 normalized units. Exact production `fuseShape` generated 31,931 candidate canonical orientation changes (raw B0 generated 345).

Five subject-disjoint v9 models were retrained on raw fold-train inputs and 5,023-scan Stage 2 data; LTS ran at held-out inference only. RDF-11 was excluded. Deltas are candidate minus raw; CIs are 10,000 paired subject-bootstrap resamples.

| Metric | Raw fold model | Guarded LTS rank-4 | Paired delta [95% CI] |
|---|---:|---:|---:|
| Whole mapped-468 RMSE, mm | 6.085 | 10.980 | +4.894 [+4.658, +5.137] |
| Nose mapped-468 RMSE, mm | 2.663 | 5.206 | +2.543 [+2.388, +2.701] |
| Predicted vertex to exact 5,023-scan triangle RMS, mm | 5.375 | 11.199 | +5.824 [+5.538, +6.106] |
| `refRatio` APE, % | 10.571 | 12.627 | +2.056 [+1.630, +2.467] |
| `baryRef` APE, % | 4.695 | 5.712 | +1.017 [+0.595, +1.439] |

All five regressions had intervals above zero. CGF's topology guard handled 30,900 candidate flips, activated on all subjects, and retained only 0.0302 mean proposal alpha; retained flips were zero. This configuration was rejected. L4 job IDs: `20261227_165947_agent2_w1_rank4_lts_epipolar_rdf232`, `20261227_170110_agent2_w1_rank4_lts_fuseshape_rdf232`, and `20261227_170546_agent2_w1_rank4_lts_cgf_oof_rdf232`. Runtime was 218.9 seconds.

## Wave 1: four-of-five LTS rank-4/Sampson challenger

Per-subject LTS selected four views by minimum robust rank-4 residual, applied Huber/Sampson weighting, and projected all five views into the selected basis. It most often omitted view 0 or 4 (81 subjects each); cross-view centered RMS worsened from 0.03054 to 0.03555 normalized units. `fuseShape` reported 31,931 candidate canonical flips versus 345 on raw B0. In five-fold subject-disjoint v9 retraining, LTS was used only at held-out inference. All five paired metrics worsened: whole RMSE +4.894 mm [+4.658, +5.137], nose +2.543 mm [+2.388, +2.701], exact scan distance +5.824 mm [+5.538, +6.106], `refRatio` APE +2.056 pp [+1.630, +2.467], and `baryRef` APE +1.017 pp [+0.595, +1.439]. The topology guard handled 30,900 proposal flips, reduced mean alpha to 0.0302, and left zero flips. Reject LTS.

## Wave 1: open 2D-FAN mapped to 468 points

2D-FAN/SFD via open `face-alignment` 1.5.0 had valid detections on 1,160/1,160 RDF-232 views and 55/55 RDF-11 views. A ridge-linear mapping to MediaPipe-468 indices was trained in each subject-disjoint RDF-232 fold using training subjects only. RDF-11 was excluded from fitting. Held-out mapping error was 3.522 px versus MediaPipe. Exact production `fuseShape` replay made 2,784 raw/candidate calls.

| Metric | Raw fold model | Guarded FAN-mapped fold model | Paired delta [95% CI] |
|---|---:|---:|---:|
| Whole mapped-468 RMSE, mm | 6.085 | 6.485 | +0.400 [+0.259, +0.543] |
| Nose mapped-468 RMSE, mm | 2.663 | 2.917 | +0.254 [+0.152, +0.359] |
| Predicted vertex to exact 5,023-scan triangle RMS, mm | 5.375 | 5.742 | +0.367 [+0.170, +0.571] |
| `refRatio` APE, % | 10.571 | 10.772 | +0.202 [−0.247, +0.646] |
| `baryRef` APE, % | 4.695 | 5.369 | +0.674 [+0.296, +1.060] |

Whole/nose RMSE, scan distance and `baryRef` APE worsened with intervals above zero. Native `refRatio` APE was inconclusive. Guard: 421 candidate flips, 120 subjects, mean alpha 0.769, zero retained flips. Reject this mapped backbone. RDF-11 accuracy scoring remains open. The four L4 job IDs are `20261227_171350_agent2_w1_2dfan_preflight_rdf232_rdf11`, `20261227_172219_agent2_w1_2dfan_fold_mapping_rdf232_r3`, `20261227_172442_agent2_w1_2dfan_fuseshape_rdf232`, and `20261227_172924_agent2_w1_2dfan_cgf_oof_rdf232`.

## Wave 2: Depth Anything V2 Small preflight and extraction

The Apache-2.0 `depth-anything/Depth-Anything-V2-Small-hf` model ([model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)) loaded on L4 in bfloat16. Fifteen-view preflight emitted finite, nonconstant 128×128 relative-depth maps in 7.1 seconds. Full extraction completed all 1,160 RDF-232 and 55 RDF-11 RGB views, preserving subject/view identifiers; no camera metadata or scans entered extraction. The maps are relative monocular estimates, not metric depth.

The aligned relative-depth ray correction was evaluated on five subject-disjoint RDF-232 folds. Every fold selected gamma 0 from `[0, .125, .25, .5, 1]`; each nonzero gamma had higher fold-training whole RMSE even after topology guarding. Across 232 OOF subjects, whole/nose/scan/`refRatio`/`baryRef` deltas were all exactly 0.000 with 10,000-resample paired 95% CIs `[0, 0]`, because the selected output equals raw B0. Candidate proposals at gamma 0.125/0.25/0.5/1.0 generated 72/96/176/530 canonical flips globally; the per-subject guard retained zero flips. Reject the depth correction. L4 job `20261227_182646_agent2_w2_depth_align_consensus_oof_rdf232_r8` completed in 47.6 seconds. The depth teacher was not promoted for student distillation.

## Wave 1: SPIGA WFLW mapped to MediaPipe-468

Public SPIGA WFLW weights loaded on NVIDIA L4 and returned finite 98-point detections on all 1,160 RDF-232 and 55 RDF-11 views. A fold-local 98-to-468 ridge map trained only on RDF-232 training subjects had 2.947 px held-out agreement error against MediaPipe; this detector-agreement measure is not ground-truth accuracy. Exact production `fuseShape` replay covered 2,784 raw/candidate cases. Candidate canonical flips fell from 345 on raw input to 249 before CGF correction.

| Metric | Raw fold model | Guarded SPIGA-mapped fold model | Paired delta [95% CI] |
|---|---:|---:|---:|
| Whole mapped-468 RMSE, mm | 6.085 | 6.270 | +0.185 [+0.062, +0.311] |
| Nose mapped-468 RMSE, mm | 2.663 | 2.796 | +0.133 [+0.044, +0.226] |
| Predicted vertex to exact 5,023-scan triangle RMS, mm | 5.375 | 5.507 | +0.132 [−0.037, +0.302] |
| `refRatio` APE, % | 10.571 | 10.393 | −0.178 [−0.568, +0.200] |
| `baryRef` APE, % | 4.695 | 4.718 | +0.023 [−0.307, +0.349] |

The guard retained zero flips and did not need to shrink the final pooled candidate. Whole and nose RMSE significantly worsened; exact scan and both ratio intervals crossed zero. Reject SPIGA mapping as a 3D accuracy improvement despite the lower raw `fuseShape` flip count. RDF-11 was extraction-only and remained excluded from mapping and tuning. Results: `agent2_wave1_rdf232_spiga_cgf_oof_result.json`, `agent2_wave1_rdf232_spiga_mapping_result.json`, and `agent2_wave1_spiga_extract_result.json`. L4 jobs: `20261227_182922_agent2_w1_spiga_extract_rdf232_rdf11`, `20261227_183331_agent2_w1_spiga_mapping_oof_rdf232`, `20261227_183436_agent2_w1_spiga_fuseshape_rdf232`, and `20261227_184002_agent2_w1_spiga_cgf_oof_rdf232` (228.9 seconds). No browser-facing model change is justified.

## Wave 2: DINOv2-Small nested residual teacher

Frozen `facebook/dinov2-small` features were extracted for 1,160 RDF-232 and 55 locked RDF-11 views on NVIDIA L4, sampled at raw MediaPipe-468 landmarks after a square face crop. A fixed-seed 384-to-64 projection kept the compact feature archive to about 67 MB. Each vertex received visibility-weighted five-view features. A per-region ridge mapper predicted the OOF CGF-v9 residual; its ridge and correction scale were selected with four inner subject-group folds inside each of five outer RDF-232 folds. Every candidate passed the topology guard. Selected `(ridge, gamma)` by outer fold: `(3,1), (1,1), (3,1), (3,1), (3,1)`.

| RDF-232 outer OOF metric | Raw CGF-v9 | Guarded DINO residual | Paired delta [95% CI] |
|---|---:|---:|---:|
| Whole RMSE, mm | 6.085 | 5.945 | −0.141 [−0.195, −0.078] |
| Nose RMSE, mm | 2.663 | 2.526 | −0.136 [−0.194, −0.077] |
| Predicted vertex to exact 5,023-scan triangle RMS, mm | 5.376 | 5.014 | −0.361 [−0.421, −0.290] |
| `refRatio` APE, % | 10.571 | 9.746 | −0.825 [−0.964, −0.679] |
| `baryRef` APE, % | 4.695 | 4.474 | −0.221 [−0.377, −0.061] |

All five RDF-232 paired intervals favored the DINO residual and retained flips were zero. Then the final mapper was fit only on the 232 RDF training subjects using the modal OOF ridge 3 and gamma 1, and evaluated once on locked RDF-11. RDF-11 remained excluded from training and all tuning.

| RDF-11 locked metric | Frozen CGF-v9 | Guarded DINO residual | Paired delta [95% CI] |
|---|---:|---:|---:|
| Whole RMSE, mm | 6.660 | 6.452 | −0.208 [−0.393, −0.019] |
| Nose RMSE, mm | 2.845 | 2.581 | −0.264 [−0.498, +0.003] |
| Predicted vertex to exact 5,023-scan triangle RMS, mm | 6.114 | 5.651 | −0.463 [−0.582, −0.332] |
| `refRatio` APE, % | 13.397 | 12.272 | −1.125 [−1.482, −0.607] |
| `baryRef` APE, % | 6.167 | 6.097 | −0.070 [−0.798, +0.655] |

The locked cohort supported the scan and native-ratio gains and whole-face gain; nose narrowly crossed zero and `baryRef` remained inconclusive. Retained flips were zero. This is a positive server-mode teacher result and meets the goal's student-distillation trigger. OOF result/predictions: `agent2_wave2_dinov2_small_residual_cgf_oof_result.json` and `agent2_wave2_dinov2_small_residual_cgf_oof_predictions.npz`. Locked result/predictions: `agent2_wave2_dinov2_small_locked_rdf11_result.json` and `agent2_wave2_dinov2_small_locked_rdf11_predictions.npz`. L4 jobs `20261227_185213_agent2_w2_dinov2_small_feature_extract_rdf232_rdf11_r3`, `20261227_185908_agent2_w2_dinov2_small_residual_cgf_oof_rdf232` (78.5 seconds), and `20261227_190336_agent2_w2_dinov2_small_locked_rdf11` (17.3 seconds). License note: Hugging Face labels the converted checkpoint Apache-2.0, while the official DINOv2 repository states its upstream model weights use the FAIR Noncommercial Research License; this work remains on the noncommercial research branch.

## Wave 2: Distilled 64x64 five-view student

A depthwise-separable student was trained only against cross-fitted DINO residual targets. Each input combines five RGB square face crops resized to 64x64; the network predicts a 468x3 correction, capped at 1.5 mm and passed through the zero-flip guard. It has 50,443 parameters and the saved compressed weights are 194,269 bytes. Five-fold RDF-232 OOF evaluation (232 subjects, 10,000 paired bootstraps) improved all metrics versus raw CGF-v9: whole RMSE −0.151 mm [−0.179, −0.121], nose −0.140 [−0.189, −0.088], exact 5,023-scan distance −0.349 [−0.374, −0.323], `refRatio` APE −0.839 pp [−0.955, −0.714], and `baryRef` APE −0.250 pp [−0.390, −0.107]. Retained flips: zero.

The final student trained on all RDF-232 teacher OOF targets was then evaluated once on locked RDF-11, without using its targets for training or tuning. On 11 subjects, whole RMSE improved −0.215 mm [−0.393, −0.038], nose −0.231 [−0.430, +0.007], exact scan distance −0.450 [−0.574, −0.313], `refRatio` APE −1.107 pp [−1.437, −0.638], and `baryRef` APE −0.077 pp [−0.771, +0.611]. Whole, exact scan, and native ratio intervals excluded zero; nose and `baryRef` were inconclusive. Retained flips were zero. Locked job `20261227_192126_agent2_w2_dinov2_student_locked_rdf11_r2` completed in 14.7 seconds on L4. Results: `agent2_wave2_dinov2_student_distill_cgf_oof_result.json` and `agent2_wave2_dinov2_student_locked_rdf11_result.json`.

Accuracy, parameter-count, artifact-size, and topology gates pass. The pure TypeScript implementation was compared with the L4 locked outputs: max absolute residual error 3.59e-5 and residual RMSE 5.79e-6. A Node CPU run over the same 11 inputs measured 3.56 ms mean and 3.75 ms p95. Browser timing was not obtained because the browser-control runtime failed to initialize; Node timing does not satisfy the browser-specific latency gate. This remains a research student and is not promoted to the production path.

## Wave 3: SH9 photometric cues and screened mesh residual

Existing canonical RGB/SH9 caches provide an 18-value per-vertex signal: photometric-minus-proxy normal, photo-consistency, albedo, mean RGB, visible-view fraction, and mean SH9 lighting coefficients. A region-wise ridge residual mapper and graph-Laplacian screened smoothing were selected inside four inner subject folds of each five outer RDF-232 folds. Per-fold ridge was 0.1, 0.1, 0.01, 0.01, 0.1; all selected gamma 1 and beta 0.05. Residuals were capped at 1.5 mm and passed through the canonical triangle guard.

| RDF-232 outer OOF metric | Raw CGF-v9 | SH9 + screened residual | Paired delta [95% CI] |
|---|---:|---:|---:|
| Whole RMSE, mm | 6.085 | 5.941 | −0.144 [−0.175, −0.113] |
| Nose RMSE, mm | 2.663 | 2.534 | −0.129 [−0.186, −0.071] |
| Predicted vertex to exact 5,023-scan triangle RMS, mm | 5.376 | 5.035 | −0.340 [−0.368, −0.313] |
| `refRatio` APE, % | 10.571 | 9.746 | −0.825 [−0.991, −0.660] |
| `baryRef` APE, % | 4.695 | 4.551 | −0.144 [−0.322, +0.034] |

All intervals use 10,000 paired subject-bootstrap resamples; four metrics improved and `baryRef` remained inconclusive. Mean predicted `tgtRatio` changed 1.12153 to 1.10732; mean `refRatio` was 1.03692 and mean `baryRef` was 1.10613. The final candidate retained zero flips. Locked RDF-11 used fixed modal ridge 0.1, gamma 1 and beta 0.05, fit only on RDF-232. On 11 subjects, whole RMSE changed −0.171 mm [−0.334, −0.009], nose −0.147 [−0.380, +0.112], exact scan −0.371 [−0.497, −0.238], `refRatio` APE −1.153 pp [−1.606, −0.620], and `baryRef` APE +0.059 [−0.722, +0.817]. Mean predicted `tgtRatio` changed 1.15248 to 1.13892; mean `refRatio` was 1.04221 and mean `baryRef` was 1.11794. Retained flips were zero.

This is evidence for an SH9 cue-driven residual mapper with screened graph smoothing, not a full dense Poisson normal integration or a production change. Results: `agent2_wave3_shading_residual_cgf_oof_result.json` and `agent2_wave3_shading_locked_rdf11_result.json`; L4 jobs `20261227_193817_agent2_wave3_shading_residual_oof` (113.6 seconds) and `20261227_194205_agent2_wave3_shading_locked_rdf11` (14.2 seconds).

## Wave 5: Existing fixed-camera quality stress result (partial scope)

The cached exact fifth-view replay covers 11 locked identities and a 24-camera fixed pool. Its synthetic quality-heterogeneous regime injects landmark jitter and far-side attenuation into four extreme-yaw candidates per subject, then replays exact `fuseShape` and frozen CGF-v5 Stage1/Full. This is not a 30-frame continuous phone sweep, and the artifact does not record a verifiable GPU name; retain it as prior fixed-camera evidence rather than a completed Wave 5 L4 sweep.

In the frozen CGF-v5-Full result, the combined active policy selected zero corrupted candidates, while max-yaw spread selected a corrupted candidate for all 11 subjects. However, combined minus max-yaw whole RMSE was +0.364 mm [−0.055, +0.805], nose +0.319 [+0.023, +0.637], exact scan −0.078 [−0.512, +0.408], tip projection +0.749 [−0.567, +2.009], and `baryRef` APE +0.542 [−0.272, +1.387]. The quality-aware policy avoided the synthetic degradations, but it did not establish a net accuracy win over max-yaw. The current capture guidance already downweights low sharpness, occlusion-free and perspective-quality scores and has a six-case test file; no new browser selector is promoted from this cached replay. Source evidence: `artifacts/paper_studies/active_nbv_v5_exact_replay.json`. The requested 30-frame realistic L4 sweep remains open.

## Wave 6: DINO student plus SH9 Pareto blend

A convex blend of the independently cross-fitted DINO student and SH9 corrections was swept at shading weights 0, 0.25, 0.5, 0.75 and 1. The whole-RMSE OOF objective selected 0.5; at that point whole RMSE delta was −0.157 mm [−0.185, −0.129] and exact scan delta −0.349 [−0.372, −0.325] across 232 subjects (10,000 paired bootstrap resamples). The endpoints were DINO only and SH9 only; retained flips were zero for every blend.

The selected 50/50 blend was tested once on locked RDF-11, with the blend weight fixed from RDF-232. Versus raw CGF-v9, whole RMSE improved −0.201 mm [−0.364, −0.040], nose −0.205 [−0.411, +0.042], exact scan −0.412 [−0.531, −0.286], `refRatio` APE −1.130 pp [−1.484, −0.658], and `baryRef` APE −0.009 [−0.751, +0.700]. Mean predicted `tgtRatio` changed 1.15248 to 1.13916; mean `refRatio` was 1.04221 and `baryRef` 1.11794. Retained flips were zero.

Direct paired locked comparisons did not show a consistent Pareto win over the DINO student: hybrid-minus-student exact scan was +0.039 mm [+0.003, +0.092], while whole, nose and both ratio intervals crossed zero. Hybrid-minus-SH9 exact scan was −0.041 mm [−0.094, −0.003], with the other four intervals crossing zero. Do not promote the blend over the DINO student. Results: `agent2_wave6_student_shading_pareto_result.json` and `agent2_wave6_student_shading_pareto_locked_comparison.json`; L4 job `20261227_195028_agent2_wave6_student_shading_pareto` (77.1 seconds).

## Wave 7: Conformal per-vertex error heatmap calibration

Five leave-one-view-out B0 meshes supplied per-vertex coordinate spread, median absolute spread, maximum displacement and B0 coordinates. An L4 ridge model predicted CGF-v9 per-vertex absolute error in log space. Each outer RDF-232 fold separated proper-training subjects from calibration subjects; calibration used the per-subject 90th percentile residual across vertices, and outer-heldout subjects measured whether at least 90% of their vertices fell below the resulting bounds. Across 232 OOF subjects, mean vertex coverage was 96.42% [95.84%, 96.95%], and 93.10% [89.66%, 96.12%] of subjects reached at least 90% per-vertex coverage.

The final calibrator was fit/calibrated using RDF-232 only and tested on 11 locked RDF-11 identities. Mean vertex coverage was 95.51% [93.71%, 97.03%]; 10/11 subjects met the 90% threshold (subject-bootstrap 95% CI 72.73%–100%). Mean calibrated marginal upper bound was 13.64 mm [13.27, 14.02], compared with mean actual per-vertex error 4.98 mm [4.21, 5.84], so the heatmap is conservative. The more stringent simultaneous whole-mesh bound averaged 34.95 mm and covered all 11 subjects. The uncertainty signal did not alter meshes; RDF-232 and RDF-11 baseline orientation flips were both zero. This calibrates risk only and does not improve geometry. Results: `agent2_wave7_conformal_surface_uncertainty_result.json` and `agent2_wave7_conformal_surface_uncertainty_predictions.npz`; successful L4 job `20261227_200028_agent2_wave7_conformal_surface_uncertainty_r2` (9.6 seconds). The first run's simultaneous bound was about 35 mm; the revised grouped marginal target was added to make the per-vertex output more useful.

## Wave 2: Depth Anything V2 Small aligned ray correction (rejected)

RGB-only relative maps were aligned per view to cached B0 ray geometry with a robust affine scale/shift fit on rigid upper-face points. Five-ray vertex corrections were capped at 1.5 mm and each candidate was passed through the exact orientation-flip guard before fold-training model selection. All five folds selected gamma 0 because every nonzero correction increased training whole RMSE. The OOF candidate therefore equals raw B0: all paired whole/nose/exact-scan/`refRatio`/`baryRef` deltas are 0.000, each 95% CI is `[0, 0]` (10,000 paired subject bootstrap resamples), and retained flips are 0. No depth improvement was demonstrated; do not distill this correction. Result and predictions are `agent2_wave2_depth_align_consensus_oof_result.json` and `agent2_wave2_depth_align_consensus_oof_predictions.npz`. Job `20261227_182646_agent2_w2_depth_align_consensus_oof_rdf232_r8` ran on NVIDIA L4 and completed in 47.6 seconds. Three earlier scorer failures were resolved: repeated NPZ decompression, batched solve shape, and zero-flip-only gamma selection.
# Wave 5 update — synthetic 30-frame selector replay (2026-12-27)

On the Colab Pro L4 worker, I sampled a smooth 30-step yaw path from each of 24 fixed RealDenseFace validation photographs for the 11 locked RDF-11 identities. I applied scale variation and five blur spikes and ran the real MediaPipe FaceLandmarker on all attempted frames: 326/330 were detected (subject 2 had 26/30; the other ten had 30/30). This is synthetic temporal resampling of multi-camera still photos, not real phone video; it does not model real blink/micro-expression sequences. The camera poses mapped the synthetic trajectory to source photos and were not passed to the selector.

The greedy quality-weighted D-optimal selector was compared with five evenly spaced detected frames. Both selections were replayed through the read-only production `fuseShape` implementation with the Thai profile prior. On 11 subjects, determinant minus uniform whole-face RMSE was −0.172 mm [−1.007, +0.628], and nose RMSE was −0.324 mm [−0.918, +0.195]. Both are 10,000-resample paired subject-bootstrap 95% CIs and both cross zero. Uncorrected output had 300 versus 302 triangle orientation reversals relative to the registered target, so neither output satisfies the zero-flip gate. No selector helper is promoted to `captureGuidance.ts`.

The run uses the L4 worker environment; MediaPipe logged its CPU accelerator, and exact `fuseShape` ran in Node. This is not a GPU-throughput claim. The experiment also does not include frozen CGF-v5 Stage1/Full inference, real phone video, or local burst fusion. Wave 5 therefore remains partial. Reproducible code is `research/agent2_wave5_video_sweep.py`; result is `artifacts/agent2_colab_explorer/agent2_wave5_video_sweep_result.json`; successful L4 job is `20261227_203500_agent2_wave5_30frame_sweep_l4_r6` (33.5 seconds).



## Wave 5: RDF-232 30-frame sweep and topology-gated selector (2026-12-27)

Expanded the small validation pilot to the 232-subject RealDenseFace training cohort, using 1,670 source photographs from the fixed multi-camera captures. Each subject had a synthetic 30-step yaw path, scale variation, five blur spikes and three synthetic eye-line occlusions. MediaPipe detected 6,901/6,960 frames. Camera calibration was used only to map the trajectory to source photos and was absent from selector inputs. This is temporal resampling of real fixed-camera photographs, not a rendered scan or actual smartphone video.

Compared five evenly spaced detected frames with a greedy quality-weighted D-optimal selector, then replayed each set through exact production `fuseShape`. On RDF-232, unguarded determinant-minus-uniform deltas were −0.327 mm whole-face RMSE [−0.465, −0.184] and −0.441 mm nose RMSE [−0.627, −0.257] (10,000 paired subject-bootstrap resamples). Uncorrected meshes had 6,544 and 6,551 target-relative triangle reversals.

Both selectors then passed through the existing local Jacobian topology guard against each subject's cached B0 baseline; target labels were not used by the guard. All 464 retained predictions had zero flips. Guarded determinant-minus-uniform deltas were −0.349 mm whole-face RMSE [−0.508, −0.194] and −0.434 mm nose RMSE [−0.625, −0.248]. Mean displacement retention was 94.57% for determinant selection and 95.06% for uniform. This is a significant train-cohort result, but it is not an OOF learned-model result.

A locked RDF-11 simulation used the same detector, transforms, selector and guard on 24 fixed views per subject. It detected 328/330 frames and retained zero flips across all 22 meshes. Guarded determinant-minus-uniform deltas were +0.337 mm whole-face [−0.495, +1.168] and +0.035 mm nose [−0.708, +0.574], both inconclusive. Do not promote the selector. Local burst fusion, frozen CGF-v5 inference, actual phone video, and exact 5,023-scan surface distance remain untested. MediaPipe logged its CPU accelerator; topology guarding used the L4 GPU.

Evidence: `artifacts/agent2_colab_explorer/agent2_wave5_rdf232_sweep_result.json` and `agent2_wave5_rdf232_topology_guard_result.json`; locked result `agent2_wave5_rdf11_locked_guarded_result.json`. L4 jobs: `20261227_210503_agent2_wave5_rdf232_30frame_sweep` (338 s), `20261227_211227_agent2_wave5_rdf232_topology_guard_score` (completed), and `20261227_211531_agent2_wave5_rdf11_locked_sweep_guarded_r2` (32 s).


## Wave 13: External 3DWF and single-pass runtime validation (2026-12-27)

Evaluated the fixed single-pass half-strength transform on 92 evaluation-only 3DWF identities. No parameters were fit or tuned on 3DWF. Exact default-prior `fuseShape` with perspective off reproduced cached B0 exactly. Relative to B0, mean symmetric sampled mesh/point-cloud distance decreased from 11.499% IOD to 11.146% IOD: −0.353 percentage points [−0.392, −0.314], paired subject bootstrap with 10,000 resamples. The B0-relative topology guard saw 18 candidate flips and retained zero; mean displacement retention was 99.74%.

One-pass JavaScript, including iris-distance estimation, measured across 92 subjects on the Colab L4 host at p50 69.09 ms, p95 81.44 ms, and max 109.75 ms. This clears the 95 ms p95 research budget in this Node/Vite host measurement. It is not browser or mobile-device timing, and the maximum exceeds 95 ms. Result: `agent2_wave13_3dwf_singlepass_half_result.json`; code: `research/agent2_wave13_3dwf_singlepass_half_l4.py`; successful L4 job `20261227_223854_agent2_wave13_3dwf_singlepass_half_strength_external_r3` (42.63 s). This remains research-only; no product code changed.

## Wave 14: View-count and controlled input-quality robustness (2026-12-27)

Ran the fixed single-pass half-strength iris-distance perspective transform through exact default-prior `fuseShape` on all 10, 10, 5, and 1 possible subsets of 2, 3, 4, and 5 views respectively. The three cohorts were RDF-232 (232 subjects), locked RDF-11 (11 subjects), and evaluation-only 3DWF (92 subjects). The correction strength was unchanged and no fit or tuning used RDF-11 or 3DWF. All outputs used the existing cached-production-B0 local-Jacobian guard; every final off/candidate mesh had zero retained flips.

Quality robustness used independent isotropic x/y landmark jitter at 0.5, 1, and 2 px standard deviation on all five views. This is a controlled landmark-input stress proxy, not rendered blur, real video, or a calibrated detector-error model. Candidate and baseline used the same jittered inputs. Paired intervals below resample subjects 10,000 times; for view-count groups, all subset outputs are averaged within subject before bootstrap.

### RDF-232 five-fold research cohort and locked RDF-11

All entries are candidate-minus-perspective-off deltas with paired subject-bootstrap 95% CIs. Whole/nose/exact-scan units are mm; `refRatio` and `baryRef` entries are percentage points. Exact 5,023-scan distance was scored for the full five-view case and the three quality-stress cases.

| Cohort / condition | Whole RMSE | Nose RMSE | Exact scan | `refRatio` APE | `baryRef` APE |
|---|---:|---:|---:|---:|---:|
| RDF-232 / 2 views | -0.461 [-0.512, -0.409] | -0.163 [-0.231, -0.094] | — | -0.901 [-1.030, -0.769] | -0.143 [-0.280, -0.005] |
| RDF-232 / 3 views | -0.769 [-0.818, -0.723] | -0.557 [-0.644, -0.471] | — | -1.024 [-1.158, -0.884] | -0.378 [-0.524, -0.233] |
| RDF-232 / 4 views | -0.811 [-0.859, -0.761] | -0.588 [-0.695, -0.481] | — | -1.034 [-1.175, -0.889] | -0.437 [-0.593, -0.283] |
| RDF-232 / 5 views | -0.799 [-0.849, -0.747] | -0.538 [-0.675, -0.399] | -0.998 [-1.060, -0.937] | -1.059 [-1.210, -0.908] | -0.461 [-0.631, -0.285] |
| RDF-232 / 0.5px jitter | -0.803 [-0.855, -0.752] | -0.540 [-0.678, -0.401] | -1.002 [-1.064, -0.940] | -1.065 [-1.215, -0.907] | -0.471 [-0.647, -0.294] |
| RDF-232 / 1px jitter | -0.795 [-0.849, -0.744] | -0.521 [-0.658, -0.382] | -1.000 [-1.064, -0.939] | -1.068 [-1.217, -0.913] | -0.472 [-0.651, -0.289] |
| RDF-232 / 2px jitter | -0.792 [-0.848, -0.736] | -0.521 [-0.668, -0.371] | -1.003 [-1.067, -0.942] | -1.087 [-1.246, -0.928] | -0.472 [-0.650, -0.293] |
| RDF-11 / 2 views | -0.372 [-0.639, -0.050] | -0.283 [-0.607, +0.060] | — | -1.027 [-1.413, -0.641] | +0.109 [-0.480, +0.624] |
| RDF-11 / 3 views | -0.598 [-0.847, -0.298] | -0.631 [-1.063, -0.204] | — | -1.194 [-1.766, -0.667] | -0.319 [-0.912, +0.243] |
| RDF-11 / 4 views | -0.881 [-0.969, -0.784] | -0.800 [-1.214, -0.391] | — | -1.236 [-1.823, -0.707] | -0.486 [-1.255, +0.229] |
| RDF-11 / 5 views | -0.842 [-0.944, -0.736] | -0.718 [-1.285, -0.143] | -1.056 [-1.184, -0.925] | -1.240 [-1.804, -0.724] | -0.509 [-1.287, +0.259] |
| RDF-11 / 0.5px jitter | -0.828 [-0.944, -0.707] | -0.671 [-1.240, -0.104] | -1.050 [-1.183, -0.913] | -1.243 [-1.788, -0.736] | -0.507 [-1.272, +0.223] |
| RDF-11 / 1px jitter | -0.835 [-0.939, -0.725] | -0.728 [-1.248, -0.180] | -1.053 [-1.187, -0.919] | -1.296 [-1.921, -0.724] | -0.394 [-1.273, +0.442] |
| RDF-11 / 2px jitter | -0.794 [-0.908, -0.680] | -0.608 [-1.258, +0.032] | -1.055 [-1.187, -0.909] | -1.327 [-2.076, -0.627] | -0.438 [-1.436, +0.464] |

RDF-232 shows significant whole, nose, and `refRatio` gains for every subset size; `baryRef` at two views is close to zero but its interval remains below zero. RDF-11 shows whole and `refRatio` gains at every count; nose and `baryRef` are inconclusive at two views, and `baryRef` remains inconclusive at 3–5 views. At 0.5–2px synthetic jitter, all three RDF-232 whole/nose/scan/reference-ratio intervals exclude zero; RDF-11 whole/scan/reference-ratio also exclude zero, while its `baryRef` intervals cross zero.

### External 3DWF surface check

For each fixed subset of view indices, symmetric sampled mesh-to-native-point-cloud surface distance improved on all 92 evaluation-only identities. The ranges below summarize the distinct subset estimates; each fixed subset has its own 10,000-resample paired subject-bootstrap CI, and every upper CI bound is below zero. These ranges are descriptive across subsets, not a pooled subject-level CI.

| Views | Fixed subsets | Delta range, percentage points IOD |
|---:|---:|---:|
| 2 | 10 | -0.235 to -0.096 (all 10 upper CI bounds < 0; max upper -0.056) |
| 3 | 10 | -0.328 to -0.211 (all 10 upper CI bounds < 0; max upper -0.176) |
| 4 | 5 | -0.366 to -0.272 (all 5 upper CI bounds < 0; max upper -0.233) |
| 5 | 1 | -0.353 to -0.353 (all 1 upper CI bounds < 0; max upper -0.314) |

With all five views, external surface error changed −0.353 pp IOD [−0.392, −0.314]. Under 0.5, 1, and 2px jitter it changed −0.358 [−0.399, −0.318], −0.368 [−0.411, −0.326], and −0.414 [−0.461, −0.366] pp IOD respectively. Across all configurations and cohorts there were 11,917 off-baseline and 12,721 candidate pre-guard flips; the guard retained zero. Mean displacement retention ranged from 97.95% to 98.76% on RDF and was 98.53% for 3DWF candidate meshes.

The JavaScript timing logged here covers both the perspective-off baseline fusion and candidate fusion for each comparison row: p50 83.42 ms and p95 137.75 ms. It is not a single-candidate production latency. Wave 13 measured the one-pass candidate alone at 69.09 ms p50 and 81.44 ms p95 on the same Node/Vite L4 host; browser/mobile timing remains unmeasured.

Result: `agent2_wave14_viewcount_quality_result.json`; code: `research/agent2_wave14_viewcount_quality_l4.py`; successful L4 job `20261227_230422_agent2_wave14_viewcount_quality_robustness_r1` (1,157.89 s). The initial attempt completed the expensive scoring but failed in final aggregation because condition tags were unique per subject; the retry corrected shared tags and included the scorer-required B0 baseline. No product code changed.

## Wave 15: Nested selection of robust iris-distance shrinkage (2026-12-27)

Tested per-view iris-distance shrinkage before the one-pass half-strength perspective correction. For each subject, each estimate `d_i` was blended toward the median of five estimates: `(1−alpha)*d_i + alpha*median(d)`, with alpha in `{0, .25, .5, .75, 1}`. The result was doubled before exact default-prior `fuseShape`. RDF-232 used five subject-group folds; each fold chose alpha using only its training subjects and required paired-bootstrap upper bounds below zero for whole, nose and exact 5,023-scan error.

All five folds selected **alpha=0**, so shrinkage toward a shared distance did not improve on the independent per-view estimates. Fold-specific OOF deltas below are whole/nose/exact scan in mm and reference/barycentric APE in percentage points:

| Alpha | Whole RMSE | Nose RMSE | Exact scan | `refRatio` APE | `baryRef` APE |
|---:|---:|---:|---:|---:|---:|
| 0 | -0.799 [-0.851, -0.746] | -0.538 [-0.674, -0.401] | -0.998 [-1.061, -0.937] | -1.059 [-1.209, -0.904] | -0.461 [-0.634, -0.280] |
| 0.25 | -0.792 [-0.842, -0.741] | -0.539 [-0.676, -0.400] | -0.991 [-1.052, -0.930] | -1.022 [-1.167, -0.870] | -0.446 [-0.617, -0.277] |
| 0.5 | -0.786 [-0.838, -0.737] | -0.538 [-0.675, -0.401] | -0.987 [-1.048, -0.927] | -0.991 [-1.134, -0.846] | -0.432 [-0.595, -0.266] |
| 0.75 | -0.782 [-0.832, -0.731] | -0.536 [-0.674, -0.393] | -0.985 [-1.045, -0.926] | -0.964 [-1.104, -0.824] | -0.419 [-0.578, -0.257] |
| 1 | -0.778 [-0.828, -0.727] | -0.532 [-0.674, -0.387] | -0.984 [-1.045, -0.925] | -0.942 [-1.076, -0.806] | -0.408 [-0.565, -0.245] |

The final modal fold choice (alpha=0) was evaluated once on locked RDF-11 and once on evaluation-only 3DWF. RDF-11 changes were −0.842 mm whole RMSE [−0.947, −0.736], −0.718 mm nose [−1.278, −0.140], −1.056 mm exact scan [−1.187, −0.924], and −1.240 pp `refRatio` APE [−1.798, −0.711]. `baryRef` changed −0.509 pp [−1.288, +0.242] and remains inconclusive. Mean predicted `tgtRatio` changed 1.17253 to 1.15934 (RDF-11) and 1.14669 to 1.13198 (RDF-232); these are separate from reference and barycentric APE.

On external 3DWF, alpha=0 improved mean symmetric surface distance by −0.353 pp IOD [−0.392, −0.314] over 92 identities. Increasing shrinkage monotonically reduced that external gain through alpha=1 (−0.339 pp [−0.378, −0.300]); 3DWF was not used to select alpha. Every alpha had zero retained flips after B0 guarding. At alpha=0, pre-guard flips were 143 RDF-232, 13 RDF-11 and 18 3DWF; mean displacement retention was 99.32%, 98.87% and 99.74%.

Selected-alpha JavaScript timing, including iris-distance estimation and one `fuseShape` call, was p50 68.53 ms and p95 69.98 ms on the Colab L4 Node/Vite host (232 RDF-232 subjects). This is not browser/mobile timing. The result supports keeping the Wave 12 per-view distances as-is; it does not justify added shrinkage logic or a product change.

Result: `agent2_wave15_distance_shrinkage_result.json`; code: `research/agent2_wave15_distance_shrinkage_l4.py`; successful L4 job `20261227_233017_agent2_wave15_nested_distance_shrinkage` (210.94 s).

## Wave 16: Nested MAD winsorization of iris-distance outliers (2026-12-27)

Tested whether clipping only outlying per-view iris-distance estimates helps more than Wave 15 median shrinkage. For each five-view subject, computed the median distance and median absolute deviation (MAD), then evaluated `d_i` clipped to `median(d) ± k*MAD(d)` at `k ∈ {1, 1.5, 2, 3}`, plus an unmodified per-view control. Each value was doubled before the one-pass perspective lift. Five RDF-232 subject-group folds selected `k` using only their training subjects and a strict paired-bootstrap upper-CI gate below zero for whole, nose, and exact scan error.

All five folds selected **no clipping** (`k=none`). The unmodified candidate remains the best training whole-face error; winsorization slightly attenuated the improvement. All candidate meshes were topology guarded with zero retained flips.

| MAD cap | Whole RMSE | Nose RMSE | Exact scan | `refRatio` APE | `baryRef` APE |
|---:|---:|---:|---:|---:|---:|
| 1.0 | -0.788 [-0.838, -0.737] | -0.538 [-0.676, -0.400] | -0.988 [-1.049, -0.928] | -1.006 [-1.149, -0.858] | -0.436 [-0.602, -0.263] |
| 1.5 | -0.793 [-0.843, -0.742] | -0.540 [-0.678, -0.401] | -0.993 [-1.054, -0.932] | -1.029 [-1.176, -0.876] | -0.446 [-0.616, -0.274] |
| 2.0 | -0.795 [-0.847, -0.745] | -0.541 [-0.677, -0.406] | -0.995 [-1.057, -0.934] | -1.038 [-1.187, -0.885] | -0.449 [-0.619, -0.275] |
| 3.0 | -0.797 [-0.848, -0.746] | -0.540 [-0.675, -0.401] | -0.997 [-1.058, -0.936] | -1.048 [-1.198, -0.896] | -0.456 [-0.627, -0.281] |
| none | -0.799 [-0.851, -0.746] | -0.538 [-0.675, -0.399] | -0.998 [-1.061, -0.937] | -1.059 [-1.207, -0.907] | -0.461 [-0.636, -0.281] |

The selected no-clipping rule was evaluated once on locked RDF-11: whole RMSE −0.842 mm [−0.944, −0.735], nose −0.718 [−1.279, −0.154], exact scan −1.056 [−1.181, −0.924], `refRatio` APE −1.240 pp [−1.798, −0.725], and `baryRef` APE −0.509 pp [−1.290, +0.245] (inconclusive). Mean predicted `tgtRatio` was 1.15934 versus 1.17253 for B0. External evaluation-only 3DWF also supported the unmodified per-view estimate: no clipping improved surface distance −0.353 pp IOD [−0.392, −0.314]; all clipped settings were similarly close, with no clear additional gain. Final flips were zero on RDF-232, RDF-11, and 3DWF.

No-clipping one-pass JavaScript timing, including iris-distance estimation, measured p50 68.50 ms and p95 70.17 ms across RDF-232 on the Colab L4 Node/Vite host. This is not browser/mobile timing. No added clipping rule or product change is justified.

Result: `agent2_wave16_mad_distance_result.json`; code: `research/agent2_wave16_mad_distance_l4.py`; successful L4 job `20261227_233848_agent2_wave16_nested_mad_distance_winsorization` (211.67 s).

## Wave 17: Bilateral iris-distance blend

Five RDF-232 subject-group folds selected β=0 in every fold when blending the two-eye harmonic distance toward the arithmetic mean of per-eye distances (β ∈ {0,.25,.5,.75,1}). Thus the existing Wave 12 estimate remains best. RDF-232 β=0 whole/nose/exact-scan deltas were −0.799/−0.538/−0.998 mm; locked RDF-11 −0.842/−0.718/−1.056 mm; external 3DWF surface distance −0.353 pp IOD. RDF-11 `baryRef` CI crossed zero. Every cohort had zero final flips. Host p95 was 70.31 ms (Node/Vite on L4; browser/mobile unmeasured). Research only; no production change. Job: `20261227_234727_agent2_wave17_bilateral_iris_distance`; code and detailed metrics are in `agent2_wave17_bilateral_iris_l4.py` and `agent2_wave17_bilateral_iris_result.json`.

## Wave 18: More-open-eye distance fallback

All five RDF-232 subject folds selected β=1, using the per-view iris-distance estimate from the eye with larger eyelid aperture. OOF deltas vs B0: whole −0.814 mm [−0.866, −0.762], nose −0.523 [−0.661, −0.384], exact scan −1.023 [−1.086, −0.960], `refRatio` −1.088 pp [−1.240, −0.929], `baryRef` −0.471 pp [−0.644, −0.287]. Locked RDF-11 showed corresponding whole/nose/scan deltas −0.846/−0.712/−1.060 mm; `baryRef` remained inconclusive. External evaluation-only 3DWF surface distance was −0.355 pp IOD [−0.395, −0.315]. Zero final flips; L4 Node/Vite p95 70.56 ms, browser/mobile unmeasured. Research only. Job `20261227_235534_agent2_wave18_eye_open_fallback`; detailed result and script: `agent2_wave18_bilateral_iris_result.json`, `agent2_wave18_eye_open_fallback_l4.py`.

## Wave 19: Aperture-disagreement-weighted fallback

All five RDF-232 folds chose maximum disagreement weighting (β=1), where per-view fallback strength is scaled by normalized left/right eyelid-aperture difference. OOF whole/nose/exact-scan deltas were −0.800/−0.537/−0.999 mm. This is weaker than Wave 18’s ungated full fallback (−0.814/−0.523/−1.023 mm); the disagreement weighting did not add value. Locked RDF-11 `baryRef` remained inconclusive. External 3DWF delta was −0.353 pp IOD [−0.392, −0.314], slightly weaker than Wave 18. Zero final flips; L4 Node/Vite p95 70.63 ms; browser/mobile unmeasured. Research only. Job `20261228_000139_agent2_wave19_aperture_disagreement`; details in `agent2_wave19_aperture_disagreement_result.json` and `agent2_wave19_aperture_disagreement_l4.py`.

## Wave 20: Condition-selected subsets with Wave 18 correction

Condition-number-selected three/four-view subsets from five uncalibrated views; then compared Wave 18 β=1 correction to perspective-off fusion on the identical selected views. RDF-232 whole/nose/scan deltas were −1.317/−1.684/−1.229 mm (3 views) and −1.387/−1.771/−1.300 mm (4 views); RDF-11 whole/nose/scan also improved, with ratio caveats in the full report. External 3DWF surface deltas were −0.322 and −0.336 pp IOD. Zero final flips. This does not compare condition selection to random/uniform selection or the full five-view corrected result, so selector utility is not established. Job `20261228_000940_agent2_wave20_condition_selector_fallback`; see detailed result and script.

## Wave 21: Condition selector vs random and full-five reference

Condition-selected 3/4-view subsets with the Wave 18 correction were compared to deterministic random subsets of equal size and the corrected full-five reference. On RDF-232, condition minus random whole/scan error was +0.536/+0.906 mm for 3 views and +0.243/+0.408 mm for 4 views (all CIs above zero): condition selection was worse on these metrics. It was also worse than full five views in whole/nose/scan. Locked RDF-11 had the same direction with broader uncertainty. External 3DWF favored condition selection over random at 3 views (−0.096 pp IOD) but not clearly at 4 views; condition subsets were comparable to full-five externally. Zero final flips. Do not promote the geometric selector. Job `20261228_001517_agent2_wave21_selector_comparison`; full paired metrics in `agent2_wave21_selector_comparison_result.json`.

## Wave 22: Eye-quality-weighted selector

Quality-weighted D-optimal subset selection improved RDF-232 whole/scan over geometry-only, but did not beat random significantly and remained worse than full five views. Locked RDF-11 did not establish superiority. External 3DWF significantly favored random over quality at 3 views and favored full five over quality at both counts. Zero final flips. The eye-openness/agreement proxy is not calibrated and is not promoted. Job `20261228_002321_agent2_wave22_quality_condition_selector`; result and script contain the paired details.

## Wave 23: Unweighted D-optimal selector

D-optimal and geometry-only condition selected identical subsets for every identity. On RDF-232, D-optimal minus random whole/scan error was +0.510/+0.856 mm at 3 views and +0.198/+0.448 mm at 4 views. Both were worse than full five views on whole/nose/scan. Locked RDF-11 scan also favored random; external 3DWF was borderline at 3 views and inconclusive at 4. Zero final flips. No promotion. Job `20261228_003219_agent2_wave23_doptimal_selector`; detailed result in `agent2_wave23_doptimal_selector_result.json`.

## Wave 24: 30-frame synthetic sweep with Wave 18 eye fallback

Recovered iris landmarks by rerunning MediaPipe on Wave 5’s exact selected frames; first-468 landmark parity was exactly 0.0 px. With the Wave 18 eye-distance fallback, condition-selected views on RDF-232 beat uniform by −2.503/−2.438/−1.989 mm whole/nose/scan; determinant views beat uniform on nose/scan but not whole. Locked RDF-11 intervals crossed zero for condition vs uniform across all listed metrics. External fixed-five 3DWF surface distance improved −0.355 pp IOD. All 1,642 final meshes had zero flips. Sweep is synthetic, not phone video; MediaPipe CPU, topology/scan on L4 CUDA. No promotion before stronger locked and real-video evidence. Jobs: `20261228_010214_agent2_wave24_temporal_sweep_eye_fallback_r3`, `20261228_011039_agent2_wave24_sweep_finalize`.

## Waves 33–34: Public dataset-source audit

Wave 33 queried eight GitHub search phrases, inspected five trees, and manually reviewed four candidates. No candidate met paired RGB, registered-scan, rights, and five-view criteria. Wave 34 checked CRBP project/DOI/DataPort response metadata from Colab L4: all three landing pages returned HTTP 200, while a Bosphorus source URL failed DNS. No response body or dataset payload was read. CRBP remains unqualified because source rights and actual file access were not established. These are dataset-discovery audits, not accuracy experiments; **no model improvement was demonstrated**. Reports: `docs/AGENT2_WAVE33_GITHUB_DATASET_AUDIT.md`, `docs/AGENT2_WAVE34_CRBP_ACCESS_AUDIT.md`.

## Wave 35: Figshare metadata search

Eight public API queries returned 161 unique records; 30 details were inspected. No eligible paired RGB and registered-scan cohort was found. Face-related hits were paper-only, figure-only, or fetal mesh data without public ultrasound images. No payload was downloaded and no model was trained or evaluated. **No model improvement was demonstrated.** See `docs/AGENT2_WAVE35_FIGSHARE_DATASET_AUDIT.md`.

## Wave 36: Source rights and dataset suitability

DAD-3DHeads is manually gated with institutional-email and restrictive noncommercial/no-sharing terms; its fitted FLAME annotation does not provide independent scan truth for the full image cohort. The structured-light Figshare article has no attached files. A CMU moving-camera cohort looks protocol-relevant (100 subjects, 200 iPhone X sequences, 10 Artec Eva scan subjects), but access URL and dataset license are not yet verified. No payloads accessed. No model improvement demonstrated. See `docs/AGENT2_WAVE36_SOURCE_RIGHTS_AUDIT.md`.

## Wave 37: CMU cohort distribution trace

GitHub author-account and repository search found no official data link in the 11 inspected relevant trees. The thesis/source repository is code and figures; a similarly named repo is an unrelated photometric-stereo implementation. The CMU cohort remains a promising 10-scan, 100-subject lead with no verified download path or dataset license. No payload accessed; no model improvement demonstrated. See `docs/AGENT2_WAVE37_CMU_DATASET_DISTRIBUTION_AUDIT.md`.

## Wave 38: CMU archive search

No direct deposit was found through queried DataCite, Zenodo and Figshare metadata. One DataCite query failed with HTTP 500, and broad Zenodo search was noisy; therefore no-deposit status remains provisional. Zero payload downloads, no model experiment. See `docs/AGENT2_WAVE38_CMU_ARCHIVE_SEARCH.md`.

## Wave 39: OOF reliability gate (2026-12-28)

A 68-feature Ridge gate trained with nested subject-grouped RDF-232 folds selected the perspective-on candidate for 183/232 condition-policy subjects. Versus perspective-off, OOF whole/nose/exact-scan deltas were −2.871 [−3.210,−2.543], −2.784 [−3.113,−2.458], and −2.145 [−2.407,−1.885] mm. Versus always-on correction, gate deltas were −0.395 [−0.562,−0.246], −0.369 [−0.541,−0.222], and −0.287 [−0.408,−0.181] mm. Frozen RDF-232 model on locked RDF-11 selected 5/11 and beat off by −1.019/−1.085/−0.769 mm; gate-vs-always-on was −1.815/−1.616/−1.353 mm, all intervals below zero. OOF `refRatioApe` worsened +0.207 [+0.009,+0.423]; `baryRefApe` was inconclusive. Paired subject bootstrap 10,000; zero retained topology flips. Fixed-photo synthetic evidence only, not production CGF-Net or real-video validation; not promoted. Job `20261228_031214_agent2_wave39_oof_reliability_gate_r2`. Full details: `docs/AGENT2_WAVE39_OOF_RELIABILITY_GATE.md`.

## Wave 40: Zero-shot external gate transfer to 3DWF (2026-12-28)

Frozen condition gate trained on RDF-232 selected 0/92 evaluation-only 3DWF subjects. Gated score equaled B0 at 11.4991% IOD. Always-on correction scored 11.1441% IOD (−0.3550 pp vs B0 [−0.3947,−0.3152]); gate minus always-on was +0.3550 pp IOD [+0.3149,+0.3947], favoring always-on. This falsifies gate transfer; no threshold adaptation. Auxiliary symmetric Chamfer/IOD, not exact scan distance. Ten-thousand paired subject bootstrap, zero retained flips (20 candidate raw flips before guard). L4 job `20261228_031956_agent2_wave40_3dwf_gate_transfer`. Research-only, no promotion. Report: `docs/AGENT2_WAVE40_3DWF_GATE_TRANSFER.md`.

## Wave 41: Reliability-gate feature shift (2026-12-28)

RDF-232 OOF gate predicted candidate-benefit for 78.9% of subjects (means −2.481/−2.463/−1.856 mm whole/nose/scan); the frozen gate predicted positive error changes on all 92 3DWF subjects. RDF-trained standardized feature support was severe: mean absolute z 8.87, max 111.98, and every 3DWF subject had at least one feature above 3σ. Largest shift was raw pixel `logFaceScale` (mean |z| 76–108), suggesting image-resolution confounding in this feature definition. Diagnostic only; 3DWF labels were not used. Wave 42 tests resolution-normalized scale. Job `20261228_032402_agent2_wave41_gate_domain_shift`. Details: `docs/AGENT2_WAVE41_GATE_DOMAIN_SHIFT.md`.

## Wave 42: Resolution-normalized face scale ablation (2026-12-28)

Replaced raw pixel log-IOD with log(IOD/image diagonal); all other 67 features and grouped fitting stayed fixed. RDF-232 OOF selected 183/232 and retained Wave39 geometric gains. Locked RDF-11 selected 5/11. 3DWF still selected 0/92; gate-vs-always-on +0.3550 pp IOD [+0.3149,+0.3949], favoring always-on. Mean abs feature z only shifted 8.87→8.51, max 106.18; all subjects remain >3σ on some feature. Reject this single-feature fix. Ten-thousand paired resamples, zero retained flips. Job `20261228_032734_agent2_wave42_normalized_scale_gate`. Report: `docs/AGENT2_WAVE42_NORMALIZED_SCALE_GATE.md`.

## Wave 43: Scale-free gate feature ablation (2026-12-28)

Removed 6 scale and 14 absolute displacement summaries; retained 48 ratios/normalized-z summaries. RDF OOF selected 222/232, beat off on whole/nose/scan, but did not beat always-on (gate-minus-always-on +0.023/+0.015/+0.018 mm; all CIs cross zero). Locked RDF-11 selected 11/11. 3DWF selected 84/92; gate vs B0 −0.3252 pp IOD [−0.3676,−0.2830], but gate vs always-on +0.0298 [+0.0088,+0.0559] pp, favoring always-on. Mean |z| 2.68, max 10.12; all external identities retain at least one feature >3σ. Useful diagnostic, no promotion. Paired bootstrap 10,000; zero retained flips. Job `20261228_033117_agent2_wave43_scale_free_gate`. See `docs/AGENT2_WAVE43_SCALE_FREE_GATE.md`.

## Wave 44: RDF-only support reject option (2026-12-28)

q90/q95/q99 RDF fold-train RMS standardized-support cutoffs accepted 197/232 (84.9%), 209/232 (90.1%), and 219/232 (94.4%) OOF. Each beat off but none beat always-on; q90 gate-minus-always-on was +0.234/+0.211/+0.184 mm whole/nose/scan with CIs above zero, q95/q99 intervals crossed zero. Locked RDF-11 accepted 9/11, 10/11, 11/11. 3DWF mean support 4.235 exceeded all frozen cutoffs, so all 92 were rejected; gate fell back to B0, which was +0.355 pp IOD worse than always-on. Domain alarm only, no accuracy promotion. Ten-thousand paired bootstrap; zero retained flips. Job `20261228_033513_agent2_wave44_support_reject_gate`. See `docs/AGENT2_WAVE44_SUPPORT_REJECT_GATE.md`.

## Wave 45: Robust median/MAD support (2026-12-28)

RMS robust median/MAD support with RDF-only q90/q95/q99 thresholds accepted 200/232, 212/232, 219/232 OOF and 9/11, 10/11, 11/11 locked. q90 gate lost to always-on on whole/nose/exact-scan; q95/q99 intervals crossed zero. All 92 3DWF subjects remained outside every threshold (mean support 4.159 vs cutoff max 2.679), so all fell back to B0 and trailed always-on by about +0.355 pp IOD. No promotion. 10k paired bootstrap; zero retained flips. Job `20261228_033931_agent2_wave45_mad_support_gate`. Report `docs/AGENT2_WAVE45_MAD_SUPPORT_GATE.md`.

## Wave 46: Chamfer/IOD-trained gate (2026-12-28)

Trained a scale-free gate on an RDF symmetric scan Chamfer/IOD approximation. RDF OOF selected 186/232; gate vs always-on +0.0054 pp [−0.0006,+0.0123], inconclusive. Locked RDF-11 selected 8/11; both gate-vs-off and gate-vs-always-on inconclusive. Zero-shot 3DWF selected 13/92: gate beat B0 −0.0490 pp [−0.0782,−0.0237] but lost to always-on +0.3060 pp [+0.2607,+0.3520]. The RDF one-scan/468-target alignment differs from 3DWF five marker scans; metric is an approximation. Ten-thousand paired bootstrap, zero retained flips; no promotion. Job `20261228_034409_agent2_wave46_chamfer_metric_gate`. See `docs/AGENT2_WAVE46_CHAMFER_METRIC_GATE.md`.

## Wave 47: Chamfer gate calibration audit (2026-12-28)

RDF OOF predicted-vs-observed subject Chamfer deltas: r=0.041, sign agreement 54.3%, MAE 0.0834 pp, RMSE 0.1360. On 3DWF, frozen prediction +0.0405 pp vs observed always-on effect −0.3550 pp, bias +0.3955, r=−0.0157, sign agreement 14.1%. Gate is poorly ranked and reverses external mean effect; no threshold rescue or promotion. 3DWF outcomes post-hoc only. Zero retained flips. Job `20261228_034719_agent2_wave47_chamfer_gate_calibration`. Report `docs/AGENT2_WAVE47_CHAMFER_GATE_CALIBRATION.md`.

## Wave 48: 3DWF marker and subject effect (2026-12-28)

Always-on perspective correction improved 90/92 subjects; mean −0.3550 pp IOD [−0.3946,−0.3157]. All five marker-specific paired means improved with CIs below zero. Marker 5 was weakest (−0.1479 pp [−0.2131,−0.0815], 57 wins/35 losses); markers 1–4 were stronger. Surface-to-cloud and cloud-to-surface both improved at each marker. Zero retained flips; no fitting or tuning on external labels. This is auxiliary 3DWF evidence, not phone validation. Job `20261228_035050_agent2_wave48_3dwf_marker_effect`. Details: `docs/AGENT2_WAVE48_3DWF_MARKER_EFFECT.md`.

## Wave 49: Matched marker association audit

Matched target and input marker IDs; counts vary from 3 to 92. Marker 5 normalized IOD ρ=0.086 (n=57, unadjusted p=0.525); pitch ρ=0.264 (p=0.047). Forty-five exploratory comparisons; no causal or accuracy claim. Wave 48 marker-specific rows are invalid due to varying marker order; its subject-average result remains valid. Zero retained flips. Job `20261228_050544_agent2_wave49_marker_signal_retry2`.

## Wave 50: Corrected marker-ID grouping

Markers 1–9 have 92, 84, 75, 84, 57, 31, 26, 8 and 3 subjects. Marker 5 corrected-minus-B0 −0.084 pp IOD [−0.159,−0.006], n=57; marker 9 n=3 is unreliable. Subject-average −0.355 pp, 90/92 improved. Zero retained flips, 10,000 paired subject bootstrap. Replaces invalid Wave 48 marker table. Job `20261228_050729_agent2_wave50_marker_effect_corrected`; details `docs/AGENT2_WAVE50_MARKER_EFFECT_CORRECTED.md`.

## Wave 51: 3DWF comparison with saved frozen CGF-v9

Wave24 correction minus saved CGF-v9 symmetric Chamfer/IOD −1.784 pp [−1.978,−1.586], 86/92 wins, paired subjects. The comparator and Wave24 B0 meshes differ by max 0.32449 coordinate units; inputs and pipelines are not controlled, and cached CGF-v9 identity as current production is unverified. Separate B0 orientation references, zero retained flips. Auxiliary evaluation only; no promotion. Job `20261228_051100_agent2_wave51_cgf_external_comparison_retry1`. Full table: `docs/AGENT2_WAVE51_CGF_EXTERNAL_COMPARISON.md`.

## Wave 52: Baseline and checkpoint provenance

The 3DWF cached comparator and Wave24 input landmarks differ, and B0 meshes differ in all 92 subjects (mean vertex distance 0.01368 native units; max absolute coordinate difference 0.32449). The repository production loader points to v11.2, while Wave51 used saved v9 research weights; Wave51 is not a current-production comparison. Descriptive audit only; no promotion. Job `20261228_051324_agent2_wave52_baseline_provenance`. See `docs/AGENT2_WAVE52_BASELINE_PROVENANCE.md`.

## Wave 53: Common-input configured v11.2 versus correction

On 92 evaluation-only 3DWF subjects, actual configured v11.2 browser entry point and Wave24 correction used the same five RGB views and exact perspective-off B0 (max difference 0); production fallback 0/92. After identical B0-relative topology guarding, correction minus v11.2 −0.2821 pp IOD [−0.3245,−0.2393], 83/92 wins. v11.2 had 29 pre-guard flips, correction 20; both retained zero. Node/Vite on L4, auxiliary Chamfer/IOD, not clinical or phone validation; RDF OOF and mobile performance remain open. No promotion. Job `20261228_051556_agent2_wave53_v112_common_input`. Report `docs/AGENT2_WAVE53_V112_COMMON_INPUT.md`.

## Wave 54: Descriptive static RDF-11 v11.2 comparison

Same five views/RGB and B0, configured v11.2 vs perspective correction, after the same topology guard; 11 subjects, base parity 0, fallback 0, retained flips 0. Correction minus v11.2 whole −0.100 mm [−0.618,+0.373], nose −0.455 [−0.884,−0.024], exact scan −0.177 [−0.679,+0.327]; refRatioApe, baryRefApe and tgtRatio intervals crossed zero. The historical v11.2 audit used RDF-11 for validation/selection, so this is descriptive rather than an independent blind holdout. No promotion. Job `20261228_051938_agent2_wave54_rdf11_static_v112`; see `docs/AGENT2_WAVE54_RDF11_STATIC_V112.md`.

## Wave 55: Guarded v11.2-architecture OOF rerun

Five subject-disjoint folds cover RDF-232 exactly once. Internal stage-relative flip report was zero, but independent B0-relative audit found 216 flips across 80 subjects; guard reduced retained flips to zero (96.47% mean displacement retention). Guarded OOF vs cached original-view B0: whole −4.711 mm [−4.907,−4.515], nose −2.224 [−2.361,−2.090], exact scan −5.914 [−6.117,−5.711], 10,000 paired subject bootstrap. These are research fold reruns, not deployed full-data binary, and no same-view correction comparison has been run. See `docs/AGENT2_WAVE55_V112_OOF_FOLDS.md`.

## Wave 56: RDF common-view parity gate

Replay of the newer RDF-232 raw_l4 detections failed geometric-cache B0 parity for all 232 subjects (max absolute coordinate difference 0.52929; mean 0.04365; tolerance 0.0001). No correction-vs-OOF accuracy result was computed. Cache source traces to original alternative-five and detector landmark files; the source of mismatch remains to be isolated. Job `20261228_053026_agent2_wave56_common_view_replay`; see `docs/AGENT2_WAVE56_COMMON_VIEW_REPLAY.md`.

## Wave 57: Original landmark baseline replay

Original 468-point detector inputs, baseline ordering, Thai prior and first-view weight 1.5 did not reproduce cached B0: 232/232 fail tolerance 1e-4, max coordinate difference 2.55419, mean 0.26596 native units. No correction comparison; iris points absent. Historical/current source or cache provenance needs further investigation. Job `20261228_053315_agent2_wave57_original_baseline_replay`; see `docs/AGENT2_WAVE57_ORIGINAL_BASELINE_REPLAY.md`.

## Waves 58–59: Original RDF baseline recovered

Historical stored B0 equals geometric cache exactly; original records contain 478 points. Wave57 mistakenly truncated them to 468 and its statement that iris points were absent was wrong. Full 478-point replay with historical prior and weights matches cache exactly for 232/232. No correction result yet. Jobs `20261228_053520_agent2_wave58_stored_baseline_provenance`, `20261228_053635_agent2_wave59_original_478_replay`. See `docs/AGENT2_WAVE58_59_BASELINE_RECOVERY.md`.

## Wave 60: Original-view iris correction vs v11.2-architecture OOF

On exact common B0 (max diff 0), correction minus guarded subject-disjoint v11.2 fold predictions: whole +3.906 mm [+3.709,+4.104], nose +1.906 [+1.804,+2.008], exact scan +4.915 [+4.707,+5.127]; refRatioApe +1.330 [+0.907,+1.766], baryRefApe +0.583 [+0.184,+0.989]. All favor OOF; `tgtRatio` raw difference +0.0200 [+0.0159,+0.0242] is not an error measure. 232 subjects, 10k paired bootstrap, zero retained flips (correction 80 pre-guard). No promotion. Job `20261228_053827_agent2_wave60_original_iris_vs_oof`; `docs/AGENT2_WAVE60_ORIGINAL_IRIS_VS_OOF.md`.

---

## 5.3 Agent 4 Ready Modules

# Agent 4 modules

Additive TypeScript engines are under `src/modules_v2/`; no Agent 1 UI or protected CGF source was changed. The capture-to-worker handoff below is five application statements after the imports. The app supplies a `ScanResult` populated from the accepted target captures:

```ts
import { AutoCaptureGate, sampleCaptureFrame } from '../modules_v2/autoCapture';
import { transferableScanCopy } from '../modules_v2/autoCapture/scanTransfer';
import { bakeVertexColors, bakeUvTexture } from '../modules_v2/textureBaker';
import { closedMeshVolumeDelta, evaluateRepeatCapturePairs, registerStableCranium, surfaceChange } from '../modules_v2/scanCompare';
import { exportObj, exportGlb } from '../modules_v2/exporters';
const gate = new AutoCaptureGate();
const event = gate.update(sampleCaptureFrame({ timeMs, width, height, landmarks, rgba, transform }));
const copy = await transferableScanCopy(scan, 2048);
const worker = new Worker(new URL('../modules_v2/autoCapture/reconstructWorker.ts', import.meta.url), { type: 'module' });
worker.postMessage({ id: 1, type: 'reconstruct', scan: copy.scan, engine: 'cgf-net-v10' }, copy.transfer);
```

`sampleCaptureFrame` derives pose from a supplied MediaPipe column-major face transform only when the relevant rotation basis vectors are finite and nondegenerate; a degenerate finite transform falls back to landmark-derived pose. A regression verifies that an all-zero transform cannot turn a side-facing landmark sample into a frontal pose. The function also computes face-oval width in pixels from the MediaPipe face-outline landmarks, eye openness, mouth aperture, smile proxy, face-crop variance-of-Laplacian sharpness and a sampled-luma exposure score that penalizes clipped RGB channels. Sharpness and exposure sampling use a pixel-budgeted stride (`max(2, ceil(sqrt(width*height/40000)))`) with deterministic within-cell jitter. The jitter prevents a repeated sharp texture from lining up with every sample; a regression covers a five-pixel stripe pattern that the fixed grid scored as zero sharpness. The Chromium harness measured 2.0 ms median and 3.6 ms p95 over 60 samples at 2048x1536, with no rAF gap above 16.67 ms. The gate rejects face widths below 80 px and supplied exposure scores below 0.20 by default; configure `minFaceWidthPx` and `minExposureScore` when the camera, detector resolution or lighting requires another threshold. Frames without the optional exposure score remain accepted for compatibility. Landmark-derived fallback pose and expression thresholds and the synthetic exposure heuristic need calibration against the app's detector, camera response and target angles before UI wiring.

`AutoCaptureGate.update(sample)` emits three accepted samples once for each of front, left, right, up and down. Both raw and Kalman-smoothed yaw/pitch must meet target tolerance. The three burst frames must have unique, increasing timestamps and adjacent frames no more than 50 ms apart by default; tests cover bounded 14-29 ms cadence jitter across all five poses. A gap over 100 ms resets both pose filters, stability and burst continuity. Defaults use radian yaw/pitch targets; tune signs to the detector. Keep one gate per scan and reset it between sessions. Gate construction rejects non-finite options, quality scores outside [0,1], non-positive pose/size/frame-gap limits, and negative stability/cooldown durations.

`transferableScanCopy(scan, maxDimension)` is asynchronous. It first validates scan/view structure, RGBA byte counts, finite landmark and transform values, finite pose/quality metadata and paired landmark reference dimensions before allocating downscaled buffers; a regression injects NaN at a landmark index the reconstruction pipeline's sparse usability probe would have skipped, and another rejects a lone frame width without its matching height. It returns a detached-safe copy of each image capped to the requested dimension, copied Float32 landmark/transform buffers, and a transfer list. Large RGBA resizes yield to the event loop after bounded row batches, so the app can keep painting while copies are prepared. Send it to a module worker with `{ id, type: 'reconstruct', scan: copy.scan, engine }` and `copy.transfer`; handle `progress`, `reconstructed`, and `error` responses. The worker calls the existing `reconstruct` pipeline off-thread. Its separate `{ id, images: Blob[] }` request decodes EXIF orientation in-worker, face-crops, downsizes to at most 2048 px by default and returns transferable RGBA buffers. The caller retains the originals because the helper transfers copies.

`WORKER_BROWSER.json` records the latest Chromium run: five synthetic JPEGs (48 MP plus four 12 MP) with EXIF 90/180/270 rotations normalized and capped to 2048 px, then five 2048x1536 RGBA views copied before worker reconstruction. Scan-copy preparation took 707.4 ms while rAF continued (89 samples, 8.7 ms maximum gap), and source buffers remained intact. Capture scoring p95 was 3.6 ms with a 9-pixel quality-sampling step. This is synthetic, single-workstation evidence and does not establish real-camera calibration or mobile responsiveness. `SCAN_COPY_BENCHMARK.json` separately records the five-view 12 MP Node handoff and 115 timer ticks during 1.711 s of preparation.

`bakeVertexColors` uses z-buffer visibility, cosine/inlier weights, and per-view RGB gain plus first-order spherical harmonization. A regression confirms far-side vertices hidden by a nearer surface receive zero view weight. `bakeUvTexture` rasterizes those harmonized vertex colors into a UV atlas. `approximateViewFromPose` builds a nominal pinhole camera from capture yaw/pitch for uncalibrated selfies; it assumes a 50 cm subject distance and 63 degree vertical FOV by default. These are approximate camera poses. The latest warmed local benchmark includes the complete UV bake on a synthetic 512 px, five-view run (9.27 ms median, 14.16 ms p95 across nine runs); this is not a cross-device promise.

`upperCraniumStableMask` creates strict masks from separate, caller-reviewed forehead, nasion and orbital-rim index groups. `registerStableCranium` requires explicit stable-anchor masks and Scan B normals. It rejects non-finite points/masks, incomplete masks, zero or non-finite stable target normals, and invalid ICP options before fitting. It initializes coarse translation from rotation-equivariant geometric medians, then uses trimmed nearest-neighbor correspondences, rigid Umeyama SVD, and a point-to-plane SE(3) correction. A synthetic regression verifies rigid alignment despite three extreme mislabeled anchors among 19 target anchors; real scanner outlier behavior is unverified. `evaluateRepeatCapturePairs` requires an expected subject-ID manifest, distinct caller-supplied capture IDs, five explicit unique view IDs per scan, disjoint between captures, and separate forehead, nasion and orbital-rim index groups for both captures. It creates stable ICP masks only from those groups (overriding broader point-cloud masks), rejects missing subject IDs, reports cohort coverage, and reports per-subject plus aggregate RMS; incomplete or invalid cohorts cannot pass. `repeatabilityDiagnostics` treats NaN, infinity and negative RMS values as invalid and forces the threshold result to fail if any appear. Capture IDs, unique view IDs and anatomical anchor labels must come from acquisition provenance. Coordinates and normals must be in millimeters. `surfaceChange` requires matching vertex topology and finite nonzero normals, normalizes normals before signed displacement, and validates optional triangle indices and face areas; open-surface face volumes remain first-order estimates. `closedMeshVolumeDelta(before, after, triangles)` instead validates matching closed oriented meshes and returns exact signed tetrahedral volume contributions per face plus total mm³/mL change. Neither result is a clinical measurement.

OBJ and GLB export automatically close an open oriented surface with an offset back shell and side walls. Existing closed meshes pass through only when `isWatertight` verifies two oppositely oriented incident faces per edge, one connected cycle around each vertex, and no degenerate or duplicate faces. Geometric self-intersections and physical shell suitability are not tested. GLB tests parse JSON/BIN chunks and validate buffer-view and accessor bounds against the binary payload, including exact position min/max consistency with serialized Float32 values. OBJ tests parse serialized vertices, normals and faces back into arrays, validate all references, and confirm the reconstructed shell remains watertight. Both OBJ and GLB exporters reject non-finite normals and colors before serialization, normalize finite nonzero vertex normals, and reject zero normal vectors. HTML/JSON reports contain measurements and notes, escape caller text, and state that estimates are not diagnoses; HTML includes print styling.

Run `node scripts/agent4_qa/run-adversarial.mjs` for the zero-external-import audit of six implementation files, module suite, 15 CGF-Net v11.2 synthetic stress cases, 1,000 randomized CGF forwards with an independent winding check, and local texture/CGF latency records. Run `node scripts/agent4_qa/audit-promotions.mjs` for a read-only snapshot across every registered Git worktree; it records each artifact root, selects the newest state file, parses signed-target, signed-magnitude, named-target, composed-morph, four-edit, signed-tip epsilon-sweep and signed-tip control-count, guard-diagnostic, Poisson-sweep, component-ablation and independent alar-mode result schemas, cross-checks raw-row subject coverage and gates including GroupKFold eligibility, applies a training-cohort stage acceptance screen to component additions, flags area-limit metadata mismatches, and records the newest Agent 2 protocol dependency. The independent alar-mode audit recomputes raw aggregates and paired subject bootstrap intervals with an independent deterministic resampler, checking reported interval endpoints within 0.0012; it also independently checks the declared canonical-topology repeat rows against their per-sign, per-mode summaries. For Chromium worker evidence, start Vite and open `/scripts/agent4_qa/worker-harness.html`; the harness generates synthetic 48 MP/12 MP JPEGs with EXIF orientations 90°, 180° and 270°, then runs decode/downscale and five-view reconstruction in a worker. See `WORKER_BROWSER.json` for the recorded run and limits. Also see `SCAN_COPY_BENCHMARK.json`, `REFEREE_AUDIT.md`, `BENCHMARKS.json`, `CGF_BENCHMARKS.json`, and `CGF_STRESS_1000.json`.

Worker scan copies retain any explicit `frameWidth`/`frameHeight` landmark reference dimensions when image buffers are downscaled. This matters for geometry-only thumbnails whose normalized landmarks still reference the original full frame.

The worker handoff rejects malformed RGBA dimensions or byte lengths and non-finite resize caps before allocating or transferring image buffers.

Texture baking normalizes finite nonzero vertex normals before cosine weighting and rejects invalid triangle indices, finite mesh violations and non-positive gamma.

Texture baking validates finite camera calibration and approximate pose values, confidence and inlier weights, sampled RGB, UVs, and atlas dimensions before processing.

Texture baking ignores fully transparent samples and weights partially transparent samples by alpha, so hidden RGB under zero-alpha pixels cannot contaminate output.

Image-worker face crops are clamped to decoded frame bounds and fall back to the full frame when landmarks cannot define a positive crop. Crop padding and output dimension options are validated before decode.

Stable-cranium ICP rejects collinear/coincident stable anchors in either scan before fitting because rotation would be underdetermined.

ICP result iteration counts do not exceed the caller-configured iteration limit, including when the loop exits by exhaustion rather than convergence.

ICP rejects target normals whose finite components produce an overflowing or non-finite vector magnitude.

Surface-change output now rejects finite displacements or per-face volume deltas that exceed Float32 range, and it rejects non-finite accumulated summaries. This prevents finite but extreme coordinates from silently producing Infinity in the signed-delta buffers.

GLB serialization rejects finite JavaScript positions or colors that overflow Float32 conversion, preventing Infinity values and invalid JSON accessor bounds in emitted files.

PoseKalman requires finite nonnegative process noise and finite positive measurement noise. Zero process noise remains supported when measurement noise is positive.

UV atlas inputs must be finite and normalized to [0,1]; out-of-domain values are rejected instead of being silently clipped during rasterization.

The texture baker rejects computed confidence/inlier weights that overflow or exceed Float32 range rather than skipping them or emitting Infinity in iewWeights.

Sampled RGB channels must be finite byte values in [0,255]; finite out-of-range channels are rejected instead of clamped.

The texture baker rejects camera-space or projected pixel coordinates that overflow during projection arithmetic, even when the supplied matrix and focal lengths are finite.

sampleCaptureFrame requires a finite timestamp, safe positive integer frame dimensions and a safe width*height*4 byte count and, when RGBA is supplied, a buffer long enough for the declared dimensions.

sharpnessScore samples only pixels with all four Laplacian neighbors in-bounds and returns zero when a sampled Laplacian is non-finite.

Open-mesh export normalizes supplied vertex normals before applying closure depth, so caller normal magnitudes cannot silently change shell thickness. Zero and non-finite supplied normals fail closed.

Capture sampling reports zero usable face width when any required face-oval landmark lies outside normalized image bounds, so a clipped face cannot satisfy the auto-capture minimum-width gate.

Texture cosine confidence uses the normalized camera-to-scene direction from the world-to-camera forward basis (indices 2, 6 and 10), remains invariant to homogeneous matrix scale, and fails closed when that axis is zero or non-finite.

Texture view validation checks safe integer dimensions and RGBA byte counts before creating per-view projection and depth buffers.

Texture cosine confidence uses a separate camera-to-vertex direction for every mesh vertex, so off-axis face points receive their own view-angle weight; synthetic yawed/pitched pose tests check the recovered camera center.

Stable-cranium ICP recomputes the final trimmed nearest-neighbor RMS and correspondence count from the returned transform, rather than reusing the prior iteration's pair assignments.

Worker face-crop preparation now falls back to the full decoded frame if any provided landmark is missing or non-finite, preventing a partial face crop from being derived from only the remaining points. Regression covers partially corrupt landmarks.

Stable-cranium ICP also passes a deterministic 40-case noisy rigid alignment stress run on curved synthetic upper-cranium point clouds. Mean RMS was 0.139368 mm and maximum 0.255011 mm against the 0.35 mm synthetic gate, with random axis-angle rotations up to 0.15 rad and translation up to 4 mm per axis. This is algorithmic stress evidence only; RDF-11 independent rescan evidence is still required.


The five-view 512 px UV bake also passed an isolated Chromium main-thread benchmark: 15 measured runs after five warmups, 6.6 ms median and 11.6 ms p95/max over 169,651 covered texels. Animation-frame monitoring observed a 12.1 ms maximum gap and no gaps above 16.67 ms. See TEXTURE_BROWSER_BENCHMARK.json. Inputs are synthetic; this is one headless workstation, not mobile evidence.

Current Chromium verification also exercised the complete five-view worker reconstruction path on synthetic 48 MP and 12 MP EXIF-tagged JPEGs. All orientations normalized and outputs capped at 2048 px. Total reconstruction took 1816.8 ms; 300 rAF samples during the worker run had 7.1 ms maximum gap and zero exceeded 16.67 ms. The main-thread long-task observer recorded none. See WORKER_BROWSER.json; total time includes fusion, texture painting and finishing, not isolated CGF inference.


For UI-frame-sensitive texture generation, TextureBakeWorker in src/modules_v2/textureBaker/workerClient.ts keeps the same five-view atlas output off the main thread. The Chromium stress fixture includes per-view exposure and color-temperature changes: harmonized mean red spread fell 87.66% mean across red, green and blue over 452 overlap vertices; worker round-trip p95 was 17.0 ms and no rAF gap exceeded 16.67 ms. Two concurrent requests route correctly, caller buffers remain attached, and worker results match synchronous output byte-for-byte. See TEXTURE_BROWSER_BENCHMARK.json. Synthetic single-workstation limits apply.

---
