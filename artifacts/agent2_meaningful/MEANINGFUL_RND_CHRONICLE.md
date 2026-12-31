# Agent 2 Meaningful R&D Chronicle

**Updated:** 2026-12-31 (workspace local time)  
**Repository:** `D:\chom\face-studio`, branch `research`, latest pushed Agent 2 result `3f1c0f4`  
**Disposition:** M1, M2, M7, M8, and M13 were rejected on RDF-232 or failed before valid OOF. M3 was stopped before fold fitting. M5 compression candidates failed pixel-precision gates. M6 synthetic repeatability was marginal at the confidence-interval boundary. M10–M12 failed synthetic gates. No candidate is promoted. M4 remains incomplete because the Colab L4 worker is unavailable. M13 passed synthetic stress/control but failed RDF fit diagnostics and scan-domain gates; M14 is testing a fixed physical radial envelope on fresh synthetic subjects.

## Scope and integrity

- New executable code is under `scripts/agent2_meaningful/`; experiment output is under `artifacts/agent2_meaningful/`. `artifacts/MASTER_PROGRESS_LOG.md` has a local appended entry but contains unrelated worktree edits and was not bundled into the closeout commit.
- The GNM v4 head asset is `artifacts/agent2_meaningful/gnm_v4/v4_0/gnm_head.npz`, 53,838,789 bytes, SHA-256 `89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44`. GLR-663 mapping uses the pinned GLR Large metadata, SHA-256 `6e3426d4e9d84eeef0fc6fd29b00ed01ce7ea57d7da85e729a00c16bf41102b2`.
- No `sealed_blind_vault.npz` reads occurred. Loaders reject that path; every synthetic batch records `vault_reads: 0`. RDF-232 development arrays were opened once by the failed M1 evaluator attempt; no fold model or OOF prediction was produced. That one-shot attempt is marked consumed and guarded against rerun.
- No files under `src/*`, `public/*`, or Agent 1 `research/cgf_v13_*` / `artifacts/cgf_v13_*` were changed. The Agent 2 R&D package was committed and pushed as `99147d8`; the master progress log append remains local due unrelated edits in that file.

## M1 — five-view expression neutralization

The synthetic generator draws a fresh subject per cryptographic seed, samples one 22–85 mm lens per subject, renders five mildly perturbed views, adds detector noise, and applies lower-face GNM expression modes 200–203. Coefficients are centered across views, defining neutral geometry as the burst mean. Expression shared by all views is not identifiable without a neutral reference. The candidate estimates camera parameters from rigid upper-face correspondences and variable-projects transient expression; it has no learned parameters.

### Spatial-256 synthetic evidence

| Batch | N | Baseline RMS | Candidate RMS | Paired change | Improved |
|---|---:|---:|---:|---:|---:|
| Transient asymmetric expression | 100 | 1.934709 mm | 1.219310 mm | -0.715400 mm; 36.9771% reduction | 96/100 |
| Neutral control | 100 | 0.891851 mm | 0.890371 mm | -0.001479 mm candidate improvement | 6/100 |

Paired subject bootstrap (10,000 resamples, seed 20261230): stress candidate-minus-baseline 95% CI [-0.816035, -0.616827] mm; neutral CI [-0.005140, +0.001810] mm.

### Exact GLR-663 topology synthetic evidence

A fresh 100-subject estimated-camera stress batch reduced RMS from **1.513825 to 0.953118 mm (37.0391%)**, with 100/100 subjects improved. Paired candidate-minus-baseline mean was **-0.560707 mm**, median -0.426005 mm, and 10,000-resample subject-bootstrap 95% CI **[-0.639930, -0.482907] mm** (seed 20261230). A separate fresh 100-subject neutral batch was exactly unchanged: **0.711947 to 0.711947 mm**, mean difference and CI [0, 0]. Both artifacts record zero vault reads and the pinned GLR metadata hash. Artifacts: `m1_gnm_synth_20261231_012107_0df0523bcc7aa527.json` and `m1_gnm_synth_20261231_012603_3c639470c61c1f4e.json`. These larger topology-matched batches supersede earlier small batches below the expression threshold.

### RDF-232 one-shot attempt

Before the attempt, the evaluator was corrected to use exact point-to-triangle distances on registered 5,023-vertex scan surfaces, matching the project metric. A standalone triangle-distance smoke check passed. The evaluator validates both exact-topology synthetic gates before opening RDF-232 and uses fixed Ridge alpha 500.

The single RDF-232 run opened the development target/fold and supporting caches, then failed while processing the first subject with `numpy.linalg.LinAlgError: Singular matrix` in the pointwise 3×3 variable-projection solve. **No fold model was fit, no OOF prediction was written, and no scan metric was computed.** The failed attempt is documented in `m1_rdf232_one_shot_attempt.json`; the OOF result artifact is absent. The attempt is marked consumed and the script now refuses to run again. Therefore this workstream has **no actual scan-accuracy comparison against MediaPipe**, no train–OOF gap, and no measured RDF topology or invariance gate. M1 is not promoted.

### Timing and complexity

| Item | GLR-663 stress | GLR-663 neutral |
|---|---:|---:|
| Wall clock | 269.84 s | 287.51 s |
| GPU VRAM | 0 MB | 0 MB |
| Learned parameters | 0 | 0 |
| Candidate FP16 size | 0 KB (analytic solver) | 0 KB |
| Browser TypeScript runtime | Not measured | Not measured |

The exact-camera oracle is only an upper bound. Earlier affine and joint bundle attempts were exploratory falsifications. No RGB-off behavior or device runtime was measured.

## M4 — single-pass architecture compression (not run; L4 worker unavailable for a valid campaign run)

- Required target remains a single-pass unified solver under 450 KB, with subject-disjoint train–OOF gap <=0.12 mm and no worse exact 5,023-scan RMS than the declared baseline. No M4 candidate or holdout query was run.
- Read-only size audit: v12.1 browser weights are **880,194 B**; v13.5 hybrid weights are **654,538 B** (combined **1,534,732 B**). The existing v14 bundle is **927,370 B**, which is **60.43%** of that combined size and **477,370 B above** the strict 450,000-byte target. Its existing stage components are W1 **654,668 B**, W2 **6,346 B**, W3 **266,356 B**. This identifies a minimum 51.48% reduction from v14 while preserving the declared OOF and scan gates; no other model's artifact was modified.
- The bridge status check at wrap-up reported an idle NVIDIA L4, but its last heartbeat was 2026-12-30T00:27:07Z while the workspace date was 2026-12-31. AGENTS.md requires a recent heartbeat before submitting a high-performance job. I did not submit a job against the stale worker. Resume M4 after the user starts/reconnects the Colab worker and its heartbeat is recent; this is a concrete environment blocker, not evidence that M4 passed.

## M5 — GLR-Small storage compression (one fixed INT8 candidate evaluated; rejected)

- The source is the pinned local GLR-Small FP32 TFLite model (33,359,088 bytes; SHA-256 `3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174`). The one fixed converter stores 237 large constants as symmetric per-channel INT8 and inserts standard CAST+MUL restoration before the original FP32 operators. It uses pure Python FlatBuffers and NumPy; no TensorFlow conversion or parameter sweep.
- One 10-image, hash-verified RealDenseFace validation comparison produced an **8,805,268-byte (8.40 MiB)** candidate, a **73.6%** raw reduction. Maximum Euclidean landmark drift was **59.9125 px** (target <0.12 px); minimum variance correlation was **0.98886** (target >0.9999). Both accuracy gates failed decisively. Candidate rejected; no retuning.
- Existing FP16-storage evidence on the same 10-image protocol produced 16,759,932 bytes (15.98 MiB), maximum Euclidean drift **0.91136 px** (target <0.02 px; fail), with minimum variance correlation 0.9999953 (pass). FP16 also fails its precision gate.
- Timing/complexity: INT8 repack 4.38 s; paired CPU inference 5.13 s for 10 images (about 513 ms/image); GPU VRAM 0 MB; 8,312,888 constant values unchanged in count, stored as INT8 plus per-channel scales; 474 restore operators; browser TypeScript runtime not measured. This artifact tests detector output precision only. Since its 2D gate fails, no 3D RDF evaluation was spent and no 3D parity claim is made.
- Artifacts: `m5_compression/m5_int8_parity.json`, `m5_compression/glr_head_small_int8_per_channel.tflite`, script `scripts/agent2_meaningful/m5_int8_repack_lab.py`; FP16 comparator `artifacts/agent2_fp16_litert/python_parity.json`.

## M6 — synthetic scan–rescan repeatability (diagnostic gates pass; no real-scan promotion)

- Fresh GNM-Synth cohort: 100 unseen identities, each rendered as two independent five-view bursts with independently drawn lens/focal, pose, distance, expression, and 0.7–1.8 px detector-noise levels. The same neutral identity is the synthetic reference. Candidate is the zero-learned-parameter four-mode expression variable-projection solver, using exact synthetic camera calibration; this is a known-camera upper-bound test.
- Baseline TEM was **0.69196 mm** (subject-bootstrap 95% CI **[0.64702, 0.73762]**). Candidate TEM was **0.42130 mm** (95% CI **[0.39033, 0.45251]**); paired candidate-minus-baseline mean per-subject TEM was **-0.26047 mm** (10,000-resample paired subject-bootstrap 95% CI **[-0.29810, -0.22418] mm**); all 100 subjects improved. Candidate TEM point estimate is below 0.45 mm, but its CI upper bound slightly exceeds 0.45 mm, so this synthetic result is marginal against the clinical threshold.
- ICC(2,1) for candidate scan-rescan descriptors: width **0.9924** (CI [0.9879, 0.9954]), height **0.9878** ([0.9814, 0.9923]), depth span **0.9944** ([0.9912, 0.9964]), and RMS radius **0.9998** ([0.9997, 0.9999]). All point estimates exceed 0.95. Neutral-geometry RMS against known synthetic identity fell from **0.72565 to 0.42154 mm**.
- Timing/complexity: **82.17 s** CPU; **0 MB GPU VRAM**; 0 learned parameters; 0 KB candidate weights; browser runtime not measured; 0 vault reads. This synthetic result does not establish phone scan-rescan repeatability or estimated-camera robustness.
- A first M6 run failed before its first subject because NumPy 2.5.2 changed batched `solve` RHS interpretation. The pointwise solver now passes an explicit RHS axis; the failed attempt is preserved. The fresh-seed rerun completed all 100 subjects. Artifacts: `m6_scan_rescan_attempt_failed_numpy314.json`, `m6_scan_rescan_attempt.json`, `m6_scan_rescan_result.json`, and `scripts/agent2_meaningful/m6_scan_rescan_lab.py`.

### M7 — residual-derived per-view precision weighting (GNM-Synth pass; RDF-232 candidate rejected)

The fixed candidate first fits neutral geometry, estimates a per-view isotropic pixel noise scale as median reprojection radius / 1.1774100, takes inverse variance, normalizes the five view weights to mean one, multiplies those by the existing per-point GLR precision, and refits. It has zero learned parameters.

- Fresh stress cohort: 100 subjects, five views per scan, per-view sigma uniform 0.55–3.5 px and sparse 2.5% point outliers. Baseline scan-rescan TEM **0.74124 mm**; weighted candidate **0.67204 mm**; paired delta **-0.06920 mm** (95% CI **[-0.07762, -0.06104] mm**), all 100 subjects improved. Neutral geometry RMS changed **0.77440 -> 0.70459 mm**.
- Fresh clean control: 100 subjects, per-view sigma uniform 0.65–0.95 px. Baseline TEM **0.26332 mm**, candidate **0.26220 mm**, mean delta **-0.00112 mm**. Neutral geometry RMS **0.27617 -> 0.27514 mm**. Synthetic gates pass.
- Runtime **337.52 s** CPU, 0 MB GPU VRAM, 0 learned parameters, 0 KB weights, browser TS unmeasured, 0 vault reads. Seed **15032535808357073833**. Artifact `m7_residual_weighting_result.json`; failed/complete sentinel `m7_residual_weighting_attempt.json`; code `m7_residual_uncertainty_lab.py`.
### M7 RDF-232 five-fold result (single query complete; candidate rejected)

- Cohort: 232 subject-disjoint subjects, folds **47/47/46/46/46**, Ridge alpha 500. Exact point-to-triangle RMS was measured against each registered 5,023-vertex scan. Runtime **4,347.25 s** CPU, GPU VRAM **0 MB**, no vault reads. Median per-subject solver time **15.91 s**, p95 **21.70 s**.
- Mean exact scan RMS: MediaPipe **6.9423 mm**; static GLR **7.0028 mm**; M1 expression **7.0133 mm**; M7 residual-weighted **7.0564 mm**; v11.2 anchor **5.7273 mm**. Paired M7-minus-MediaPipe **+0.1141 mm** (95% CI [+0.0408, +0.1900], 109/232 improved); M7-minus-v11.2 **+1.3291 mm** (CI [+1.1619, +1.5011], 28/232 improved); M7-minus-M1 **+0.0431 mm** (CI [-0.0068, +0.0940]).
- Whole-mesh OOF RMSE **7.8727 mm**, mean fold training RMSE **7.5307 mm**, absolute train–OOF gap **0.3420 mm** (limit <=0.15, fail). Frozen subgroup rule found **232 stress / 0 clean** subjects; therefore the clean regression check is unavailable and fails. Triple-reference flips **0/0/0**. S_N shuffle and has_rgb=0 drift remain unverified. Candidate rejected; no threshold or model retuning.
- Artifacts: `m7_rdf232_one_shot_result.json`, `m7_rdf232_one_shot_attempt.json`, evaluator `scripts/agent2_meaningful/m7_rdf_oof_once.py`. No second query is allowed for M7.

## M2 — local cross-view occlusion rejection (synthetic and RDF-232 evaluation complete; candidate rejected)

- Candidate: reject a per-view observation when median normalized cross-view Sampson distance exceeds 3.0 or GLR variance exceeds 9 px² (3 px sigma); retain at least three views per point. The mask uses detector/GLR uncertainty and pairwise epipolar consistency, with no learned parameter.
- Fresh GLR-663 synthetic stress: 100 subjects, four localized patterns (glasses bridge, bangs, beard, one-side hand/shadow) distributed across views, asymmetric expression, detector noise, and uncertainty under-reporting on 20% of corrupted observations. The candidate improved mean neutral-geometry RMS by **0.472121 mm** (99/100 improved; paired 10,000-subject-bootstrap 95% CI **[-0.527188, -0.419414] mm**). It rejected **83.80%** of injected corrupt observations, falsely rejected **3.34%** of clean observations, and retained a mean **4.33/5 views** per point.
- Fresh 100-subject clean control: exactly **0.000000 mm** paired RMS change, no observations rejected. Artifact: `m2_gnm_synth_20261230_185941_e6069f23793167fe.json`; root seed `12580527518449028319`; runtime `1243.30 s`; 0 GPU VRAM, 0 vault reads.
- The M2 five-fold RDF-232 run completed with all 232 subjects and exact scan-surface scoring; outcome and gate failures are recorded below. The M1 failed one-shot remains consumed and is not being rerun.


### M2 RDF-232 five-fold result (single query, candidate rejected)

- Subjects/folds: 232, subject-disjoint folds **47 / 47 / 46 / 46 / 46**. Ridge alpha was fixed at 500. Scan score is the exact nearest point-to-triangle RMS from each guarded 468-vertex prediction to the registered 5,023-vertex scan surface.
- Mean scan RMS: MediaPipe **6.9423 mm**, static GLR **7.0028 mm**, M1 expression feature **7.0133 mm**, M2 local mask **8.0831 mm**, v11.2 anchor **5.7273 mm**.
- Paired 10,000-subject bootstrap, M2 minus baseline: versus MediaPipe **+1.1408 mm** (95% CI [+0.2809, +2.7186], 70/232 improved); versus v11.2 **+2.3558 mm** (CI [+1.4451, +3.9523], 24/232 improved); versus static GLR **+1.0803 mm** (CI [+0.2270, +2.6511]); versus M1 expression **+1.0698 mm** (CI [+0.2114, +2.6734]).
- Whole-mesh OOF RMSE was 9.0195 mm versus mean training RMSE 7.8534 mm, absolute gap **1.1660 mm** (gate <=0.15 fails). All 232 subjects had at least one observation flagged; the unmasked clean subset is empty. Triple-reference topology flips were **0/0/0**. `has_rgb=0` was not run, so the promotion gate fails. The fixed candidate is rejected; no post-RDF retuning or rerun.
- Runtime was **7,232.27 s** (CPU, 0 GPU VRAM); scikit-learn emitted singular dual-system warnings and used least-squares fallbacks in fold Ridge fits. Artifact: `m2_rdf232_one_shot_result.json`; the attempt sentinel is complete; vault reads 0.

## M3 — two-DoF wide-angle and off-axis self-calibration (GNM-Synth complete; RDF-232 one-shot stopped before fold fitting)

- Candidate fits shared focal length (effective FOV) and horizontal principal-point offset from rigid upper-face observations; both are estimated per subject with zero learned parameters. Stress uses 22–26 mm lenses, 0.28–0.40 m camera distance, yaw through ±30 degrees, and a ±5–8% image-width principal-point offset. Clean control uses the same close wide-angle camera distribution with centered principal point.
- Fresh 100-subject stress: candidate-minus-baseline 3D landmark RMS **-4.6850 mm** (median -4.5432; paired 10,000-subject bootstrap 95% CI **[-5.1515, -4.1700] mm**; 99/100 improved). Mean face-width absolute error fell from **7.7438 to 0.4318 mm**. Estimated focal absolute error averaged 0.1960 mm, compared with 1.3183 mm for the fixed-principal-point baseline.
- Fresh 100-subject centered control: mean candidate-minus-baseline RMS **-0.000415 mm** (CI [-0.001242, +0.000365]); face-width absolute error 0.4103 -> 0.4066 mm. Both cohorts recorded 0 vault reads.
- Artifact `m3_gnm_synth_20261230_213744_cd9cca50692433fd.json`; root seed 6484385468192184741; runtime 1,676.46 s; CPU, 0 GPU VRAM. This is synthetic pinhole evidence only; it is not measured smartphone optical calibration or RDF scan accuracy.
- The frozen M3 evaluator opened the cached RDF-232 inputs and completed input geometry for 125/232 subjects, then was stopped when the user requested wrap-up. It did not fit any fold, generate OOF predictions, or compute scan metrics. The attempt sentinel is marked interrupted and consumed; do not rerun. Thus no M3 actual-scan comparison or promotion claim is available. This does not alter the completed M2 comparison above.


## Current status

- M13's one allowed RDF-232 five-fold evaluation is complete. Joint radial/focal/cx camera fitting scored **7.1729 mm** exact scan RMS, worse than MediaPipe (**6.9423 mm**) by **+0.2305 mm** (paired 95% CI [+0.1519,+0.3076]) and worse than v11.2 (**5.7273 mm**) by **+1.4456 mm** (CI [+1.2763,+1.6172]). It was effectively tied with its fitted-pinhole baseline (candidate +0.0009 mm, CI [-0.0524,+0.0566]); train–OOF gap was **0.4029 mm** (limit <=0.15). Post-hoc fit diagnostics found estimated k1 outside the GNM stress range [-0.18,+0.18] for **232/232** subjects, median joint reprojection RMS **72.82 px**, and successful-convergence flags for **86/232**. M13 is rejected. M10–M12 also failed synthetic gates. M14 is running a fresh synthetic test of a fixed physical bound; it has not queried RDF.
- M2 also completed one RDF-232 query and was worse than MediaPipe by +1.1408 mm (95% CI [+0.2809, +2.7186]). M1 failed before fitting; M3 was stopped before fold fitting. Those attempts are consumed.
- No candidate is promoted. M4 remains blocked because no recent Colab L4 worker heartbeat is available. M8 and M13 both passed their frozen synthetic gates, completed their one allowed RDF-232 evaluations, and were rejected on scan-domain gates.
- `has_rgb=0` drift remains unverified for RDF candidates. The sealed blind vault was never read.


## Historical continuation checkpoint — M7 complete (superseded by M8–M13 below)

- M6 completed the fresh 100-subject synthetic pair run; TEM point estimate 0.4213 mm, 95% CI [0.3903, 0.4525], with all descriptor ICC point estimates above 0.95. The interval marginally crosses the clinical threshold.
- M7 completed the one allowed subject-disjoint RDF-232 query. The candidate was rejected: exact scan RMS 7.0564 mm, paired +0.1141 mm versus MediaPipe, train–OOF gap 0.3420 mm, and no subjects in the frozen clean subgroup. Full measurements are in the M7 result section and JSON artifact.
- M4 still awaits a recent Colab L4 heartbeat. M5/M6 did not consume RDF-232.


### M8 — calibrated residual weighting (GNM-Synth gate passed; RDF-232 candidate rejected)

- Frozen candidate combines the M3 shared focal-length and horizontal principal-point fit from rigid upper-face GNM correspondences with M7-style per-view inverse residual-variance weighting. It applies those weights to GLR point precision and ray fusion. The RDF comparison holds the M1 variable-projection expression correction common across M8 baseline and candidate. The baseline uses the same fitted focal/principal-point model with equal per-view weight. No learned parameters or hyperparameter sweep.
- Fresh GLR-663 GNM-Synth: 100 unseen wide/off-axis, heteroscedastic-noise subjects plus 2.5% sparse point outliers; separate 100 centered low-noise controls. Stress mean landmark RMS improved **2.15434 to 2.03246 mm**, paired candidate-minus-baseline **-0.121879 mm** (95% CI **[-0.154525, -0.090163]**, 81/100 subjects improved). Clean mean RMS improved **0.76657 to 0.75820 mm**, paired delta **-0.008366 mm** (95% CI **[-0.011629, -0.005196]**, 66/100 improved). All three frozen synthetic gates passed; 0 vault reads.
- Runtime **1,773.17 s CPU**, GPU VRAM **0 MB**, 0 learned parameters, 0 KB weights, browser runtime not measured. Seed **7352949474780085832**. Artifact `m8_gnm_synth_20261231_010618_9a1a6c20480353fb.json`; code `m8_calibrated_residual_weighting_lab.py`.
- The single allowed M8 RDF-232 five-fold query completed on Python 3.11 after the default Python 3.14 environment failed to import PyTorch before any RDF access. Subject-disjoint fold counts were **47/47/46/46/46**; Ridge alpha **500**; exact point-to-triangle RMS was scored against registered 5,023-vertex scans; vault reads **0**. Runtime was **10,175.88 s CPU**, GPU VRAM **0 MB**; median per-subject camera/solver time **39.65 s**, p95 **58.12 s**. Attempt: `m8_rdf232_one_shot_attempt.json`; evaluator: `m8_rdf_oof_once.py`.
- Mean exact scan RMS (mm): MediaPipe **6.9423**, static GLR **7.0028**, M1 expression **7.0133**, M8 calibrated unweighted **7.0305**, M8 calibrated residual-weighted **7.0309**, v11.2 anchor **5.7273**. M8 minus MediaPipe was **+0.08854 mm** (paired 95% CI **[+0.01146,+0.16813]**, 111/232 improved); M8 minus v11.2 was **+1.30358 mm** (CI **[+1.13706,+1.47385]**, 28/232 improved); M8 minus its calibrated unweighted baseline was **+0.000398 mm** (CI **[-0.09035,+0.07295]**, 114/232 improved). Residual weighting added no scan-accuracy benefit over calibration alone.
- Whole-mesh OOF RMSE was **7.85282 mm**, mean training RMSE **7.49509 mm**, absolute gap **0.35773 mm** (limit <=0.15, fail). Frozen thresholds classified **232 stress / 0 clean**; the clean regression gate is unavailable and fails. Triple-reference flips were **0/0/0**. `S_N` shuffle and `has_rgb=0` remain unverified. All measured RDF gates fail or are unavailable; candidate rejected and no M8 RDF rerun is permitted. Full per-subject/fold evidence is in `m8_rdf232_one_shot_result.json`.


### M9 — EXIF focal-length prior (synthetic gate failed; no RDF query)

- M8 diagnostics show severe camera/residual domain mismatch in RDF: the rigid-fit residual scale had a median per-subject maximum of about **65.48 px** (per-view medians roughly 50.7–57.6 px); fitted focal length was at its **85 mm upper bound** for at least half the subjects, and principal-point offsets reached the ±80 px solution bounds. This supports the conclusion that M7/M8 residual-derived weights did not represent detector noise there. No thresholds were retuned.
- M9 tested a shared focal-length prior from five independent simulated EXIF-equivalent readings, each with fixed **0.50 mm** standard deviation; prior standard error was 0.50/√5 mm. Baseline used the identical rigid-upper shared-focal/principal-point fit without metadata. Fresh GLR-663 stress/control cohorts; seed **6003414969999419048**; 100 subjects per condition; vault reads 0.
- Stress mean landmark RMS changed **2.22371 to 2.22282 mm**, paired candidate-minus-baseline **-0.000883 mm** (95% CI **[-0.001802,-0.000027]**, 55/100 improved). The interval excludes zero, but the effect misses the prespecified practical improvement threshold of -0.06 mm by about **0.0591 mm**. Mean face-width absolute error changed **0.68157 to 0.67993 mm**.
- Clean mean RMS changed **0.75995 to 0.75887 mm**, paired delta **-0.001073 mm** (95% CI **[-0.002708,+0.000427]**, 58/100 improved); clean gate passed. Mean face-width absolute error changed **0.35105 to 0.34805 mm**. Since the stress effect gate failed, overall synthetic gate failed and M9 consumed **no RDF-232 query**; no tuning or second run.
- Runtime **2,873.63 s CPU**, GPU VRAM **0 MB**, 0 learned parameters, 0 KB weights; browser runtime not measured. Artifact `m9_gnm_synth_20261231_045326_a2b832cc7bcc925f.json`; code `m9_exif_focal_prior_lab.py`; attempt `m9_exif_focal_prior_attempt.json`.


### M10 — continuous landmark-view Huber weighting (synthetic gate failed; no RDF query)

- Physical failure mode: sparse, large 2D landmark outliers can dominate otherwise useful views. Frozen candidate applies Huber c=1.345 to individual landmark-view reprojection residuals, with each view's scale estimated from the median rigid-upper residual divided by 1.1774100225. The same shared focal/principal-point model is used; robust point-view weights feed a weighted camera refit and three IRLS ray-fusion iterations. Baseline is equal-weight ray fusion with the same unweighted camera calibration. Zero learned parameters and no parameter sweep.
- Fresh GLR-663 GNM-Synth, root seed **7332137015073255386**, 100 stress subjects with 8,000 injected 8 px outlier observations total, plus 100 clean subjects. Zero vault reads. Stress mean RMS fell **2.18645 -> 1.89778 mm**; paired delta **-0.288664 mm** (10,000-bootstrap 95% CI **[-0.327315,-0.252554]**, 95/100 improved). Mean face-width absolute error fell **0.78161 -> 0.58680 mm**; average weight on injected outliers was **0.45960**.
- Clean mean RMS rose **0.76598 -> 0.93068 mm**, paired delta **+0.164694 mm** (95% CI **[+0.006945,+0.476330]**, only 27/100 improved), exceeding the allowed +0.01 mm regression. One clean subject had a **+15.47768 mm** candidate-minus-baseline outlier; the artifact preserves all per-subject values and no cause is inferred. Mean face-width absolute error also worsened **0.36444 -> 0.40755 mm**. Therefore the overall synthetic gate failed despite the strong stress result. Candidate rejected; no RDF query, tuning, or rerun.
- Reporting defect: the script computes mean injected-outlier weight for the clean cohort, which has no injected outliers; this produced a Python `NaN` and NumPy empty-mean warning in that diagnostic only. Clean RMS, paired bootstrap, face-width metrics, and gate are finite and unaffected. The clean outlier-weight statistic is undefined and should be read as N/A, not as a measured value. The artifact records 0 clean injected outliers and retains the raw output.
- Runtime **3,648.70 CPU seconds**, GPU VRAM **0 MB**, learned parameters **0**, candidate FP16 size **0 KB** (analytic solver), browser TypeScript runtime not measured; vault reads 0. Artifact `m10_gnm_synth_20261231_055833_ac215127acad4a53.json`; attempt `m10_huber_observation_weights_attempt.json`; code `m10_huber_observation_weights_lab.py`.


### M11 — fixed-camera landmark-view Huber triangulation (synthetic gate failed; no RDF query)

- M10's strongest clean regression coincided with a robust weighted camera refit moving fitted focal length from 22.328 to 34.127 mm for a clean subject whose true focal was 22.354 mm. M11 tested the isolated alternative: leave the ordinary calibrated cameras fixed, retain equal weights for inlier landmark-view residuals, and use three Huber c=1.345 IRLS steps only in ray fusion. Same fixed constant, fresh synthetic seed, no tuning.
- Fresh GLR-663 GNM-Synth seed **6173175948292711809**, 100 stress plus 100 clean subjects, zero vault reads. Stress RMS worsened **2.24888 -> 2.33806 mm**; candidate-minus-baseline **+0.089179 mm** (10,000-bootstrap 95% CI **[+0.050723,+0.131499]**, only 41/100 improved). Mean face-width absolute error worsened **0.75822 -> 0.78618 mm**. Injected outliers received mean weight **0.45237**, but the weights did not improve the target RMS.
- Clean RMS worsened **0.75876 -> 0.77394 mm**, delta **+0.015180 mm** (95% CI **[+0.013583,+0.016864]**, 0/100 improved), exceeding the +0.01 mm gate. All synthetic gates failed. M11 rejected; no RDF query, threshold tuning, or rerun.
- Runtime **1,713.57 CPU seconds**, GPU VRAM **0 MB**, learned parameters **0**, candidate FP16 size **0 KB** (analytic solver), browser runtime not measured; vault reads 0. Artifact `m11_gnm_synth_20261231_063115_d7720d5db6312949.json`; attempt `m11_fixed_camera_huber_triangulation_attempt.json`; code `m11_fixed_camera_huber_triangulation_lab.py`.


### M12 — shared radial lens-distortion calibration (synthetic gate failed; no RDF query)

- Physical failure mode: smartphone wide-angle lenses can retain radial distortion after perspective calibration. M12 added a fixed one-parameter Brown-Conrady radial model: estimate shared k1 from rigid upper-face correspondences, invert the radial mapping, refit shared focal/principal-point and poses, then fuse rays. Baseline fit the existing pinhole camera model to the same observations. Fresh stress/control seed, zero learned weights, no tuning.
- Fresh GLR-663 GNM-Synth seed **2021777899448416811**, 100 stress subjects with 22–26 mm focal lengths, ±5–8% principal-point offsets, yaw through ±30°, k1 uniformly drawn from [-0.18,+0.18], and 0.55–1.75 px detector noise; plus 100 centered clean controls with k1=0. Stress RMS changed **7.38628 -> 7.38124 mm**, paired delta **-0.005039 mm** (10,000-bootstrap 95% CI **[-0.202625,+0.207161]**, 95/100 improved). It misses the required <=-0.06 mm practical benefit and the interval includes zero. Mean face-width absolute error worsened **9.34743 -> 9.47734 mm**. Mean absolute k1 estimation error was **0.08428**.
- The largest stress regression was **+7.37645 mm**: true k1 **-0.14429**, estimated k1 **-0.01138**; fitted baseline focal was **67.43 mm** and candidate focal hit the **85 mm** bound. This shows the radial correction did not recover the extreme distorted-camera case. Clean RMS was essentially unchanged (**0.77559686 -> 0.77559332 mm**, delta **-0.00000354**, CI **[-0.00000888,+0.00000061]**), so clean gate passed but overall gate failed. M12 rejected with no RDF query or retuning.
- Runtime **3,770.81 CPU seconds**, GPU VRAM **0 MB**, learned parameters **0**, candidate FP16 size **0 KB** (analytic solver), browser runtime not measured; vault reads 0. Artifact `m12_gnm_synth_20261231_073652_1ab9700c0b7b3403.json`; attempt `m12_radial_lens_distortion_attempt.json`; code `m12_radial_lens_distortion_lab.py`.


### M13 — joint focal/principal-point/radial camera calibration (synthetic gate passed; RDF-232 candidate rejected)

- M12 showed that fitting radial distortion after the pinhole solution could not recover strong distortion once the pinhole focal estimate had run to an incorrect value. M13 changes the estimation itself: jointly fit GNM identity, five camera poses, one shared focal length, horizontal principal-point offset, and one shared Brown-Conrady radial k1 from rigid upper-face observations; undistort and equal-view fuse. The baseline is the existing pinhole focal/cx fit and equal-view fusion. One fixed analytic solver, zero learned parameters, no sweep.
- Fresh GLR-663 GNM-Synth seed **16444147355753641236**, 100 radial-distortion stress subjects and 100 clean controls. Stress mean RMS fell **7.91590 -> 1.14518 mm**, paired candidate-minus-baseline **-6.77072 mm** (10,000-bootstrap 95% CI **[-7.82734,-5.71544]**, 98/100 improved). Mean absolute face-width error fell **9.58326 -> 0.39753 mm**; mean absolute k1 error was **0.001323**; focal MAE **0.07284 mm**; all 100 candidate fits reported success.
- Clean mean RMS changed **0.762486 -> 0.764240 mm**, delta **+0.001754 mm** (95% CI **[-0.002226,+0.005832]**, within the +0.01 mm gate). Clean mean absolute k1 error was **0.001261**, focal MAE **0.07417 mm**; all 100 fits succeeded. All frozen synthetic gates passed. Runtime **4,382.20 CPU seconds**, GPU VRAM 0 MB, zero learned parameters, 0 KB analytic weights, browser runtime unmeasured, vault reads 0.
- The first runner start hit a module-alias setup error before completing any subject. The alias was corrected and the same recorded seed was rerun; this was not a changed experiment or seed search. Frozen synthetic artifact: `m13_gnm_synth_20261231_085536_3c1dadf8b8d19a4a.json`; attempt: `m13_joint_radial_camera_fit_attempt.json`; code: `m13_joint_radial_camera_fit_lab.py`.
- Because the synthetic gate passed, the single allowed subject-disjoint RDF-232 five-fold OOF evaluation ran on cached GLR points and registered 5,023-vertex scans with fixed Ridge alpha 500. Fold counts were **47/47/46/46/46**, all 232 subjects were evaluated, and the exact point-to-triangle score was computed for each prediction. Mean exact scan RMS: MediaPipe **6.942328 mm**; static GLR **7.002789 mm**; M1 expression **7.013320 mm**; M13 pinhole ray fusion **7.171957 mm**; M13 joint radial **7.172858 mm**; v11.2 anchor **5.727288 mm**.
- Paired 10,000-resample subject bootstrap, M13 joint radial minus MediaPipe: **+0.230530 mm**, 95% CI **[+0.151886,+0.307569]**, with **75/232** subjects improved. Minus v11.2: **+1.445570 mm**, CI **[+1.276276,+1.617163]**, **27/232** improved. Minus the matched pinhole baseline: **+0.000901 mm**, CI **[-0.052426,+0.056575]**, **110/232** improved; the interval crosses zero and does not demonstrate a meaningful gain. Minus M1 expression: **+0.159537 mm**, CI **[+0.072986,+0.244831]**, **94/232** improved.
- Candidate whole-mesh OOF RMSE was **8.082851 mm**, mean fold-training RMSE **7.679954 mm**, absolute train–OOF gap **0.402897 mm** (gate <=0.15, fail). The three topology checks recorded **0/0/0** flips. The frozen clean-subgroup and <=+0.01 mm clean-regression gates could not be evaluated as a target subset; this RDF cohort contains no predeclared clean subgroup. `S_N` shuffle and `has_rgb=0` drift remain unverified. The evaluation is single-cohort development OOF, not external validation or production evidence. M13 is rejected; no RDF retuning or second query.
- Runtime **11,225.85 s** wall-clock (CPU; **0 MB** GPU VRAM), median per-subject analytic solver time **44.99 s**, p95 **58.65 s**, zero learned parameters, **286** effective per-subject solver degrees of freedom, **0 KB** added learned weights, browser TypeScript runtime unmeasured, and **0** sealed-vault reads. Full results and per-subject records: `m13_rdf232_one_shot_result.json`; terminal attempt record: `m13_rdf232_one_shot_attempt.json`; evaluator: `m13_rdf_oof_once.py`.

#### M13 post-hoc RDF fit-failure diagnostic (descriptive only; no refit or additional query)

- A deterministic read-only analysis of the completed per-subject M13 result found the joint solver returned k1 outside the synthetic stress generator's **[-0.18,+0.18]** range for **232/232** subjects (range **[-31.56,+651.67]**, median **-8.67**). Median fitted rigid-landmark reprojection RMS was **72.82 px** (10th–90th percentile **62.03–83.77 px**); only **86/232** fits reported convergence. The fitted focal hit its 22 mm lower bound for **60** subjects and 85 mm upper bound for **19**.
- Candidate-minus-pinhole exact scan RMS had mean **+0.000901 mm**, median **+0.030971 mm**, SD **0.422337 mm**, and 110/232 subjects improved. Linear correlations of k1 and |k1| with this paired scan difference were **0.0193** and **0.0180**. These descriptive correlations are not causal or a physical lens estimate. The evidence indicates the M13 optimizer is outside its synthetic fit regime on this cached cohort; it does not establish what real RDF lens distortion is.
- Diagnostic artifact `m13_rdf_fit_failure_diagnostic.json`, reproducible script `m13_rdf_fit_failure_diagnostic.py`. No M13 parameters, thresholds, RDF splits, or predictions were changed.

### M14 — physically bounded radial calibration (fresh synthetic run in progress; no RDF query)

- Hypothesis: the unbounded k1 parameter in M13 permits camera solutions with implausibly large radial magnification when the GNM identity/camera model does not fit cached GLR landmarks. The single changed factor is an analytic physical envelope: absolute radial scale change at the most oblique sensor corner <=20%, evaluated using the 22 mm minimum focal and 36x24 mm sensor. This yields |k1| <= 0.20685 in normalized image coordinates, inside the M13 synthetic stress generator's [-0.18,+0.18] support.
- Frozen comparison: M14 bounded joint fit versus the otherwise identical M13 unbounded joint fit. Fresh cryptographic seed, 100 GLR-663 synthetic stress subjects with M13's wide/off-axis/noise/radial distribution and 100 clean controls. Promotion-to-RDF synthetic gate is stress delta <=-0.06 mm with paired 10,000-subject 95% CI upper bound <0 and clean delta <=+0.01 mm. One run only; no RDF fitting or scan metrics are used to design it.
- Code: `m14_physical_radial_envelope_lab.py`; attempt sentinel `m14_physical_radial_envelope_attempt.json`. GPU VRAM 0 MB; analytic solver with 0 learned parameters and 0 KB weights; browser TypeScript timing not measured. Final subject metrics, runtime, and disposition will be appended after the process completes.
