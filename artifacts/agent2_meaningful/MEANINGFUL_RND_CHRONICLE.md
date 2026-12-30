# Agent 2 Meaningful R&D Chronicle

**Updated:** 2026-12-31 (workspace local time)  
**Repository:** `D:\chom\face-studio`, branch `research`, latest committed base `99147d8`  
**Disposition:** M1 and M2 are not promoted. M1 RDF-232 failed before fold training; M2 completed one five-fold RDF-232 comparison and was rejected. M3 passed synthetic stress/control gates, but its RDF-232 one-shot was stopped at user wrap-up before fold fitting; it produced no scan comparison. M5 compression candidates fail their pixel-precision gates. No candidate is promoted. M4 and M6 remain incomplete.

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
- The bridge status check at wrap-up reported an idle NVIDIA L4, but its last heartbeat was 2026-12-30T00:27:07Z while the workspace date was 2026-12-31. AGENTS.md requires a recent heartbeat before submitting a high-performance job. I did not submit a job against the stale worker. Resume M4 after the user starts/reconnects the Colab worker and its heartbeat is recent; this is a concrete environment blocker, not evidence that M4 passed.

## M5 — GLR-Small storage compression (one fixed INT8 candidate evaluated; rejected)

- The source is the pinned local GLR-Small FP32 TFLite model (33,359,088 bytes; SHA-256 `3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174`). The one fixed converter stores 237 large constants as symmetric per-channel INT8 and inserts standard CAST+MUL restoration before the original FP32 operators. It uses pure Python FlatBuffers and NumPy; no TensorFlow conversion or parameter sweep.
- One 10-image, hash-verified RealDenseFace validation comparison produced an **8,805,268-byte (8.40 MiB)** candidate, a **73.6%** raw reduction. Maximum Euclidean landmark drift was **59.9125 px** (target <0.12 px); minimum variance correlation was **0.98886** (target >0.9999). Both accuracy gates failed decisively. Candidate rejected; no retuning.
- Existing FP16-storage evidence on the same 10-image protocol produced 16,759,932 bytes (15.98 MiB), maximum Euclidean drift **0.91136 px** (target <0.02 px; fail), with minimum variance correlation 0.9999953 (pass). FP16 also fails its precision gate.
- Timing/complexity: INT8 repack 4.38 s; paired CPU inference 5.13 s for 10 images (about 513 ms/image); GPU VRAM 0 MB; 8,312,888 constant values unchanged in count, stored as INT8 plus per-channel scales; 474 restore operators; browser TypeScript runtime not measured. This artifact tests detector output precision only. Since its 2D gate fails, no 3D RDF evaluation was spent and no 3D parity claim is made.
- Artifacts: `m5_compression/m5_int8_parity.json`, `m5_compression/glr_head_small_int8_per_channel.tflite`, script `scripts/agent2_meaningful/m5_int8_repack_lab.py`; FP16 comparator `artifacts/agent2_fp16_litert/python_parity.json`.

## M6 — scan–rescan repeatability

Not run yet. Pair-draw subject-level TEM/ICC and a frozen consistency-preserving candidate remain outstanding.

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


## Closeout status

- The requested actual-scan comparison is the completed M2 five-fold evaluation above. MediaPipe scored 6.9423 mm and M2 scored 8.0831 mm exact scan-surface RMS; M2 was worse by +1.1408 mm (paired 95% CI [+0.2809, +2.7186]). The existing v11.2 anchor scored 5.7273 mm.
- M1 and M3 do not have completed RDF-232 scan comparisons: M1 failed before fitting; M3 was stopped before fold fitting at wrap-up. Their single-use attempts must not be rerun.
- No candidate passed all requested promotion gates. `has_rgb=0` drift remains unverified for M2/M3; the M2 triple-reference flips were 0/0/0.
- Across reported experiments, the sealed blind vault was never read.


## Latest continuation checkpoint — M4/M5

- The only new M5 run was one predeclared per-channel INT8 storage candidate on the fixed 10-image validation set. It is rejected from its measured >59 px error; no threshold or scale search followed.
- The M4 high-compute run remains unsubmitted until the required Colab L4 heartbeat is live and recent. The queue reported one existing Agent 3 job; no queue entry was modified.
