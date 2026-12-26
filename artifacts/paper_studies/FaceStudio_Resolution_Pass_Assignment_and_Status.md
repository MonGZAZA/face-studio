# Face Studio Resolution & v5 Upgrade Pass

## Complete assignment and verified handoff

**Role:** Agent 2 (Theoretical Analysis, Dense-Scan Metrology & Active Capture Lead)
**Workspace:** `D:\chom\face-studio`
**Handoff status:** Partially complete. Verified results and unresolved work are separated below. This document contains the complete assignment so the receiving model does not need the original attachment or repository access.

## Assignment (full text)

You are **Agent 2 (Theoretical Analysis, Dense-Scan Metrology & Active Capture Lead)** on **Face Studio**. Thank you for your clean handoff and split-integrity audit. Meanwhile, **Agent 1** has completed **CGF-Net v5** (commit 63e7884, exported in artifacts/cgf_v5_summary.json, artifacts/cgf_v5_checkpoints/, and artifacts/cgf_v5_model_export.json, and may also write artifacts/cgf_v5_1_*).

Your mission now is a **rigorous, zero-leakage Resolution & v5 Upgrade Pass** across your isolated files ONLY (scripts/eval_dense_scan_surface.py, scripts/study_shapley_and_transfer.py, scripts/study_active_nbv.py, scripts/render_paper_studies.py, src/research/captureGuidance.ts, `src/research/__tests__/captureGuidance.test.ts`, and artifacts/paper_studies/). **Do NOT modify Agent 1's training files or src/research/cgfNet.ts.** Keep peak VRAM below 2.5 GB, exclude Texas 3DFRD, preserve strict subject-disjoint splits, and treat the 11 locked validation subjects strictly as evaluation-only (zero fitting, threshold tuning, or calibration on locked validation).

---

### Execute These 4 Targeted Upgrades in Order

#### Task A — Complete Full-Cohort 5,023-Vertex Scan Metrology & Settle the Ratio-Gap Proof (scripts/eval_dense_scan_surface.py)
1. **Expand from 11 Locked Subjects to All 232 OOF + 11 Locked Subjects Across Generations:** Your GPU point-to-triangle kernel used only 30.1 MiB VRAM. Run exact point-to-triangle surface distance (whole-face and all 8 regions, both pre-ICP and post-rigid-upper-face-ICP) across **both** the 232-subject 5-fold OOF predictions and the 11 locked validation subjects for: **B0**, **CGF-v3-Full**, **CGF-v5-Stage1**, **CGF-v5-E3-Control**, and **CGF-v5-Full** (plus **CGF-v5.1-Full** if present in artifacts/). Compute 10,000-resample subject-paired bootstrap 95% CIs for CGF-v5-Full minus B0 and CGF-v5-Full minus CGF-v5-E3-Control directly on continuous 5,023-vertex FLAME surfaces!
2. **Quantify the Exact Cause of the 14.950% vs. 7.176% Ratio Gap & Physical Cause of the 33.9% Tangent Component:**
   - Using your measured 4-anchor mapping vectors (1.20 mm mean / 2.72 mm max), propagate the exact chordal shift on bilateral alare and endocanthion into alar-width / ICD ratio percentage points across the 232 + 11 scans—proving quantitatively how much of the 7.77 pp gap (14.950% direct scan vs. 7.176% mapped-468) is deterministic coarse-mesh chordal inset versus continuous surface reconstruction error, and verify how much detached baryRef closes that exact gap.
   - Test whether the 33.9% tangent squared displacement correlates across subjects with FLAME template aspect/scale sliding on interior sheet vertices (forehead/cheeks/jaw) versus anatomical ridge error, settling its geometric origin.

#### Task B — Resolve the Shapley Discrepancy & Unlock MICA 4-Landmark Transfer (scripts/study_shapley_and_transfer.py)
Your v3 run revealed r_s = 0.240 (LOO vs. Shapley) and r_s = -0.070 (learned u_hat vs. Stage-1 Shapley). Settle the exact mathematical cause via three controlled fixes:
1. **Eliminate Subset-Mean & Operator Confounds:**
   - Never substitute naive subset arithmetic means for fuseShape inputs when evaluating CGF checkpoints—compute exact fuseShape baseline and exact sub-coalition meshes so Stage 1A/1B sees valid inputs.
   - Evaluate **same-operator attribution** separately: (i) pure B0 fuseShape 31-subset Shapley vs. B0 LOO vs. u_hat trained on U_B0, and (ii) CGF-v5-Stage1 31-subset Shapley vs. Stage-1 LOO vs. v5's bilevel U_aniso utility head!
2. **Cardinality-Stratified / Stereo-Valid Truncated Shapley (|S| >= 3 vs. Full |S| >= 1):**
   - Full 31-subset Shapley puts 20% of its weight on |S|=1 monocular singletons and 30% on |S|=2 pairs where 3D triangulation is underdetermined! Compute exact marginal correlations by coalition size (k = 1, 2, 3, 4) AND compute **Stereo-Valid Truncated Shapley** (averaging marginal contributions strictly over overdetermined coalitions |S| in {3, 4, 5}). Report Spearman, Pearson, sign accuracy, and pairwise accuracy with 10,000 paired bootstrap CIs—testing directly whether singleton stereo degeneracy explains the drop from |S|=4 LOO to full |S|>=1 Shapley!
3. **Execute Cross-Backbone Utility Transfer on Cached MICA 4-Landmark Per-Photo Records:**
   - You noted the audited MICA per-photo cache supplies 4 metric landmarks per image! Verify which 4 landmarks they are (e.g., bilateral alare + endocanthion or canonical nasal/ocular anchors). On all matched subjects/views, compare **Uniform 5-photo MICA landmark/ratio fusion** against **Frozen CGF-v5 regional utility-weighted MICA fusion** (using predicted nose/eye utilities with zero re-training!) with 10,000-resample paired bootstrap 95% CIs on direct scan refRatio MAPE and landmark RMSE after similarity alignment. Document exact coordinate/scale handling.

#### Task C — Fix Neural NBV Replay & Test Quality-Heterogeneous Capture Pools (scripts/study_active_nbv.py)
Fix the two approximations that masked neural NBV gains on the 11 locked subjects (keep all 11 subjects strictly evaluation-only, and document why subjects 3 and 4 lack 5-view rows in split_integrity_audit.json):
1. **Exact Pipeline Replay + True Neural Oracle:** For every candidate 5th view v in the 24-camera pool given a 4-view context C, run the **exact fuseShape(C union {v})** and its **5 exact 4-view leave-one-out fuseShape meshes** into frozen **CGF-v5-Full** (and **CGF-v5-Stage1**), replacing both the naive MediaPipe subset-mean approximation and the DLT oracle with the **true frozen CGF-v5 neural oracle**.
2. **Two Realistic Evaluation Regimes (Explaining When Learned NBV Beats Yaw Spread):**
   - **Regime 1 (Clean Studio Frontal-Clustered 4-View Start):** Starting from 4 near-frontal/one-sided views (yaw within [-15 deg, +15 deg] or missing right/left oblique), compare Random, Max-Yaw-Spread, Pure Eigenvalue Gain, Combined CGF-v5 Active NBV, and True Neural Oracle on whole-face RMSE, nose RMSE, dense 5,023-scan surface RMSE, tip projection error, and baryRef MAPE.
   - **Regime 2 (Realistic Smartphone Quality-Heterogeneous Pool):** Simulate real user capture where 4 of the extreme-yaw candidate views in the 24-camera pool suffer realistic capture degradation (landmark jitter / blur / partial self-occlusion matching our corruption stress protocol). Test whether quality-blind Max-Yaw-Spread degrades by picking corrupted extreme-yaw views while Combined CGF-v5 Active NBV (eigenvalue gain + predicted utility/epipolar consistency) avoids corrupted views and wins with paired 95% bootstrap CIs < 0!
3. Verify src/research/captureGuidance.ts remains zero-dependency, passes npx vitest run `src/research/__tests__/captureGuidance.test.ts` under the 2 ms budget, and passes npm run typecheck.

#### Task D — Upgrade Publication Figures, Occupancy Audit & Consolidated LaTeX Tables (scripts/render_paper_studies.py)
1. **Yaw/Pitch Bin Occupancy Audit:** Export exact sample counts per (yaw, pitch) cell in artifacts/paper_studies/heatmap_bin_occupancy.json; mask or hatch any cell with n < 10 observations in the SVG heatmaps so sparse camera-rig angles never create visual artifacts.
2. **Upgrade All Plots & Curves to CGF-v5 (plus v3/E3/B0 comparisons):** Regenerate SVG calibration scatterplots (showing both Stage-1 and Full/Readout slopes for tip projection and alar width), k = 0, 1, 2, 3 paired corruption curves (highlighting CGF-v5's conformal OOD protection vs. E3-Control), and cardinality-stratified Shapley plots.
3. **Consolidated Master LaTeX Tables (artifacts/paper_studies/results_table.tex & REPORT.md):** Produce clean, Overleaf-ready booktabs tables consolidating:
   - **Table 1:** Main 232-subject CV + 11-locked-subject continuous **5,023-vertex dense scan distance** + mapped-468 RMSE + refRatio / baryRef / tgtRatio across B0, E3-Control, CGF-v3, and CGF-v5 (with 10,000-resample paired 95% CIs).
   - **Table 2:** Full vs. Truncated (|S|>=3) Shapley attribution, operator sign-flip analysis, and MICA per-photo transfer.
   - **Table 3:** Exact-replay Active 5th-View NBV across Clean Studio and Quality-Heterogeneous capture pools.

Run all scripts end-to-end, verify zero split leakage in split_integrity_audit.json, and write a clear, self-contained summary in artifacts/paper_studies/REPORT.md.

---

## Verified status snapshot

This status snapshot was checked against the workspace report and JSON artifacts on 2026-12-25. It is evidence-limited: a file existing does not by itself establish that every requested protocol was met.

### Completed or substantially completed

- **Split integrity:** `split_integrity_audit.json` reports 232 unique OOF source identities over five held-out folds (47/47/46/46/46), zero topology flips, no overlap with the 13-source validation manifest, and 11 cached locked subjects. Validation subjects 3 and 4 have candidate detector rows but are absent from both prior-surface prediction export and validation geometric cache; the upstream omission reason is not recorded.
- **Dense scan evaluation:** Exact point-to-triangle evaluation against registered continuous scan triangles is present for B0, v3 Full, v5 Stage1/E3/Full, and v5.1 Stage1/E3/Full OOF predictions (232 subjects), plus locked scan outputs for the available models. The evaluator scores 468 predicted vertices against 5,023-vertex scan topology, whole face and eight regions, pre-ICP and post-rigid-upper-face ICP; reported CUDA peak is about 30.1 MiB. For v5 Full, OOF paired deltas are -3.388 mm vs B0 (95% CI [-3.486, -3.292]) and -0.067 mm vs E3-Control ([-0.125, -0.009]) pre-ICP; post-ICP deltas are -2.676 mm ([-2.950, -2.399]) and -0.021 mm ([-0.101, 0.061]). The report must still distinguish the requested 5,023-vertex scan surface from the 468-vertex prediction surface.
- **Ratio-gap evidence:** v5.1 Full same-prediction direct scan versus mapped-468 MAPE is 9.971% versus 4.591% on OOF (gap 5.380 pp, CI [4.593, 6.171]) and 12.303% versus 5.978% on locked (gap 6.325 pp, CI [3.106, 9.692]). Mean/max four-anchor mapping error is 1.198/2.718 mm OOF and 1.183/2.490 mm locked. Detached baryRef reduces OOF direct MAPE by 0.527 pp (~9.8% of that gap), but full endpoint-wise propagation and the separate requested 14.950% vs 7.176% protocol are not settled. Current report says not to assign the entire gap to chordal inset.
- **Publication:** Occupancy JSON exists; the renderer masks/hatches cells below n=10. v5 calibration and corruption SVGs, Shapley cardinality plot, LaTeX table, and report exist. However, the current table/report and plots do not satisfy all requested consolidated results, especially exact Shapley and exact v5 NBV; regenerate after those studies or explicitly mark unavailable.
- **Capture guidance:** The implementation is zero-dependency and includes per-frame sharpness, occlusion-free and perspective-quality inputs that downweight degraded frames and can trigger specific repair prompts. Prior recorded checks passed typecheck and capture-guidance tests; rerun if code changed. Keep the requested <2 ms budget as an explicit acceptance criterion.

### Incomplete or blocked

- **Task A:** The full cohort continuous-scan comparisons are available, but the exact endpoint chordal shift attribution for the 14.950% vs 7.176% target gap and the across-subject physical explanation of 33.9% tangent displacement are not established. Do not infer them from aggregate MAPE.
- **Task B:** Existing Shapley runs use subset arithmetic-mean meshes in at least the relevant v3/Stage1 analysis, not exact `fuseShape` coalitions. The requested B0 and v5 same-operator 31-coalition Shapley, cardinality-stratified/truncated results with paired CIs, and sign-flip analysis remain outstanding. MICA cache audit establishes four subjects, two photos each, and four landmarks in order: alar right, alar left, inner eye right, inner eye left. There are no matched CGF-v5 utility predictions cached for those photos; the five-photo utility transfer has not been measured.
- **Task C:** Existing neural NBV results use a subset-mean approximation and a v3 neural model; DLT-selected oracle is not the requested frozen v5 neural oracle. Exact v5 Full and Stage1 `fuseShape` replay, both clean clustered and degraded smartphone-like candidate regimes, and the paired metric comparisons remain outstanding. Subjects 3 and 4 must stay excluded unless their exact target/cache rows are recovered without leakage.
- **Task D:** The occupancy audit and several figures exist, but the three complete tables requested (including full-vs-truncated Shapley, MICA transfer, and exact-replay NBV) cannot be claimed complete while their underlying studies are missing. Refresh the report after remaining work and label genuinely unavailable results.

## Handoff instructions to the next model

Continue from the existing workspace. First inspect `artifacts/paper_studies/REPORT.md`, `split_integrity_audit.json`, and the relevant result JSON files before rerunning anything. Preserve unrelated dirty/untracked workspace changes. Work only in the assignment-owned files and `artifacts/paper_studies/`. Never edit Agent 1 training files or `src/research/cgfNet.ts`; exclude Texas 3DFRD; keep VRAM below 2.5 GB; preserve subject-disjoint folds; keep the 11 locked subjects evaluation-only. Do not describe approximate subset means as exact `fuseShape`, a DLT selector as a neural oracle, or four-subject/two-photo MICA as five-photo evidence. Complete the unresolved analyses where exact inputs are available; otherwise give the precise blocker and evidence.


## Progress update — 2026-12-26

This section supersedes stale status claims above where it describes work completed after the original snapshot. The task is not complete yet; exact active-view replay and several publication requirements remain outstanding.

### Completed in the latest pass

- **Task A, endpoint and tangent analyses:** Ran exact B0 `fuseShape` endpoint comparisons on 232 OOF and 11 locked subjects. The locked direct scan versus mapped-468 target ratio APE is 14.951% versus 7.176%, a paired 7.775 percentage point difference (95% CI 5.203 to 10.611). OOF values are 12.121% versus 5.457%, delta 6.664 pp (5.977 to 7.377). Propagated mapped endpoint shifts and evaluated a detached B0 baryRef readout. The readout does not close the target-definition gap. Since APE is an absolute error, the target shift cannot be treated as an additive error decomposition. The measured tangent association is stronger for interior-sheet mismatch (Pearson 0.800, CI 0.689 to 0.881) than for ridge normal error (0.012, CI -0.083 to 0.134); template scale association is modest (0.150, CI 0.046 to 0.263). Evidence supports association, not a causal physical explanation.
- **Task B, exact same-operator coalition work:** Ran all 31 nonempty five-view coalitions and full-context LOO through production `fuseShape` for B0 on 232 OOF plus 11 locked subjects. Also ran fold-isolated CGF-v5 Stage1 with exact B0 coalition and LOO inputs; no Agent 1 files were changed. OOF B0 LOO versus full Shapley Spearman is 0.755 (paired bootstrap CI 0.712 to 0.801). Stereo-valid truncated versus full is 0.913 (0.897 to 0.938). OOF v5 Stage1 LOO versus exact Shapley is 0.716 (0.652 to 0.761); `U_aniso` versus exact Shapley is 0.224 (0.145 to 0.340). GPU peak for the v5 exact-input fold run is 275.2 MiB. Full results and 10,000-resample intervals are in the two exact Shapley JSON files.
- **Tables and report:** Regenerated `REPORT.md` and `results_table.tex`, added exact B0 and v5 Stage1 Shapley rows, and compiled the LaTeX tables successfully with Tectonic. The table still marks exact NBV as not run and MICA transfer as unavailable.
- **Capture guidance checks:** `npm run typecheck` passed; `npx vitest run src/research/__tests__/captureGuidance.test.ts` passed all 6 tests. The test duration was 250 ms overall; the requested per-call 2 ms budget is not separately instrumented by this test output.

### Still required before claiming completion

- **Task C:** `scripts/study_active_nbv.py` still dispatches the existing DLT and approximate v3 mean-built studies. Exact per-candidate v5 Stage1/Full `fuseShape` replay, the true neural oracle, clean clustered and quality-heterogeneous regimes, dense surface/tip/baryRef policy metrics, and paired comparisons are not implemented. Do not describe the existing DLT oracle or v3 approximate replay as satisfying this task.
- **Task B MICA:** The available cache has four subjects and two photos per subject, with anchors ordered alar-right, alar-left, inner-eye-right, inner-eye-left. Five-photo uniform versus frozen v5 utility-weighted fusion remains unmeasured.
- **Task D:** Occupancy audit and figures exist, and the updated table compiles. The three tables are not yet complete to the assignment specification because Table 3 has no exact NBV results, Table 2 has no MICA transfer, and the full requested per-cell CI/metric consolidation is incomplete. The regenerated v5 calibration visualization currently shows aggregate slopes, while the saved scatter is Stage1 only; separate Stage1 and Full/readout scatter slopes are not both demonstrated.
- **Locked subjects 3 and 4:** The audit confirms 13–24 detected candidate views for those identities, but both are absent from the cached model replay export and validation geometric cache. The upstream reason is not recorded in inspected artifacts. Keep them excluded from scoring unless valid target/cache records are recovered without leakage.

### Files to resume from

- `scripts/eval_dense_scan_surface.py`
- `scripts/study_shapley_and_transfer.py`
- `scripts/study_active_nbv.py`
- `scripts/render_paper_studies.py`
- `artifacts/paper_studies/REPORT.md`
- `artifacts/paper_studies/results_table.tex`
- `artifacts/paper_studies/b0_exact_fuseshape_shapley.json`
- `artifacts/paper_studies/cgf_v5_stage1_exact_fuseshape_shapley.json`
- `artifacts/paper_studies/b0_chordal_baryref_analysis.json`
- `artifacts/paper_studies/tangent_template_sliding_association.json`

Preserve all unrelated dirty/untracked files. Work only within the assignment-authorized paths. Never edit Agent 1 training code or `src/research/cgfNet.ts`; keep locked subjects evaluation-only, no Texas 3DFRD, strict subject-disjoint folds, and VRAM below 2.5 GB.

## Progress update — exact active-view pass

This is the latest status and supersedes the earlier statement that Task C had not been run.

### Task C completed on available locked records

- Implemented `scripts/study_active_nbv.py` as an exact production replay. For each of 11 scored locked subjects, it selects a target-free four-view frontal cluster with yaw inside +/-15 degrees, then evaluates every remaining detected candidate in two regimes. Subjects 3 and 4 remain excluded because they have no cached locked target or geometric-cache row; the upstream reason is not recorded.
- Replayed **348 candidate/regime cases** with **2,088 exact `fuseShape` calls**: each full five-view input plus five exact four-view leave-one-out meshes. Used the production Thai profile prior, thin-prior depth, perspective disabled, and existing view weights. Frozen v5 Stage1 and Full checkpoints consumed those exact meshes/features; no validation fitting occurred. The saved topology guard reported zero flips. Peak CUDA allocation was **49.4 MiB**.
- The quality-heterogeneous regime marks the four most extreme-yaw remaining candidates per subject with deterministic XY jitter equivalent to 0.8 cm at measured iris-center IPD and far-side landmark weights of 0.15. This is a synthetic proxy and not a phone cohort. Combined v5 active selection chose **0/11** marked candidates; max-yaw chose **11/11**.
- Results are mixed. In the heterogeneous regime, combined minus max-yaw whole-face RMSE for v5 Stage1 is **-0.316 mm** (paired 95% CI **[-0.620, -0.010]**). For v5 Full it is **+0.476 mm** (**[+0.046, +0.921]**): Full did not win on whole-face RMSE despite avoiding marked views. Do not claim a blanket learned-NBV win. All policy metrics, 10,000-resample intervals, candidate scores, neural oracles, scan surface scores, and exact replay files are in `active_nbv_v5_exact_replay.json`, `v5_exact_nbv_fuseshape_input.json`, `v5_exact_nbv_fuseshape_replay.f32`, and `v5_exact_nbv_fuseshape_runner.mjs`.

### Publication and check updates

- `results_table.tex` now has three compiled booktabs tables. Table 1 includes all requested v5 Stage1/E3/Full and B0/v3 rows where predictions exist, dense scan and subject-bootstrap intervals, and direct/mapped ratio intervals. Table 2 includes exact B0 and v5 Stage1 results plus utility-head sign agreement; MICA transfer remains marked unavailable. Table 3 includes both exact NBV regimes and all six policies for Stage1 and Full.
- The calibration scatter now shows subject-level v5 Stage1 and Full tip-projection and alar-width slopes with 10,000-resample intervals. Cardinality and yaw/pitch heatmaps use exact v5 Stage1 coalition results; `heatmap_bin_occupancy.json` records exact counts and the SVG plots mask/hatch cells below 10 observations.
- `npm run typecheck` passed. `npx vitest run src/research/__tests__/captureGuidance.test.ts` passed all 6 tests, including its <2 ms per-call assertion.

### Remaining limitation

The MICA cache has exactly two photos per subject, four subjects total, and four 3D anchors per photo (alar right, alar left, inner eye right, inner eye left). It does not contain the requested five-photo cohort or 468-point per-photo features needed by the frozen v5 utility encoder. The existing uniform two-photo ratio result is documented, but five-photo frozen utility-weighted transfer is not supportable from these records. The ratio APE target-definition gap has been measured on identical B0 predictions; because it is an absolute-error metric, its change is not an additive decomposition into chordal and reconstruction-error terms. Tangent/template associations remain descriptive rather than causal.

The full mission is still not complete because the requested five-photo MICA transfer cannot be run from the inspected cache, and the endpoint APE gap does not admit the requested additive physical attribution. Keep these limits visible in any next handoff.


## Progress update — five-photo MICA cache audit (2026-12-26)

This audit supersedes the earlier MICA descriptions above. Those statements referred to `artifacts/paper_studies/mica_transfer_availability_audit.json`, which audited a separate iBUG 3dMDLab cohort (4 subjects, 2 photos each); it did not cover the RealDenseFace validation cache.

### Evidence now verified

- `research-data/realdenseface-av256-validation/mica-predictions-{1..13}.json` contains **13 subjects × 5 photos**. Every one of the 65 `photo_sha256` entries matches, in order, the corresponding five hashes in `face-studio-replay.json`. These are the same five-photo validation records, not a separate cohort.
- Each MICA photo prediction contains four metric landmarks in millimeters, in stored order: **alar right, alar left, inner eye right, inner eye left**. The `reference-ratios.json` rows for all 13 subjects identify their source subject/frame and provide direct scan anchors and `ratio`. This means the five-photo records and direct scan ratio targets are matched for 13 subjects, including subjects 3 and 4 in this distinct five-photo cache. Do not transfer this fact to the separate 24-camera NBV replay, where subjects 3 and 4 still lack cached target/geometric rows.
- As a descriptive uniform-fusion baseline, taking the ratio from each saved five-photo aggregated `landmarks_mm` and comparing it with the corresponding direct scan `ratio` gives **12.048% MAPE (n=13)**. This is a point estimate only; it is not the requested aligned landmark RMSE analysis or a comparison against frozen v5 utility weighting.

### Remaining MICA limitation

The five-photo replay stores MediaPipe landmark arrays (468 points per photo), Face Studio 128-value features, and timing records. It does **not** store the calibrated per-photo camera rays/poses, exact production `fuseShape` meshes, or exact v5 feature tensors needed by `build_view_features_from_lm` and the frozen regional utility encoder. The existing v5 utility model consumes geometry-conditioned per-view features. Reconstructing those from image landmarks alone would introduce a new approximate pipeline and would not meet the assignment’s frozen exact-input transfer requirement. No utility scores were found or generated for these 65 photos. Therefore the five-photo MICA uniform baseline is now identified and its ratio MAPE is measurable, while frozen v5 utility-weighted fusion, paired MAPE bootstrap, and similarity-aligned landmark RMSE remain uncomputed. Do not call the transfer complete or claim there is no five-photo cache.

### Instructions for the receiving model

Resume from the current workspace and read the listed artifacts before editing. The exact Task A, B, C, and D assignment is reproduced at the top of this document. Most requested analyses are now implemented, including exact B0/v5 Stage1 Shapley coalitions and exact v5 NBV replay; preserve the mixed Full-model NBV result and the causal limitations. The highest-value remaining work is to determine whether the missing five-photo view geometry and exact v5 feature inputs can be recovered from authorized existing artifacts without fitting on locked data or fabricating poses. If they cannot, report the specific missing input and retain the uniform MICA baseline as descriptive only. Refresh `REPORT.md`, `results_table.tex`, and this DOCX only when the evidence supports the added result. Keep the original restrictions: edit only the assignment-owned files, never Agent 1 training code or `src/research/cgfNet.ts`; exclude Texas 3DFRD; keep strict subject-disjoint folds; treat the 11 locked subjects as evaluation-only; and keep VRAM below 2.5 GB.


## Progress update — exact five-photo MICA transfer (2026-12-26)

This update supersedes the preceding MICA limitation paragraphs. Exact calibrated camera mappings were recovered from the 24-camera manifest: each MICA photo SHA-256 matches one `stagedSha256` entry, and the cached candidate landmarks for detected views agree with the matching five-photo Face Studio replay landmarks. Subjects 3 and 4 have MICA predictions and direct scan targets, but their five-photo Face Studio replay rows are explicitly marked missing; each has one missing view in the candidate detector cache. They are excluded from this utility comparison, leaving 11 scored identities.

Implemented `--mica-v5-transfer` in `scripts/study_shapley_and_transfer.py`. The study replays each five-view set and all five exact four-view leave-one-out sets through production `fuseShape`, then passes those exact meshes and hash-matched 468-point Face Studio landmark observations through frozen v5 Stage1 and Full utility encoders. No checkpoint is retrained or calibrated on the MICA subjects. MICA’s stored order is alar right, alar left, inner eye right, inner eye left; coordinates are retained in the MICA metric millimeter frame for fusion. Uniform fusion is the arithmetic mean of the five per-photo anchor predictions. Utility fusion uses normalized softplus regional utility per anchor: nose for both alare, right_eye for right inner canthus, and left_eye for left inner canthus. Fused four-anchor sets are similarity-aligned to direct scan reference anchors for landmark RMSE; ratio is computed before alignment.

For n=11, uniform fusion gives direct scan ratio MAPE **12.101%** (95% subject-bootstrap CI **[8.317%, 15.780%]**) and similarity-aligned four-anchor RMSE **1.860 mm** (**[1.602, 2.123]**). Frozen v5 Stage1 utility fusion gives **12.074%** MAPE and **1.826 mm** RMSE. Paired candidate-minus-uniform deltas are **-0.028 pp** (95% CI **[-0.376, +0.302]**) and **-0.034 mm** (**[-0.075, +0.002]**), respectively. Frozen Full utility gives the same point deltas; both CIs cross zero, so improvement is not demonstrated. Full per-subject scores, weights, hash/camera mapping, exclusions, and paired bootstrap outputs are in `artifacts/paper_studies/mica_v5_utility_transfer.json`. The summary is now included in Table 2 of `results_table.tex` and in `REPORT.md`; the LaTeX table compiled with Tectonic.

The older `mica_transfer_availability_audit.json` describes a separate iBUG 3dMDLab cohort (4 subjects × 2 photos) and must not be presented as the RealDenseFace cache. `mica-comparison.json` and the `mica-predictions-{1..13}.json` files describe the five-photo RealDenseFace validation cohort.

### Current completion state

Task B’s requested five-photo MICA transfer is now measured for the 11 subjects with exact Face Studio inputs, with a precise n=2 exclusion reason; it is not an all-13 result. The overall assignment remains incomplete: Task A’s requested additive causal attribution of an absolute APE gap to chordal shift versus continuous-surface reconstruction error is mathematically unsupported by the current metric, and tangent associations are not causal proof. Preserve those limitations. Task C is complete for the available 11 locked replay targets; the heterogeneous result is mixed (Stage1 wins vs max-yaw on whole-face RMSE, Full loses), and the corruption is synthetic. Continue any other missing requirement from the original assignment at the top of this document; do not mark the whole mission complete based only on this MICA result.


## Progress update — full 13-subject MICA transfer (2026-12-26)

This supersedes the immediately preceding n=11 MICA update. The two missing extreme-view detections for subjects 3 and 4 were recovered using the project’s frozen `public/models/face_landmarker.task` on each SHA-256-verified image, cropped to the manifest bbox expanded by 15%, then mapped back to full-image normalized x/y and z coordinates. Their other four photos use cached hash-matched candidate detections. Per-view provenance is recorded in `mica_v5_utility_transfer.json`; no subject was excluded. The study now covers **13 subjects and 65 matched photos**, with 10,000 subject-bootstrap resamples.

Full-cohort uniform MICA fusion gives **12.048%** direct-scan ratio MAPE (95% CI **[8.444%, 15.522%]**) and **1.830 mm** similarity-aligned four-anchor RMSE (**[1.583, 2.085]**). Frozen Stage1 utility weighting gives **12.010%** MAPE and **1.800 mm** RMSE. Paired candidate-minus-uniform changes are **-0.038 pp** (95% CI **[-0.341, +0.249]**) and **-0.030 mm** (**[-0.066, +0.001]**). Frozen Full yields the same paired point changes. Both paired intervals cross zero; improvement is not demonstrated. The exact-input, coordinate, per-subject, utility-weight and image-hash audit is saved in `artifacts/paper_studies/mica_v5_utility_transfer.json`. The renderer and LaTeX Table 2 now include this n=13 result.

The main assignment remains open on Task A’s causal interpretation requirement and any remaining publication-specification gaps. In particular, the absolute APE difference is an exact paired score change when switching target definitions, but it is not an additive decomposition of reconstruction error; maintain this limitation and do not claim that chordal inset accounts for a causal fraction of the gap.


## Progress update — exact ratio target-swap counterfactual (2026-12-26)

The Task A target comparison is now reported as a counterfactual score effect, rather than an additive error decomposition. In `b0_chordal_baryref_analysis.json`, each B0 prediction is held fixed and only the ratio target is swapped between the direct registered scan anchors and the mapped 468 target. On locked subjects the direct-minus-mapped APE difference is **7.775 pp** [95% CI **5.203, 10.611**], and the mapped target yields lower APE in **11/11** cases. OOF difference is **6.664 pp** [**5.977, 7.377**], with mapped target lower in **206/232** cases. Mean signed relative error is 13.353% against scan ratios and 5.117% against mapped targets on locked subjects; the signed difference is 8.236 pp [4.709, 11.486]. Endpoint transfer separately measures locked mapped-minus-scan alar width **+0.668 mm**, ICD **-1.473 mm**, and ratio shift **+7.681%**. Thus the measured APE gap is exactly the score change from the target-definition swap for these fixed predictions. It does not estimate an additive share of “chordal inset” versus continuous-surface reconstruction error because absolute relative error is nonlinear and changes sign subject by subject. Detached train-only baryRef is **15.002%** locked APE and does not close the gap. This is the strongest valid conclusion supported by the data.



## Progress update — saved Agent 1 checkpoint attribution (2026-12-26)

This closes the saved-checkpoint follow-up identified above. The original frozen `artifacts/cgf_v5_checkpoints/CGF-v5-Stage1.pt` was run on all 31 exact production `fuseShape` coalitions for each of the 11 locked subjects, reusing the saved exact B0 coalition meshes and the corresponding exact leave-one-out meshes as v5 inputs. Locked targets were used only to score coalition losses. No fitting, threshold tuning, or calibration used locked validation. OOF is omitted for this checkpoint because it was trained on the OOF identities; the separate fold-isolated exact-input study remains the OOF analysis. The saved checkpoint produced zero topology flips, maximum Shapley additivity residual **2.7e-15 mm**, and peak CUDA allocation **20.1 MiB**.

For the saved checkpoint on locked n=11, LOO versus exact Shapley has Spearman **0.550** [95% CI **0.376, 0.664**], Pearson **0.527**, sign accuracy **85.0%**, and pairwise accuracy **68.4%**. Frozen `U_aniso` versus exact Shapley is Spearman **0.073** [**-0.140, 0.271**], Pearson **0.061**, sign accuracy **77.5%**, pairwise accuracy **50.7%**. Stereo-valid truncated versus full Shapley is Spearman **0.805** [**0.637, 0.824**], Pearson **0.667**, sign accuracy **80.0%**, pairwise accuracy **79.5%**. These saved-checkpoint locked results are now in Table 2 and `REPORT.md`, with the complete per-subject/cardinality JSON at `artifacts/paper_studies/cgf_v5_saved_stage1_exact_locked_shapley.json`. The table compiled successfully with Tectonic.

The current worktree now includes the complete 13-subject MICA comparison, exact B0 and fold-isolated v5 Stage1 OOF/locked coalition study, and the original saved v5 Stage1 locked coalition result. Task A’s APE target-swap conclusion remains as documented: exact score sensitivity is measured, while an additive physical error-share decomposition is not mathematically supported by absolute relative error.

## Progress update — v5.1 publication table and refreshed handoff (2026-12-26)

The consolidated Table 1 and report now include the existing CGF-v5.1 Stage1, E3-Control, and Full evaluations for both subject-held-out OOF (n=232) and locked validation (n=11). Each row points to its saved 468-point prediction export and continuous registered-scan surface evaluation. Dense-surface pre/post upper-face ICP means and subject-bootstrap intervals are included where available; the corresponding model summary provides whole-face and direct/mapped ratio metrics. This closes the missing v5.1 publication-row gap.

The same publication now includes the previously absent frozen CGF-v3 Full locked scan-surface evaluation: n=11, pre-ICP mean 2.669 mm [2.263, 3.118], post-ICP mean 2.513 mm [2.065, 3.026], and 468-point RMSE 6.126 mm [5.473, 6.697]. The saved Agent 1 v5 Stage1 checkpoint exact-coalition locked result is included in Table 2 and the report.

Refreshed artifacts: `artifacts/paper_studies/REPORT.md`, `artifacts/paper_studies/results_table.tex`, and this Word handoff. Confirm the TeX table compilation result and preserve the remaining interpretation limits: Task A measures target-swap score sensitivity, not an additive causal decomposition; Task C uses synthetic heterogeneity and only 11 locked target rows; MICA covers n=13 and does not demonstrate statistically clear utility-weighting improvement.

## Progress update — full paired dense-surface audit and verification (2026-12-26)

This update supersedes the older summary that described only the original locked-only dense scan artifact. The master publication now uses per-subject continuous-surface exports for OOF n=232 and locked n=11 and computes matched-subject 10,000-resample bootstrap contrasts for v3 Full minus B0, v5 Full minus B0/E3-Control, and v5.1 Full minus B0/E3-Control. For every contrast the saved `dense_scan_all_model_paired_comparisons.json` records whole-face pre/post ICP and all eight regional pre/post ICP deltas, confidence intervals, subject IDs, and counts.

For the central v5 Full contrasts, OOF pre/post deltas are -3.388 / -2.676 mm versus B0 and -0.067 / -0.021 mm versus E3-Control. Locked deltas are -3.090 / -2.384 mm versus B0 and +0.043 / +0.100 mm versus E3-Control; both locked Full-versus-E3 intervals cross zero. v5.1 Full OOF deltas are -3.363 / -2.660 mm versus B0 and -0.062 / -0.017 mm versus v5.1 E3-Control; locked deltas are -3.073 / -2.261 mm versus B0 and +0.048 / +0.210 mm versus v5.1 E3-Control. The region-level table is in the refreshed report. Matched-subject paired 468 RMSE and direct/mapped ratio-APE contrasts for v3/v5/v5.1 are also in Table 1 and `prediction_rmse_ratio_paired_comparisons.json`.

The report now explicitly labels `dense_scan_surface.json` as the historical locked-only artifact and points to the full-cohort master table and paired comparison JSON. Table 1 contains both splits and all requested available model families. Tectonic compiled `table_validation.tex` successfully. `npm run typecheck` passed; `npx vitest run src/research/__tests__/captureGuidance.test.ts` passed all 6 tests.

Current task status: Task A’s continuous-surface evaluation and exact target-swap score effect are measured, but the requested additive causal partition of APE into chordal inset versus reconstruction error is not identifiable from absolute error and is not claimed. Task B exact B0/fold-isolated v5 coalitions, saved Agent 1 v5 locked coalitions, cardinality analyses, and 13-subject MICA transfer are present; MICA utility gains are not statistically established. Task C exact v5 Stage1/Full replay covers the 11 available locked target rows and both clean/synthetic heterogeneous regimes; results are mixed, and the synthetic proxy is not real phone evidence. Task D’s tables, occupancy audit, figures, and report are refreshed. Subjects 3 and 4 remain excluded from NBV scoring because their target/geometric-cache rows are absent; the source omission reason is undocumented.

## Progress update — heterogeneous NBV corruption protocol refreshed (2026-12-26)

The exact fifth-view study was rerun after matching the project’s existing corruption stress protocol more closely. For each subject, the four most extreme-yaw candidate views in the heterogeneous regime receive the 0.8 cm IPD-equivalent XY landmark jitter and far-side landmark weights of 0.15; after exact `fuseShape` input construction, the candidate view also receives the stress test’s +2.5 shifts on v5 feature indices 15, 17, and 18. The clean regime is unchanged. All 348 candidate/regime cases were replayed, for **2,088 exact `fuseShape` calls**; Stage1 and Full are frozen, targets are used only for scoring and the explicitly evaluation-only neural oracle, and peak CUDA allocation was **49.4 MiB**.

The combined selector chose **0/11** flagged corrupted views in the heterogeneous regime; max-yaw chose **11/11**. Combined-minus-max-yaw whole-face RMSE was **-0.083 mm** for Stage1 (paired 95% CI **[-0.243, +0.116]**) and **+0.364 mm** for Full (**[-0.055, +0.805]**). Neither interval establishes a whole-face win. The proxy is synthetic and does not include real phone images or real blur/perspective capture. Updated candidate-level metrics, paired intervals, and protocol are in `active_nbv_v5_exact_replay.json`; `REPORT.md`, `results_table.tex`, the exact NBV SVG, and this Word handoff were refreshed afterward.

## Final requirement audit for the Resolution Pass

- **Task A — dense scan and ratio interpretation:** Exact continuous scan-surface distances are saved for B0, v3 Full, v5 Stage1/E3/Full, and v5.1 Stage1/E3/Full across 232 OOF and 11 locked identities. Matched-subject 10,000-resample whole-face and eight-region pre/post ICP comparisons are in `dense_scan_all_model_paired_comparisons.json`. The 7.775 pp locked and 6.664 pp OOF ratio-APE effects are exactly the paired score changes after switching target definitions on fixed B0 predictions. APE is nonlinear, so the data do not identify an additive causal percentage split between chordal inset and reconstruction error. Endpoint shifts and tangent/template associations are reported separately; association is not causal proof.
- **Task B — Shapley and MICA:** Exact 31-coalition `fuseShape` B0 and fold-isolated v5 Stage1 analyses include full and stereo-valid truncated cardinality results and subject-bootstrap intervals. The saved Agent 1 v5 Stage1 checkpoint has an exact locked n=11 analysis. MICA transfer covers 13 subjects and 65 hash-matched photos. Paired intervals cross zero; utility-weighted improvement is not demonstrated. Subjects 3 and 4 missing detections are recovered with documented frozen-detector provenance in this MICA cache.
- **Task C — active fifth view:** Exact v5 Stage1/Full `fuseShape` replay and model inference cover 348 cases and 2,088 mesh calls on the 11 available locked identities. The true neural oracle is target-scored and explicitly evaluation-only. Quality heterogeneity is synthetic and now includes 0.8 cm-equivalent jitter, partial occlusion weights, and the corruption stress feature shift. Combined avoided 11/11 flagged candidates while max-yaw selected 11/11, but neither model showed a statistically clear whole-face win over max-yaw. Subjects 3 and 4 have no target/geometric-cache rows; their omission reason is not present in the inspected source artifacts.
- **Task D — publication and integrity:** The three tables, refreshed report, v5 calibration scatter, corruption curve, cardinality plot, and n<10 occupancy masks are present. Table 1 includes matched-subject paired dense, 468 RMSE, and direct/mapped ratio-APE contrasts. Table 1 now includes all available v5.1 rows. Tectonic compilation passed. The split audit records zero training/validation source overlap, five OOF folds of 47/47/46/46/46 subjects, and zero topology flips for the audited OOF exports. `npm run typecheck` passed; the isolated capture-guidance Vitest file passed all 6 tests. Peak reported CUDA allocations for exact dense, Shapley, and NBV studies remain below 2.5 GB.

**Conclusion:** All requested analyses that are identifiable from the available data have been run and reported. No causal additive APE decomposition or decisive NBV improvement is claimed because the measurements do not support either claim. The resulting evidence and exact residual limitations are in `REPORT.md` and the linked JSON artifacts.
