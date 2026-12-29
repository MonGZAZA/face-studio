# Agent 2 hypothesis backlog

Campaign protocol: exactly five uncalibrated RGB views; subject-disjoint RDF-232 GroupKFold for development; RDF-11 remains locked validation; external cohorts are zero-shot; Texas 3DFRD is excluded. Every experiment uses Colab Pro L4, a unique `agent2_` id, zero-triangle-flip geometry gate, and paired 10,000-resample subject bootstrap intervals plus a shuffled/null control.

## W123 - Closed-loop yaw-gap capture guidance (preregistered)

- **Hypothesis:** a sequential image-only guide that requests the midpoint of the largest currently unobserved 2D yaw interval after a frontal anchor reduces five-view camera-azimuth blind-sector size versus fixed yaw quantiles on a synchronized multi-camera rig.
- **Frozen policy:** W123_PROTOCOL.md defines the frontal anchor, largest-gap midpoint targets, unique image selection, RGB hash tie breaks, and no camera/calibration/identity/target inputs to selection.
- **Evaluation:** 13-subject RealDenseFace-Ava256 validation slice; five-view primary plus 2/3/4-view prefix curves; W92 quantile and ten fixed-seed random controls; 10,000 paired subject-cluster bootstrap resamples.
- **Claim boundary:** fixed-rig sequential-selection simulation only. No reconstruction, physical-surface, handheld phone, or production claim. RDF-11 and established external scan cohorts remain unopened.
- **Status:** completed on L4; preregistered hypothesis rejected.
- **Completed on L4; rejected:** support passed on 776/777 frames across 13 subjects. At five views, guided-minus-yaw-quantile azimuth gap was +20.73° [95% CI +17.20,+24.69], and guided-minus-random was +3.08° [+0.24,+6.25]; fixed quantiles beat random by 17.65° [−19.30,−15.98]. Early prefix gains at K=2/3 did not hold at K=5. Do not promote this guidance rule. See [`W123_REPORT.md`](W123_REPORT.md).

## W124 - Soft ratio-anchor preservation sweep (preregistered)

- **Hypothesis:** blending 25%, 50%, or 75% of the raw detector x/y displacement into the four ratio-defining landmarks can preserve W77's scan gain while avoiding the ratio regressions measured in W78's full anchor restoration.
- **Fixed context:** same RDF-232 30-step synthetic fixed-photo trajectory, five selected views, W77 local rule, fusion, exact 5,023-triangle scan metric, support, and topology guard. Only anchor restoration strength changes.
- **Comparisons:** raw, local strength 0%, new 25/50/75% blend levels, full W78 strength 100%, nonlocal, and subject-deranged residual null; paired 10,000-subject bootstrap CIs.
- **Claim boundary:** development-only synthetic replay. No RDF-11 or established external scan cohorts, no handheld claim, no production change.
- **Status:** protocol frozen; generated script syntax-checked; awaiting preregistration commit and Colab L4 run.
- **Completed on L4; Pareto gate failed:** support was 1,077/1,160 slots (92.84%), and 3,016 meshes retained zero flips. The 25/50/75% blends improved scan RMS versus raw by 1.3688/1.3890/1.4012 mm and versus local by 0.0157/0.0358/0.0480 mm, but `refRatio` APE regressed significantly by +0.6537/+0.7689/+1.1985 pp. No strength passed the frozen gate. The initial job failed only in summary assembly; cache-only L4 scoring succeeded. See [`W124_REPORT.md`](W124_REPORT.md).

## W125 - Post-fusion 3D ratio-anchor transfer (preregistered)

- **Hypothesis:** transferring the four raw-fusion 3D positions that define `refRatio` into the W77 local-consensus mesh after fusion can retain the local method's exact-surface gain while preventing the ratio regressions observed when anchoring only the 2D inputs.
- **Intervention:** exact copy at vertices 129, 358, 133, and 362; all other local fused vertices remain as produced; then apply the existing B0-relative topology guard. No target scan or ratio target enters the intervention.
- **Evaluation:** cached W124 raw/local/blend/full-anchor/null fusions; RDF-232 exact 5,023-triangle scan metrics; paired 10,000-subject bootstrap; zero retained flips.
- **Claim boundary:** development-only synthetic fixed-photo result. No RDF-11 or established external scan cohort.
- **Status:** protocol frozen; runner syntax-checked; awaiting Colab L4 run.
- **Completed on L4; strict gate failed on `baryRef` only:** the post-fusion raw-anchor candidate improved exact scan RMS by 1.3998 mm versus raw [95% CI −1.7279,−1.0705] and `refRatio` APE by 1.2535 pp [−1.9340,−0.5786]. `baryRef` APE changed −0.2026 pp [−0.7588,+0.3408], so its CI crossed zero. Support was 92.84%; zero flips over 2,088 meshes. Keep the candidate research-only and diagnose target disagreement before another correction. See [`W125_REPORT.md`](W125_REPORT.md).

## W126 - Ratio target definition and subject disagreement audit (preregistered)

- **Question:** how much do the stored `refRatio` targets and ratios computed from target mesh vertices differ, and does per-subject target disagreement track W125's paired ratio-APE changes?
- **Analysis:** all 232 RDF-232 subjects; signed/absolute relative target disagreement; W125 candidate-minus-raw ratio APE; 10,000 subject bootstrap CIs and Spearman association CIs.
- **Boundary:** metric-definition audit only. No model fitting, candidate selection, RDF-11, or external scan cohort.
- **Status:** completed on L4; metric-definition diagnostic.
- **Completed on L4; metric-definition diagnostic:** mean signed baryRef-to-refRatio target disagreement was +6.995% [95% CI +6.389,+7.602]; baryRef target was higher in 217/232 subjects. Absolute disagreement was weakly associated with W125 refRatio APE gain (Spearman +0.075 [-0.058,+0.208]) and baryRef APE gain (+0.060 [-0.074,+0.192]); both intervals crossed zero. This does not resolve W125's baryRef uncertainty or authorize changing its gate. See [`W126_REPORT.md`](W126_REPORT.md).

## W127 - One-ring diffusion of the post-fusion anchor correction (preregistered)

- **Motivation:** W125's direct four-vertex edit passed scan and refRatio gates but had lower mean topology displacement retention than the other arms and failed the strict baryRef CI gate. W126 found that target disagreement itself did not explain subject-level gains.
- **Intervention:** keep the four raw-fusion 3D anchors exact; apply half the mean anchor correction to every first-ring template neighbor, then use the same topology guard. No scan or target enters the edit; no diffusion sweep.
- **Evaluation:** W124 cached five-view fusions; 232 RDF-232 subjects; exact scan surface, both ratio APEs, whole/nose error; 10,000 paired subject bootstrap and zero-flip gate.
- **Boundary:** development-only synthetic fixed-photo experiment. RDF-11 and established external scan cohorts remain unopened.
- **Status:** completed on L4; strict gate failed on `baryRef` only.
- **Completed on L4; gate failed only on `baryRef`:** candidate-minus-raw exact scan RMS was −1.3709 mm [95% CI −1.7032,−1.0504], `refRatio` APE −0.7783 pp [−1.3730,−0.1630], and `baryRef` APE −0.1783 pp [−0.6851,+0.3193]. Against W125 direct transfer, diffusion worsened scan RMS by 0.0289 mm [+0.0223,+0.0359]. Support 92.84%; zero flips over 2,320 meshes. Keep research-only; preserve the frozen gate. See [`W127_REPORT.md`](W127_REPORT.md).

## W128 - Leave-one-anchor-out post-fusion attribution (preregistered)

- **Question:** does any single transferred ratio anchor dominate the W125/W127 scan and ratio effects?
- **Frozen arms:** four W77 local meshes, each copying raw 3D positions at exactly three of `[129, 358, 133, 362]`; compare with raw, local, and complete W125 transfer.
- **Evaluation:** RDF-232, exact scan surface, whole/nose error, both ratio APEs, 10,000 paired subject bootstrap, same topology guard. No target input to edits, no arm selection.
- **Boundary:** diagnostic only; RDF-11 and external cohorts remain unopened.
- **Status:** completed on L4; attribution diagnostic; no arm selected.
- **Completed on L4:** all four leave-one-anchor-out arms improved exact scan RMS and `refRatio` APE versus raw, but every `baryRef` CI crossed zero. Omitting 133 gave the largest `refRatio` change, −1.8412 pp [95% CI −2.5805,−1.1127]; omitting 362 gave −0.9913 pp [−1.6962,−0.2719]. Support 92.84%; zero flips over 1,624 meshes. No arm selected. See [`W128_REPORT.md`](W128_REPORT.md).

## W129 - Numerator-only post-fusion anchor transfer (preregistered)

- **Hypothesis:** copying only the two numerator vertices [129,358] from raw fusion into W77 local geometry may retain scan gain while avoiding the ratio movement contributed by denominator-anchor transfer.
- **Frozen intervention:** exact two-vertex transfer, no scan/target input and no fitted strength; apply the same B0-relative topology guard.
- **Evaluation:** RDF-232 exact 5,023-triangle scan, whole/nose RMSE, both ratio APEs, W125 full-anchor and shuffled controls, 10,000 paired subject bootstrap.
- **Boundary:** one fixed development-only candidate. Keep RDF-11 and external cohorts unopened; do not select another arm or change the gate after results.
- **Status:** completed on L4; strict gate failed on both ratio metrics.
- **Completed on L4:** numerator-only transfer improved exact scan RMS by 1.3689 mm versus raw [95% CI −1.6913,−1.0348], but regressed `refRatio` APE by +1.0735 pp [+0.3651,+1.7945] and `baryRef` APE by +0.7217 pp [+0.1078,+1.3253]. Support 92.84%; zero flips across 1,160 meshes. Keep research-only. See [`W129_REPORT.md`](W129_REPORT.md).

## W130 - Denominator-only post-fusion anchor transfer (preregistered)

- **Hypothesis:** copying only denominator vertices [133,362] from raw fusion into W77 local geometry may preserve the ratio gains observed in W125 without the numerator-only regressions from W129.
- **Frozen intervention:** exact two-vertex transfer; no scan/target input and no fitted strength; apply the same B0-relative topology guard.
- **Evaluation:** RDF-232 exact scan surface, whole/nose RMSE, both ratio APEs, W125 full-anchor and shuffled controls, 10,000 paired subject bootstrap. Apply the unchanged W125 strict gate.
- **Boundary:** one fixed development-only candidate. RDF-11 and external cohorts remain unopened.
- **Status:** completed on L4; strict gate failed on `baryRef` only.
- **Completed on L4:** denominator-only transfer improved exact scan RMS by 1.3840 mm versus raw [95% CI −1.7146,−1.0596] and `refRatio` APE by 1.1050 pp [−1.9426,−0.2466]. `baryRef` changed +0.0317 pp [−0.6557,+0.7342], so its CI crossed zero. Support 92.84%; zero flips across 1,160 meshes. Keep research-only. See [`W130_REPORT.md`](W130_REPORT.md).

## W131 - Anchor displacement direction versus exact scan residual (preregistered)

- **Question:** at each of the four ratio anchors, does the raw-minus-local displacement point toward the exact nearest point on the registered scan, and does raw reduce anchor surface distance?
- **Frozen diagnostic:** report per-anchor cosine alignment and raw-minus-local exact scan distance, with paired 10,000-subject bootstrap CIs. No mesh edits, tuning, or arm selection.
- **Boundary:** RDF-232 diagnostic only; RDF-11 and external cohorts stay unopened.
- **Status:** completed on L4; read-only diagnostic.
- **Completed on L4:** pooled raw-minus-local correction alignment cosine to exact scan residual was −0.0204 [95% CI −0.0564,+0.0150]. Raw anchor positions were +0.2097 mm farther from scan on average [+0.0795,+0.3397]. No mesh edit or arm selection. See [`W131_REPORT.md`](W131_REPORT.md).

## W132 - Topology-guard footprint and regional scan-error attribution (preregistered)

- **Question:** where does the W125 guarded full-anchor candidate change exact scan error relative to guarded local: at anchors, their one-ring, or elsewhere?
- **Frozen diagnostic:** exact per-vertex nearest-scan squared distance by three fixed template categories; measure topology-guard displacement by category. Paired 10,000-subject bootstrap; zero-flip and finite-value gates.
- **Boundary:** decomposition only, no candidate selection; RDF-11 and external cohorts remain unopened.
- **Status:** completed on L4; diagnostic decomposition.
- **Completed on L4:** guarded full-anchor candidate reduced mean per-vertex exact scan squared distance versus guarded local at anchors by 7.310 mm² [95% CI −8.937,−5.810], one-ring by 10.797 mm² [−13.318,−8.459], and remaining vertices by 1.300 mm² [−1.583,−1.035]. Guard shifted 76.42 remaining vertices per subject on average; zero flips. See [`W132_REPORT.md`](W132_REPORT.md).

## W133 - Pre-guard versus post-guard scan-error audit (preregistered)

- **Question:** how much of W125 full-anchor scan-error change is present before topology guarding, and how much changes after the guard?
- **Frozen diagnostic:** compare unguarded local/full-anchor and guarded local/full-anchor exact scan RMS and fixed category squared-distance metrics; count pre-guard orientation reversals and verify zero guarded flips. Paired 10,000-subject bootstrap.
- **Boundary:** decomposition only, no candidate selection or promotion; RDF-11/external stay unopened.
- **Status:** completed on L4; diagnostic decomposition.
- **Completed on L4:** unguarded full-anchor minus local scan RMS was +0.00061 mm [95% CI +0.00025,+0.00101]; guarded full-anchor minus guarded local was −0.04665 mm [−0.05606,−0.03777]. The guard reduced scan RMS by 0.9399 mm for full-anchor and 0.8926 mm for local. Pre-guard orientation reversals: 416 local, 991 full-anchor; zero guarded flips. The gain is a topology-guard interaction. See [`W133_REPORT.md`](W133_REPORT.md).

## W134 - Magnitude-matched random anchor-direction null (preregistered)

- **Question:** does the raw-minus-local anchor correction direction outperform fixed random directions with the same subject-anchor displacement magnitudes after the same topology guard?
- **Frozen controls:** ten seeded isotropic direction sets, all four anchor magnitudes preserved; score local, W125 full-anchor, and all ten guarded null arms on exact scan RMS. Paired 10,000-subject bootstrap; zero flips.
- **Boundary:** fixed diagnostic null comparison only. No seed selection, RDF-11, external cohort, or production change.
- **Status:** completed on L4; fixed null comparison.
- **Completed on L4:** W125 full-anchor beat the mean of ten magnitude-matched random-direction nulls by 0.01911 mm exact scan RMS [95% CI −0.02576,−0.01301]. Every random null also beat local by 0.02234–0.03201 mm. Zero flips across 2,784 meshes. No null seed selected. See [`W134_REPORT.md`](W134_REPORT.md).

## W135 - Guard displacement alignment to exact scan residual (preregistered)

- **Question:** does topology-guard movement point toward the exact scan residual more often for raw full-anchor transfer than for fixed magnitude-matched random nulls?
- **Frozen arms:** W134 local, full-anchor, and all ten null arms; measure per-vertex guard-shift cosine/projection by anchors, one-ring, and remaining categories. Paired 10,000-subject bootstrap.
- **Boundary:** diagnostic only, no seed/arm selection or promotion; RDF-11 and external cohorts remain unopened.
- **Status:** protocol frozen; runner syntax-checked; awaiting Colab L4 run.

## W136 - Denominator-anchor plus half-strength one-ring hybrid (preregistered)

- **Hypothesis:** denominator-only anchor transfer plus the fixed half-strength one-ring correction may retain scan-directed guard behavior while leaving numerator anchors local.
- **Frozen intervention:** copy raw 3D positions only at [133,362]; add half the mean raw-minus-local delta to non-anchor one-ring vertices; keep [129,358] local; same topology guard.
- **Evaluation:** raw, local, W130 denominator-only, W125 full-anchor, shuffled null; exact scan, whole/nose and both ratio APEs; 10,000 paired subject bootstrap and unchanged W125 gate.
- **Boundary:** one fixed development-only candidate; no RDF-11/external or production claim.
- **Status:** completed on L4; strict gate failed on both ratio metrics.
- **Completed on L4:** hybrid improved exact scan RMS by 1.3676 mm versus raw, but `refRatio` CI upper was +0.1944 pp and `baryRef` CI upper +0.6759 pp. Versus denominator-only, hybrid scan RMS regressed +0.01649 mm [+0.01033,+0.02232]. Support 92.84%; zero flips over 1,392 meshes. See [`W136_REPORT.md`](W136_REPORT.md).

## W137 - Topology-guard minimum-Jacobian sensitivity (preregistered)

- **Question:** are local-versus-full-anchor exact scan and ratio differences stable across fixed guard minimum-Jacobian values?
- **Frozen settings:** 0.05, 0.10 (original), and 0.20; 12 guard steps; local and W125 full-anchor on all 232 RDF subjects. Report all thresholds and paired 10,000-subject bootstrap deltas.
- **Boundary:** robustness audit only; no threshold selection or promotion; RDF-11/external remain unopened.
- **Status:** completed on L4; sensitivity diagnostic; no threshold selected. First attempt had a guard-batch shape bug; second had a final contrast-assembly bug after scoring; both were corrected.
- **Completed on L4:** full-anchor scan advantage versus local was −0.0431 mm at 0.05, −0.0466 at 0.10, and −0.0608 at 0.20; `baryRef` CI crossed zero at all thresholds. Zero flips at all settings. See [`W137_REPORT.md`](W137_REPORT.md).

## W138 - Complete strict-gate sensitivity across guard thresholds (preregistered)

- **Question:** does full-anchor pass the entire frozen W125 gate at any of the fixed 0.05, 0.10, 0.20 guard thresholds when raw/local/shuffled controls are evaluated under the same setting?
- **Frozen arms:** raw, local, full-anchor, shuffled at all three thresholds; exact scan, whole/nose, both ratios, support, topology; 10,000 paired subject bootstrap.
- **Boundary:** complete sensitivity diagnostic only; no threshold selection, RDF-11/external, or production promotion.
- **Status:** completed on L4; full strict gate failed only on `baryRef` at all three thresholds.
- **Completed on L4:** all other gates passed for 0.05, 0.10, and 0.20. `baryRef` CI upper bounds were +0.6216, +0.3443, and +0.3381 pp. Support 92.84%, zero flips, no threshold selected. See [`W138_REPORT.md`](W138_REPORT.md).

## W139 - Staged fusion input-signal inventory (preregistered)

- **Question:** which non-mesh per-subject/per-view fields are actually available in the W124 fusion and W78 support caches for a future image-only policy?
- **Frozen audit:** keys/types/shapes/finite ranges only; explicitly exclude mesh, scan, target, and ratio fields. No model fit or feature selection.
- **Boundary:** metadata-only RDF-232 cache audit; no locked/external data.
- **Status:** protocol frozen; runner syntax-checked; awaiting Colab L4 run.

## W1-E1 — Decouple studio gauge from wild-view damping (already completed)

- **Status:** already completed in the current project history; do not rerun unchanged.
- **Hypothesis:** the unconditional `u_cone` damping in CGF-Net v11 suppresses studio-domain geometry unnecessarily. A studio-preserving effective gate, `u_eff = alpha_gauge + (1 - alpha_gauge) * u_cone`, with the ScanNormalMicroDistiller restricted to detached GCV Ridge slope calibration, can improve the studio/smartphone Pareto frontier without increasing mesh flips.
- **Implementation/evidence:** `research/run_cgf_v11_1_dev.py` and `research/run_cgf_v11_2_dev.py` contain the gauge-coupled gate and detached-only normal calibration path. `research/V11_1_PARETO_LOCK_LOG.md`, `research/V11_2_FINAL_AUDIT_LOG.md`, and `artifacts/cgf_v11_1_summary.json` / `artifacts/cgf_v11_2_summary.json` record L4 evaluation. These files are read-only campaign evidence.
- **Primary outcomes:** RDF-232 OOF and RDF-11 studio surface/landmark metrics; zero-shot Pan Shot and Multiface ratio error; AST-Face and 3dMDLab surface metrics. Preserve each cohort's established definitions and report `refRatio`, `baryRef`, `tgtRatio`, and 5,023-vertex scan-surface RMS separately where available.
- **Controls:** frozen B0, CGF-v9.1, and CGF-v11 baselines where artifacts permit; one-factor ablations for the gate and detached slope calibrator; shuffled-control labels; exact same subjects, views, preprocessing, and evaluation code.
- **Verified historical outcome:** v11.1 beat v11's recorded composite 5.9801 with 5.8494 and zero reported flips; v11.2 later beat v11.1 with composite 5.7543 and zero reported flips. v11.3 reached 5.8317, regressed Multiface and the composite, and was not promoted over v11.2.
- **Conclusion:** the requested mechanism has already been exercised. Any next test must isolate a new factor and use current frozen baseline artifacts; do not label reused results as a new experiment.

## W62 — Open 3D benchmark discovery and protocol compatibility

- **Status:** metadata review complete; Colab follow-up blocked by Drive storage; no external data downloaded.
- **Question:** is there an ungated, openly licensed 3D face/head dataset with subject metadata and geometry suitable for a five-view, uncalibrated, out-of-sample surface benchmark?
- **Failure rule:** reject a candidate if gated/private, license or terms do not permit intended research, identity split/provenance is unclear, or there is no compatible scan/mesh truth and view data. Metadata presence alone is not validation eligibility.
- **Result:** see [`W62_DISCOVERY.md`](W62_DISCOVERY.md) and [`agent2_w62_scout_result.json`](agent2_w62_scout_result.json). The public API fallback ran locally because the bridge could not write a job file. It found Ava-256/RealDenseFace as a noncommercial training candidate but no compatible independent physical-scan cohort.
- **Next:** after Drive bridge storage is restored, rerun the metadata-only query on Colab, then decide whether a bounded, research-only Ava-256 pretraining study is justified. Do not stage the 7.64–23.1 GB data while bridge storage is insufficient.

## W63 — HumanStereo five-view synthetic-teacher feasibility (protocol prepared; execution blocked)

- **Question/hypothesis:** the HumanStereo release may support a bounded, research-only synthetic teacher study if its identity-disjoint manifest can yield exactly five RGB views per identity and a geometry target without passing camera calibration into the model. The hypothesis is falsified for this project if five-view identity grouping is impossible, the needed geometry target is not in a common identity coordinate system, or the preview cannot be used under the stated license.
- **Evidence motivating the question:** its public card lists 128 synthetic identities, subject-disjoint splits, stereo RGB, metric depth and normals, a preview under 4 GB, and CC BY-NC 4.0. The card also says the data are fully synthetic and do not redistribute the source scans. It does not establish five-view uncalibrated protocol compatibility or true-surface scan truth.
- **Baseline / control:** no model change or metric claim in this feasibility stage. Use metadata-only inspection first; if and only if feasibility passes, a later single-factor teacher pretraining study would compare frozen CGF-v11.2 against the same five-view pipeline with HumanStereo-only synthetic pretraining, using identity-disjoint RDF-232 folds and locked RDF-11. Preserve the current exact scan, nose, ratio, flip, and latency outcomes as separate endpoints. Include a shuffled-target control in any later fitting stage.
- **Compute and budget:** Colab L4 only; one metadata/card audit and at most the advertised <4 GB preview, no full 1.2 TB release. Stop before staging unless both `C:` and Drive bridge have safe headroom and the license/provenance review passes. No local training.
- **Promotion/failure rule:** this wave cannot promote a model. Any later model experiment requires subject-disjoint folds, a prespecified single factor, paired 10,000-resample subject bootstrap CIs, explicit null control, exact zero retained triangle flips, and no leakage of calibration. Synthetic/NC data remains research-only.
- **Status:** metadata audit completed on Colab L4; no dataset bytes downloaded. C: had 17.17 GiB free and G: 16.31 GiB free; bridge status and the session smoke test succeeded.
- **Measured size/access:** Hub metadata reports HumanStereo at 1,195,720,483,897 bytes (~1,113.6 GiB) and HumanStereoPreview at 4,080,972,154 bytes (~3.80 GiB). Both are public, ungated, CC BY-NC 4.0. Dataset Viewer for the full repo returned HTTP 501 on split and size endpoints. The preview viewer exposes 2,876 index rows, but `num_bytes_original_files` is null; its parquet index is about 0.38 MB. Multi4D's Hub detail API returned HTTP 401 in this audit; the previously reviewed public card remains the source for its stated license and size.
- **File structure:** metadata-only sibling audit found 17,261 files, 103 subject folders, and 1,438 sessions. Sessions per subject: min 5, median 14, max 23. Every listed session has left/right RGB, metric-depth, normals, masks, and a calibration file; all 103 subjects have at least three complete RGB pairs. It contains **zero mesh files**. Evidence: [`agent2_w63_preview_structure_result.json`](agent2_w63_preview_structure_result.json).
- **Interpretation:** five RGB samples can be assembled per synthetic identity from the preview, but they are mostly near-frontal stereo sessions and the labels are per-view depth/normal maps plus calibration, not a shared registered 5,023-vertex scan. Thus it fails as an independent true-surface benchmark. It remains a plausible research-only auxiliary depth/normal teacher for later work, subject to a separately designed training target and real-cohort transfer test. The preview is 3.80 GiB; the full release is ~1,113.6 GiB.
- **Run evidence:** `agent2_w63_humanstereo_size_metadata` and `agent2_w63_preview_structure_audit` completed with exit code 0 on NVIDIA L4 in 3.44 s and 1.86 s. Results: [`agent2_w63_humanstereo_feasibility_result_v2.json`](agent2_w63_humanstereo_feasibility_result_v2.json) and [`agent2_w63_preview_structure_result.json`](agent2_w63_preview_structure_result.json). No shards, images, model weights, or papers were downloaded.
- **Prepared audit code:** [`agent2_w63_humanstereo_feasibility.py`](../../scripts/agent2_research/agent2_w63_humanstereo_feasibility.py) queries Hub repo/card metadata and Dataset Viewer splits/size only. Because `scripts/` is not auto-synced, the successful run explicitly passed the script as the bridge's inline payload with `--no-sync`.
- **Related candidates:** Multi4D/FaceSnap is a six-subject, 44 GB research-only derivative of existing Multiface and is not an independent external cohort. MOCHI and scale-encoded normal integration are calibrated-view method leads, not drop-in implementations under the current input contract.

## W64 — Nested cross-fit audit of iris residual shrinkage (completed; rejected correction)

- **Motivation:** W61's fixed alpha grid found that alpha=0.25 improved exact scan RMS by about 0.104 mm (paired 95% CI [-0.133, -0.072]) but worsened nose RMSE by about 0.144 mm (CI [0.090, 0.195]); whole-face change was +0.008 mm with CI crossing zero. The grid evaluated several alphas on the same RDF-232 OOF cohort, so it is exploratory and cannot support selecting 0.25 then reporting that cohort as an unbiased confirmation. Its topology guard removed all retained flips, but pre-guard flips were nonzero.
- **Hypothesis:** selecting a single global shrinkage alpha only within inner subject-disjoint folds, with a prespecified nose/whole-face guardrail, will either (a) reject the residual correction and choose alpha 0, or (b) improve outer-fold exact scan RMS without worsening the protected metrics beyond the locked tolerance. This tests the decision policy, not a claim that alpha=0.25 is already validated.
- **Protocol:** five outer subject GroupKFold folds on RDF-232. Within each outer training partition, four inner subject folds generate policy-selection predictions. Select alpha from {0, 0.25, 0.5} using only inner outcomes; choose alpha 0 whenever the candidate fails the predeclared nose or whole-face noninferiority margin of +0.05 mm. Refit v11.2 on the full outer training partition and evaluate that selected alpha on the untouched outer test subjects. Report pooled outer OOF pairs against the same fold's alpha-0 baseline.
- **Primary and guardrails:** paired subject mean change in 5,023-vertex exact scan RMS (primary), whole-face and nose RMSE (+0.05 mm noninferiority margins), separately defined refRatio/baryRef/tgtRatio, exact retained triangle flips=0, and held-out fold-level results. Use 10,000 paired subject bootstrap resamples with a fixed seed; include a shuffled residual-to-subject control and alpha-0 identity control. Do not use RDF-11 to select policy parameters; it has prior exploratory use and is not a pristine blind cohort.
- **Cost and failure rule:** 25 v11.2 fits (four inner plus one outer refit per outer fold), Colab L4 only. Fail or stop if baseline parity/split integrity fails, any held-out mesh retains a flip, subject counts/order mismatch, or policy gains depend on the shuffled control. No production promotion from a negative or inconclusive outer-CV result.
- **Status/result:** all 25 nested fits completed on Colab L4 in 905.22 s. Streamed output shows all five outer folds selected alpha=0. Thus the preregistered policy rejected the iris residual correction in every outer fold. The selected candidate is exactly the same prediction as the same-fold alpha-zero model, so the paired delta and 10,000-resample bootstrap CI are exactly 0 for every endpoint; shuffled residual with alpha zero is also an identity control. All topology checks completed without raising, giving zero retained flips. No model change is promoted.
- **Reporting caveat:** the process exited 1 after fitting and scoring because final JSON assembly indexed the already-grouped topology mapping with a nonexistent `rdf232` key. The five selected alpha values and 25-fit completion are in the streamed stdout; absolute metric means and per-alpha inner summaries were not persisted. Recovery record: [`agent2_w64_nested_iris_residual_policy_result.json`](agent2_w64_nested_iris_residual_policy_result.json). The runner's topology serialization bug is fixed locally; a full rerun is unnecessary for the identity-policy conclusion, but absolute outer means remain unavailable.
- **Implementation note:** the isolated worktree lacks several historical modules and non-code cache artifacts. The runner supplies the exact unchanged 2-ring mask helper locally, stubs only unused legacy imports, and builds the RDF-232 metric manifest directly from the geometric and scan caches. It does not use RDF-11 or external cohorts.

## Future hypotheses

Add one falsifiable question per entry after inspecting residuals and current artifacts. Prior candidate areas from the pasted brief include pre-unwarp camera forensics, multi-view landmark denoising/TTA, teacher-to-browser-student distillation, photometric surface refinement, and keyframe selection. Do not start a wave until its inputs, leakage boundary, control, primary metric, compute tier, and failure rule are recorded.

## W65 — Five-view capture/frame-selection feasibility (scout complete; unavailable inputs)

- **Literature lead:** Surf3R (Zhu et al., 2025, arXiv:2508.04508) uses pose-free sparse RGB surface reconstruction and wide-baseline keyframes, but scene-domain results do not transfer directly to face geometry. A face-specific view-configuration reference is *Finding Optimal Views for 3D Face Shape Modeling* (2004). See [`W65_PROTOCOL.md`](W65_PROTOCOL.md).
- **Question/hypothesis:** a view-coverage and visibility-aware selector for exactly five uncalibrated RGB views may improve scan RMS over uniform views while respecting whole/nose guardrails.
- **Feasibility result:** Colab L4 metadata scout `20261228_134655_agent2_w65_capture_policy_feasibility` found the Wave 5 diagnostics, replay, manifest, and trajectories absent from `/content/workspace` at that time. No files or images were downloaded. A later audit found the archived condition-sweep results, the 13-part RDF-232 source tar on the Drive bridge, and completed W27–W29 selector artifacts. The original current-workspace finding stands, but the broader implication that these inputs are unavailable to the campaign was too strong. Existing selector experiments already cover the main comparisons; do not rerun them unchanged.
- **Selector evidence audit:** Wave 5 already evaluated uniform, quality-weighted D-optimal, and condition-number five-frame selection using actual MediaPipe detections on 232 subjects and synthetic scale/blur/eye-line perturbations. Topology-guarded D-optimal minus uniform deltas were −0.349 mm whole-face (95% CI [−0.508, −0.194]) and −0.434 mm nose (CI [−0.625, −0.248]); condition minus uniform was −0.367 mm whole-face (CI [−0.526, −0.208]) and −0.303 mm nose (CI [−0.494, −0.116]). All 696 guarded predictions retained zero flips. W27–W29 subsequently added random-seed stability and nested shrinkage rejection. These remain synthetic resampling from fixed multi-camera photos, not live phone-capture evidence.
- **Scope limitation:** prior Wave 24 synthetic-sweep outcomes are not treated as phone-capture evidence. Resume this wave only if its required artifacts become available; continue the campaign independently meanwhile.

## W27–W29 — Temporal selector controls and nested iris-shrinkage follow-up (historical results audited)

- **W27:** on 232 RDF-232 subjects, one subject-seeded random five-of-30 draw versus uniform reduced whole RMSE by 1.077 mm (95% paired subject CI [−1.482, −0.665]), nose RMSE by 0.642 mm (CI [−1.032, −0.240]), and scan RMS by 0.800 mm (CI [−1.114, −0.479]); ratio-error intervals crossed zero. The B0-relative topology guard retained zero flips. RDF-11 had 11 subjects and its intervals crossed zero. This is synthetic resampling of fixed multi-camera photographs, not phone-video evidence.
- **W28:** point estimates for two additional independent random seeds remained directionally consistent. Averaging the three random draws, the condition-number selector beat random by 1.516 mm whole, 1.738 mm nose, and 1.225 mm scan RMS; 95% CIs were [−1.832, −1.196], [−2.054, −1.412], and [−1.472, −0.979]. Reference-ratio APE also favored condition selection (−0.793 percentage points, CI [−1.234, −0.352]); baryRef APE was inconclusive (−0.345, CI [−0.766, 0.071]). Zero retained flips.
- **W29:** five-fold subject-isolated beta selection for the frozen iris correction selected only beta=0 or fallback-off. Every condition and random-seed policy selected beta=0 for all 232 subjects; no positive correction strength was selected. Zero retained flips. The iris correction adds no validated gain to this temporal policy.
- **Evidence:** [`agent2_wave27_random_5of30_selector_result.json`](../../artifacts/agent2_colab_explorer/agent2_wave27_random_5of30_selector_result.json), [`agent2_wave28_random_seed_stability_result.json`](../../artifacts/agent2_colab_explorer/agent2_wave28_random_seed_stability_result.json), and [`agent2_wave29_nested_fallback_shrinkage_result.json`](../../artifacts/agent2_colab_explorer/agent2_wave29_nested_fallback_shrinkage_result.json). The W27 bridge record confirms L4 execution and collected fusion/input artifacts.

## W66 — HumanStereoPreview auxiliary depth/normal teacher ingest (complete)

- **Motivation:** W63 metadata identified a public, ungated, CC BY-NC 4.0 preview of about 4.08 GB with paired RGB, metric depth, normals, masks, and 103 synthetic identities. It has no meshes and is not an external surface benchmark, but may support research-only image-space geometry teacher pretraining and transfer to RDF-232.
- **Feasibility gate:** verify current Hub license/access/size and Colab ephemeral disk headroom first. Download the preview only to Colab ephemeral storage, never C: or Drive Desktop. Stop if the license/access/size changed, usable space is under 2x the advertised total, or subject/session files do not match the W63 metadata inventory.
- **Training hypothesis:** five RGB views without calibration as input; per-view depth/normal maps as auxiliary training targets only. Any transfer model must be fitted inside subject-disjoint RDF-232 folds, compared with frozen v11.2, and scored on whole/nose and 5,023-scan RMS with ratio endpoints, paired 10,000-subject bootstrap, shuffled-target control, and zero retained flips. HumanStereo identities remain training-only; the synthetic preview cannot serve as a surface benchmark.
- **Status:** completed on NVIDIA L4. First pass downloaded all 17,261 files but exited during `.npz` mask inspection; the decoder was fixed and the cached inventory was rerun. The final audit found 103 subject folders plus the non-subject `manifest/`, exactly 1,438 matched RGB/depth/normal/mask sessions, and finite sample arrays with expected shapes. The 4,080,972,154 bytes remain on Colab ephemeral NVMe; no dataset files were copied to C: or Drive Desktop. Outcome: `feasible_for_supervision_design`, not a true-surface benchmark.
- **Evidence:** [`agent2_w66_humanstereo_teacher_ingest_result.json`](../../artifacts/agent2_colab_explorer/agent2_w66_humanstereo_teacher_ingest_result.json) and [`agent2_w66_subject_folder_audit.json`](../../artifacts/agent2_colab_explorer/agent2_w66_subject_folder_audit.json).

## W67 — Tiny RGB normal/depth student pretraining (completed; joint gate failed)

- **Literature leads:** 2026 Skullptor proposes view-aware cross-attention for consistent sparse-view normals but uses camera-aware inverse rendering; 2025 FaceLift reports synthetic-to-real transfer and stresses reconstruction of the input view; 2025 FitDiff predicts shape and normal/reflectance jointly but is a large diffusion model. See [`W67_PROTOCOL.md`](W67_PROTOCOL.md).
- **Hypothesis:** a compact RGB-only student can learn normal and scale/shift-normalized depth maps from HumanStereoPreview and beat a train-identity pixel-mean map on held-out synthetic identities; a shuffled-target arm is the null control.
- **Run:** Colab L4 job `20261228_145719_agent2_w67_tiny_geometry_student`, exit 0, 106.4 s runtime. It used 82 training identities / 1,122 sessions and 21 held-out identities / 316 sessions, 12,620 parameters, and 10 epochs per arm. Aligned training loss fell from 0.5158 to 0.3266; shuffled-target loss from 0.5950 to 0.4944.
- **Held-out result:** versus a training-identity pixel-mean map, aligned normal angular error improved by 2.709 degrees (95% paired subject bootstrap CI [−3.410, −2.029]); normalized-depth RMSE worsened by 0.142 (CI [+0.120, +0.164]). The shuffled control worsened normals by 1.574 degrees (CI [+1.186, +1.950]) and depth RMSE by 0.134 (CI [+0.115, +0.153]); thus it did not reproduce a gain. The original gate implementation required shuffled intervals to contain zero, which was stricter than the stated no-gain criterion; its corrected interpretation is that both control intervals are wholly non-improving. The joint gate still fails on depth, so W68 remains gated.
- **Boundary:** this is synthetic held-out map prediction only. It establishes neither five-view reconstruction improvement nor RDF-232/RDF-11/external surface accuracy. The collected weights are a small research artifact, not a production model.
- **Evidence:** [`agent2_w67_tiny_geometry_student_result.json`](../../artifacts/agent2_colab_explorer/agent2_w67_tiny_geometry_student_result.json), [`agent2_w67_tiny_geometry_student_progress.json`](../../artifacts/agent2_colab_explorer/agent2_w67_tiny_geometry_student_progress.json), and the collected NPZ weights.

## W69 — Depth-loss weight follow-up (completed; line stopped)

- **Question:** does increasing the normalized-depth loss coefficient from 0.25 to 1.0 reduce held-out depth RMSE while preserving the normal-map gain?
- **Single changed factor:** loss coefficient only; same data, subject split seed, architecture, optimizer, epochs, pixel-mean baseline, paired subject bootstrap, and shuffled-target control as W67. Use the W67 script with `AGENT2_WAVE=w69` and `AGENT2_DEPTH_WEIGHT=1.0`; write separate checkpoint/result paths.
- **Gate:** both aligned candidate-minus-pixel-mean CI upper bounds must be below zero; shuffled-control lower bounds must be at least zero (no demonstrated improvement); finite metrics and the 100,000-parameter cap must pass. If this fails, stop the HumanStereo map-pretraining line; do not run W68.
- **Result:** L4 job `20261228_150251_agent2_w69_depth_loss_weight_followup_r2`, exit 0, 107.8 s. On the same 82/21 subject split, the aligned student improved normals by 1.349 degrees (95% CI [−2.250, −0.478]) but worsened normalized-depth RMSE by 0.0447 (CI [+0.0177, +0.0705]). The shuffled control worsened normals by 2.043 degrees (CI [+1.672, +2.399]) and depth RMSE by 0.1158 (CI [+0.0977, +0.1335]). Only the normal and null-control gates passed. The HumanStereo map-pretraining line is stopped; W68 remains gated.
- **Scope:** synthetic map feasibility only. No RDF/mesh/production claim. The first W69 submission failed before training because inline environment text preceded `from __future__`; it consumed 0.09 s, ran no model code, and collected no files. The corrected retry completed. Evidence: [`agent2_w69_tiny_geometry_student_result.json`](../../artifacts/agent2_colab_explorer/agent2_w69_tiny_geometry_student_result.json).

## W68 — Synthetic geometry feature transfer to RDF-232 (prepared)

- **Hypothesis:** if W67 passes its held-out map-quality gate, initializing the existing five-view residual student's shared RGB encoder from W67 improves real RDF-232 subject-disjoint OOF scan RMS over an identical scratch arm.
- **Status:** protocol only, gated on W67. Same folds and schedules, shuffled-initialization control, locked RDF-11, zero-shot external cohorts, paired 10,000-subject bootstrap, full face/nose/ratio guardrails, and zero retained flips. See [`W68_PROTOCOL.md`](W68_PROTOCOL.md).

## W70 — Local-burst landmark consensus (completed; support gate failed)

- **Question:** can a tiny similarity-aligned temporal median of nearby detections stabilize each of the five selected views without hurting 3D surface accuracy?
- **Comparisons:** raw uniform five-view input; up to two distinct-source, temporally adjacent, yaw-matched neighbors per selected view; and a same-yaw but temporally nonlocal neighbor control. The reconstruction receives exactly five RGB-derived landmark views. No cross-subject fitting or calibration is used.
- **Evidence basis:** Wave 5 and W27–W29 already test frame selectors, but none runs local landmark fusion. CVPR 2024 FlowFace motivates temporal joint fitting and motion smoothness, while Coherent3D (CVPR 2025) separates stable identity geometry from per-frame changes. W70 is a low-cost, non-neural feasibility challenger, not a reproduction of either method.
- **Data/limits:** existing RDF-232 30-step synthetic trajectory built from fixed camera photos, with synthetic scale, blur and eye-line stress. No actual phone video. Exact whole/nose, registered 5,023-triangle surface RMS, both ratio APEs and predicted `tgtRatio`; all 10,000-resample subject-bootstrap pairs and every topology-guarded mesh are reported.
- **Gate:** scan RMS CI must favor local fusion; whole and nose upper bounds must be <= +0.05 mm; neither ratio APE may show a clear regression; local must beat the nonlocal control on scan RMS; local support >=90% of slots; zero retained flips. Protocol: [`W70_PROTOCOL.md`](W70_PROTOCOL.md).
- **Run:** Colab L4 job `20261228_153529_agent2_w70_local_burst_landmark_consensus_r5`, exit 0, 319.0 s runner runtime; 232 subjects, 6,960 synthetic frames, 696 topology-guarded outputs.
- **Result:** local minus raw: whole RMSE −0.385 mm (95% CI [−0.516, −0.260]), nose −0.319 mm ([−0.466, −0.180]), exact 5,023-surface RMS −0.420 mm ([−0.610, −0.244]); `refRatio` APE −0.049 pp ([−0.474, +0.393]); `baryRef` APE −0.232 pp ([−0.584, +0.133]). Local minus nonlocal surface RMS was −0.167 mm ([−0.276, −0.071]). All used 10,000 paired subject-bootstrap resamples. Zero retained triangle flips.
- **Gate:** 347/1,160 local keyframe slots had a qualifying neighbor (29.91%); required support was 90%. The overall gate failed despite favorable surface, whole, nose, ratio guard, and topology outcomes. Do not promote.
- **Limit:** synthetic fixed-photo resampling only; no live phone video or external-cohort claim. Full detail: [`W70_REPORT.md`](W70_REPORT.md) and [`agent2_w70_local_burst_landmark_consensus_result.json`](../../artifacts/agent2_colab_explorer/agent2_w70_local_burst_landmark_consensus_result.json).

## W71 — Wider local temporal window (completed; support gate failed)

- **Hypothesis:** increasing only the local temporal radius from two to four trajectory steps, while keeping the 7.5° yaw rule and maximum of two distinct-source neighbors, will raise support and preserve W70's local-over-nonlocal exact-surface benefit.
- **Comparisons:** same five uniform keyframes and same 232 subjects; raw input, W70 radius-two local policy, radius-four local policy, and same-yaw nonlocal controls matched to each policy's neighbor count. The nonlocal gap is at least six steps for the radius-four arm. No threshold fitting across subjects; all endpoints receive paired subject bootstrap CIs and the topology guard.
- **Run:** L4 job `20261228_154600_agent2_w71_wider_temporal_window`, exit 0, 341.7 s, 232 subjects, 928 topology-guarded meshes.
- **Result:** radius four minus raw: whole −0.539 mm (95% CI [−0.687, −0.402]), nose −0.419 mm ([−0.578, −0.269]), exact scan RMS −0.664 mm ([−0.883, −0.466]). It beat W70 radius two on scan RMS by 0.244 mm ([−0.374, −0.129]) and nonlocal control by 0.449 mm ([−0.618, −0.297]); 10,000 paired subject-bootstrap resamples. Zero retained flips.
- **Support gate:** 410/1,160 slots (35.34%), up from 347/1,160 (29.91%) in W70; still below 90%. Overall gate failed; no promotion.
- **Boundary:** synthetic fixed-photo sweep only. See [`W71_REPORT.md`](W71_REPORT.md) and [`agent2_w71_wider_temporal_window_result.json`](../../artifacts/agent2_colab_explorer/agent2_w71_wider_temporal_window_result.json).
- **Next:** W72 isolates yaw tolerance (7.5° to 15°) at the radius-four window, retaining distinct-source requirement and exact five-view reconstruction input.

## W72 — Wider yaw tolerance (completed; support gate failed)

- **Hypothesis:** with W71's four-step temporal radius fixed, increasing only yaw tolerance from 7.5° to 15° will increase useful local support while keeping local-over-W71 and local-over-nonlocal scan RMS gains.
- **Comparisons:** raw, W70 radius-two/7.5°, W71 radius-four/7.5°, W72 radius-four/15°, and a count-matched nonlocal control. Keep distinct-source requirement, two-neighbor cap, five uniform reconstruction views, aligner, fusion, scoring and topology guard fixed.
- **Run:** L4 job `20261228_155704_agent2_w72_wider_yaw_tolerance`, exit 0, 370.1 s, 232 subjects and 1,160 guarded meshes.
- **Result:** vs raw, whole RMSE −0.801 mm (95% CI [−0.978, −0.633]), nose −0.541 mm ([−0.715, −0.372]), exact scan RMS −0.982 mm ([−1.237, −0.728]). Scan RMS improved by 0.318 mm over W71 ([−0.514, −0.128]) and 0.599 mm over the nonlocal control ([−0.813, −0.398]); paired 10,000-resample subject bootstrap. Ratio intervals cross zero; zero retained flips.
- **Support:** 658/1,160 slots (56.72%), up from 35.34% at W71, but below the 90% requirement. Overall gate failed; no promotion.
- **Evidence:** [`W72_PROTOCOL.md`](W72_PROTOCOL.md), [`W72_REPORT.md`](W72_REPORT.md), and [`agent2_w72_wider_yaw_tolerance_result.json`](../../artifacts/agent2_colab_explorer/agent2_w72_wider_yaw_tolerance_result.json).

## W73 — Further yaw tolerance (completed; coverage/accuracy tradeoff failed gate)

- **Hypothesis:** at fixed radius four, increasing only yaw tolerance from 15° to 25° will raise qualifying local support toward 90% while retaining W72's scan benefit over raw, W71, and a count-matched nonlocal control.
- **Controls:** compare raw, W70 radius-two/7.5°, W71 radius-four/7.5°, W72 radius-four/15°, W73 radius-four/25°, and W73 count-matched nonlocal. Preserve distinct-source and two-neighbor limits, same five uniform views, alignment, fusion, scoring and topology checks.
- **Run:** L4 job `20261228_160815_agent2_w73_further_yaw_tolerance`, exit 0, 397.6 s, 232 subjects, 1,392 guarded meshes.
- **Result:** vs raw, whole RMSE −0.669 mm (95% CI [−0.861, −0.481]), nose −0.394 mm ([−0.567, −0.215]), exact scan RMS −0.838 mm ([−1.117, −0.558]). Vs W72, scan was +0.144 mm ([−0.024, +0.317]) and whole/nose were significantly worse. It beat nonlocal scan RMS by 0.401 mm ([−0.649, −0.148]). Ratio comparisons crossed zero. 10,000 paired subject-bootstrap resamples; zero retained flips.
- **Support:** 845/1,160 slots (72.84%), up from 56.72%; below the 90% requirement. Overall gate failed; not promoted.
- **Evidence:** [`W73_PROTOCOL.md`](W73_PROTOCOL.md), [`W73_REPORT.md`](W73_REPORT.md), and [`agent2_w73_further_yaw_tolerance_result.json`](../../artifacts/agent2_colab_explorer/agent2_w73_further_yaw_tolerance_result.json).

## W74 — Wider temporal radius at 25° yaw (completed; support gate failed)

- **Hypothesis:** with yaw tolerance fixed at 25°, increasing the local time radius from four to eight steps will increase support while preserving the five-view geometry gain against raw and a count-matched nonlocal control.
- **Comparisons:** raw, W72 radius-four/15°, W73 radius-four/25°, W74 radius-eight/25°, and W74 nonlocal (`|dt|>=10`, yaw gap <=25°). Keep distinct-source requirement, two-neighbor cap, same five uniform views, alignment, fusion, endpoints, bootstrap and topology guard.
- **Run:** L4 job `20261228_161826_agent2_w74_wider_temporal_radius`, exit 0, 421.8 s, 232 subjects and 1,624 guarded meshes.
- **Result:** vs raw, whole RMSE −0.806 mm (95% CI [−0.999, −0.608]), nose −0.510 mm ([−0.702, −0.313]), exact scan RMS −1.121 mm ([−1.419, −0.813]). Scan improved vs W73 by 0.283 mm ([−0.396, −0.177]) and nonlocal by 0.615 mm ([−0.855, −0.376]); vs W72 the −0.138 mm CI crossed zero ([−0.335, +0.054]). Paired 10,000-subject bootstrap; zero flips.
- **Support:** 906/1,160 slots (78.10%), below 90%. Overall gate failed; no promotion.
- **Evidence:** [`W74_PROTOCOL.md`](W74_PROTOCOL.md), [`W74_REPORT.md`](W74_REPORT.md), and [`agent2_w74_wider_temporal_radius_result.json`](../../artifacts/agent2_colab_explorer/agent2_w74_wider_temporal_radius_result.json).

## W75 — Radius twelve at 25° yaw (completed; support gate failed; radius plateau)

- **Hypothesis:** increasing only temporal radius from eight to twelve steps at fixed 25° yaw may close the remaining support gap while preserving W74's scan benefit.
- **Comparisons:** raw, W72 radius-four/15°, W73 radius-four/25°, W74 radius-eight/25°, W75 radius-twelve/25°, plus matched nonlocal (`|dt|>=14`, yaw gap <=25°). Preserve exact five views, distinct-source rule, two-neighbor cap, aligner, fusion, metrics and topology guard.
- **Gate:** >=90% support; scan CI favors W75 over raw, W74 and control; whole/nose upper CIs <= +0.05 mm; no ratio regression; zero flips. Otherwise reject. Synthetic fixed-photo scope only.
- **Run:** Colab L4 job `20261228_162858_agent2_w75_radius_twelve_yaw25`, exit 0, 448.16 s; 232 subjects, 1,856 guarded meshes.
- **Result:** vs raw, whole/nose/exact scan RMS −0.806/−0.510/−1.121 mm; scan CI [−1.418, −0.822]. `refRatio` APE +0.592 pp (CI [−0.018, +1.216]), `baryRef` +0.101 pp (CI [−0.405, +0.619]). W75 was numerically identical to W74 on all evaluated metrics; no radius-12 gain. Vs W72 scan delta −0.138 mm (CI [−0.332, +0.060]), inconclusive, with `refRatio` APE regression +0.473 pp (CI [+0.059, +0.898]). Vs nonlocal scan delta −0.589 mm (CI [−0.844, −0.335]).
- **Support/topology:** 906/1,160 (78.10%), unchanged from W74 and below 90%; zero retained flips. Gate failed; no promotion.
- **Boundary:** synthetic fixed-photo resampling only; no real phone-video validation or production change.
- **Evidence:** [`W75_PROTOCOL.md`](W75_PROTOCOL.md), [`W75_REPORT.md`](W75_REPORT.md), and [`agent2_w75_radius_twelve_yaw25_result.json`](../agent2_colab_explorer/agent2_w75_radius_twelve_yaw25_result.json).

## W76 — 35° yaw tolerance at radius eight (completed; support and ratio gates failed)

- **Hypothesis:** widening only yaw tolerance from 25° to 35° at radius eight will lift support past 90% while preserving surface gains.
- **Run:** L4 job `20261228_164034_agent2_w76_yaw35_radius8`, exit 0, 448.72 s; 232 subjects and 1,856 guarded meshes.
- **Result:** local-minus-raw whole/nose/exact scan RMS −0.883/−0.581/−1.198 mm; scan CI [−1.508, −0.886]. `refRatio` APE +0.704 pp (CI [+0.049, +1.376]), a clear regression. Vs W74 scan delta −0.078 mm (CI [−0.200, +0.049]), inconclusive; vs nonlocal −0.444 mm (CI [−0.742, −0.141]).
- **Support/topology:** 1,039/1,160 slots (89.57%), narrowly below 90%; zero retained flips. Overall gate failed; not promoted.
- **Boundary/evidence:** synthetic fixed-photo only; no production change. [`W76_PROTOCOL.md`](W76_PROTOCOL.md), [`W76_REPORT.md`](W76_REPORT.md), [`agent2_w76_yaw35_radius8_result.json`](../agent2_colab_explorer/agent2_w76_yaw35_radius8_result.json).

## W77 — 40° yaw tolerance at radius eight (completed; ratio gate failed)

- **Hypothesis:** widening yaw tolerance from 35° to 40° at radius eight may lift support beyond 90%; preserve surface gains and guard ratios.
- **Run/result:** L4 job `20261228_165034_agent2_w77_yaw40_radius8`, exit 0, 448.76 s; 232 subjects, 1,856 guarded meshes. Local-minus-raw whole/nose/exact scan RMS −1.011/−0.644/−1.353 mm; scan CI [−1.668, −1.034]. Vs W74 scan delta −0.232 mm (CI [−0.373, −0.095]); vs nonlocal −0.371 mm (CI [−0.649, −0.090]). `refRatio` APE +0.693 pp (CI [+0.046, +1.360]), a clear regression.
- **Support/topology:** 1,077/1,160 slots (92.84%), above 90%; zero retained flips. Overall gate failed on `refRatio`; no promotion.
- **Boundary/evidence:** synthetic fixed-photo only; no production change. [`W77_PROTOCOL.md`](W77_PROTOCOL.md), [`W77_REPORT.md`](W77_REPORT.md), [`agent2_w77_yaw40_radius8_result.json`](../agent2_colab_explorer/agent2_w77_yaw40_radius8_result.json).


## W78 — Hold ratio-defining landmarks during local-burst fusion (completed; rejected)

- **Scout:** FaceLift (2024) uses multi-frame videos for 3D landmark cross-frame consistency; this motivates temporal consistency, not this specific heuristic. RealDenseFace-Ava256 is a new Hugging Face multi-view RGB/FLAME listing with camera parameters and a noncommercial card; it is not an independent physical-scan cohort and is not needed or downloaded. Sources: [FaceLift paper](https://arxiv.org/abs/2405.19646), [RealDenseFace-Ava256 card](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256).
- **Hypothesis:** W77’s radius-8/40° fusion improves scan RMS and support but raises `refRatio` APE. Holding x/y at the four ratio-defining vertices (129, 358, 133, 362) at each selected frame’s original detector positions may remove the ratio regression while retaining scan gain.
- **Factor/control:** change only these four landmark coordinates within W77 local fusion. Keep exactly five RGB views, radius/yaw/source rules and reconstruction fixed. Compare W77 full local, raw, count-matched nonlocal, and a deterministic subject-deranged local-residual null.
- **Gate:** exact scan RMS CI below zero vs raw/nonlocal/shuffled null; anchor-holdout scan upper CI vs W77 <=+0.05 mm; whole/nose upper CIs vs raw <=+0.05 mm; neither ratio APE clearly regresses; zero flips. Single L4 run; synthetic fixed-photo only; no external data staged.
- **Result:** L4 job `20261228_170708_agent2_w78_ratio_anchor_holdout`, exit 0, 500.34 s; 232 subjects and 2,320 guarded meshes. Anchor-preserving minus raw: whole/nose/scan −1.069/−0.844/−1.427 mm; scan CI [−1.738, −1.107]. `refRatio` APE +1.484 pp (CI [+0.811, +2.168]); `baryRef` +1.031 pp (CI [+0.451, +1.623]). Versus W77 full local, ratios worsened further and scan improved by only 0.074 mm (CI [−0.123, −0.031]). The deranged-subject residual null also improved scan over raw by 0.740 mm (CI [−1.135, −0.336]) while worsening both ratio APEs; some gain is shared/systematic. Zero flips. Rejected; synthetic-only. See [`W78_REPORT.md`](W78_REPORT.md) and [`agent2_w78_ratio_anchor_holdout_result.json`](../agent2_colab_explorer/agent2_w78_ratio_anchor_holdout_result.json).


## W79 — Three-scale landmark test-time augmentation (completed; no scan gain)

- **Literature:** FaceLift (2024) uses multi-frame video for 3D facial landmark consistency; this motivates consistency checks but does not establish TTA gains ([arXiv:2405.19646](https://arxiv.org/abs/2405.19646)). The 2026 RealDenseFace-Ava256 HF card lists RGB plus FLAME and camera labels under CC-BY-NC; it is not a scan-independent cohort and is not downloaded ([dataset card](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256)).
- **Hypothesis:** averaging inverse-mapped MediaPipe landmarks from centered input scales 0.9, 1.0, and 1.1 for each of the same five views reduces exact scan RMS versus single-scale inference without ratio or topology regression.
- **Factor/controls:** detector TTA only; preserve exactly five RGB views. Compare single-scale raw, W77 local-burst, same-subject nonlocal, and a deterministic subject-deranged TTA-minus-raw residual null. All image transforms retain original tensor size and are analytically inverse-mapped before averaging.
- **Gate:** scale-ensemble complete detection on >=95% of selected frames; scan CI below zero versus raw/nonlocal/shuffled null; whole/nose noninferiority <=+0.05 mm; no clear `refRatio`/`baryRef` APE regression; zero triangle flips. One L4 run, no new data.
- **Result:** L4 job `20261228_172108_agent2_w79_multiscale_landmark_tta`, exit 0, 539.66 s. Three-scale detections succeeded on 1,134/1,160 selected frames (97.76%). TTA minus raw: whole +0.0075 mm (CI [−0.0494,+0.0628]), nose −0.0044 mm (CI [−0.0702,+0.0598]), scan +0.0138 mm (CI [−0.0795,+0.1058]); ratios inconclusive. Scan TTA-minus-shuffled null +0.0057 mm (CI [−0.1029,+0.1107]). Whole/nose noninferiority bounds narrowly fail; no scan gain, zero flips across 2,320 meshes. Rejected. See [`W79_REPORT.md`](W79_REPORT.md) and [`agent2_w79_multiscale_landmark_tta_result.json`](../agent2_colab_explorer/agent2_w79_multiscale_landmark_tta_result.json).


## W80 — Flip-equivariant 468-landmark TTA (completed; scan gain rejected)

- **Hypothesis:** one horizontally flipped pass, unflipped with a verified 468-index mirror involution, averaged with the original prediction will reduce scan RMS versus single-scale MediaPipe on the same five views.
- **Mapping integrity:** the initial map derived from mean RDF-232 geometry was subsequently audited against MediaPipe’s canonical 468-vertex face OBJ. All 468 indices matched exactly; both maps are bijective involutions preserving all 898 triangles. Official references: [canonical face model](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj), [Face Mesh geometry docs](https://chuoling.github.io/mediapipe/solutions/face_mesh).
- **Controls:** W79 raw, W77 local/nonlocal, mirrored TTA, and a deterministic subject-deranged mirrored-TTA residual null. Exactly five RGB views; same RDF-232 synthetic fixed-photo data; 10,000 paired subject bootstrap; all endpoints and zero-flip gate.
- **Gate:** require verified mirror map, at least 95% flip detection coverage, scan CI below zero vs raw/nonlocal/shuffled null, whole/nose noninferiority <=+0.05 mm, no clear ratio regression, zero flips. No external data or production inference.
- **Run/result:** L4 job `20261228_173801_agent2_w80_flip_equivariant_landmark_tta`, exit 0, 517.17 s script runtime; 232 subjects, 6,960 attempted synthetic frames, exactly five RGB inputs per fusion. Flip detection coverage 1,147/1,160 (98.88%). Flip-TTA minus raw whole/nose/exact 5,023-surface RMS −0.0340/−0.0707/−0.0549 mm; exact scan CI [−0.1508,+0.0394], crossing zero. `refRatio` APE +0.0842 pp (CI [−0.1794,+0.3330]); `baryRef` −0.0788 pp (CI [−0.3220,+0.1547]). Flip-TTA was +0.9269 mm scan RMS worse than count-matched nonlocal (CI [+0.7150,+1.1441]) and +0.0829 mm versus shuffled residual null (CI [−0.0486,+0.2223]). 10,000 paired subject bootstrap; zero retained flips over 2,320 meshes. Gate failed; no promotion.
- **Canonical audit:** L4 job `20261228_174909_agent2_w80_canonical_mirror_audit`, exit 0. The canonical MediaPipe OBJ permutation matches W80's initial map exactly (zero differing indices); mapping is verified.
- **Boundary/evidence:** synthetic fixed-photo replay, not real phone video; no RDF-11/external inference or production change. [`W80_PROTOCOL.md`](W80_PROTOCOL.md), [`W80_REPORT.md`](W80_REPORT.md), [`agent2_w80_flip_equivariant_landmark_tta_result.json`](../agent2_colab_explorer/agent2_w80_flip_equivariant_landmark_tta_result.json), and [`agent2_w80_canonical_mirror_audit_result.json`](../agent2_colab_explorer/agent2_w80_canonical_mirror_audit_result.json).

## W81 — Cross-view epipolar landmark denoising (completed; pair coverage invalidated by repeated sources)

- **Scout:** FaceLift learns 3D facial landmarks using multi-frame video consistency ([CVPR 2024 paper](https://arxiv.org/abs/2405.19646)); FlowFace fits dense face geometry across multiple observations with an alignment module ([CVPR 2024 paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Taubner_3D_Face_Tracking_from_2D_Video_through_Iterative_Dense_UV_to_Image_Flow_CVPR_2024_paper.pdf)). These motivate cross-view consistency as a research direction; neither establishes that epipolar denoising will improve this five-view CGF pipeline.
- **Hypothesis:** robust fundamental-matrix consistency across the same five uncalibrated RGB views can reduce 2D landmark noise before fusion and improve exact 5,023-surface RMS, without worsening whole-face/nose error or either ratio metric.
- **Feasibility gate:** estimate pairwise fundamental matrices from corresponding MediaPipe indices with robust fitting, then measure held-out-index Sampson residuals and inlier stability. Do not use camera IDs, extrinsics, or target scan geometry for per-scan fitting.
- **Factor/control:** keep exactly five uncalibrated RGB views. Compare raw, robust epipolar-projected coordinates with a prespecified small correction, and subject-deranged residual null; preserve W77 local/nonlocal controls for interpretation. Fit any correction strength only inside subject-disjoint RDF-232 GroupKFold. Evaluate locked RDF-11 and external cohorts only after a development gate passes.
- **Run/result:** L4 job `20261228_175701_agent2_w81_cross_view_epipolar_landmark_denoising`, exit 0, 556.04 s. All 2,320 positional pairs passed the held-out-index test, but the subsequent source-identity audit showed this coverage was inflated: the five selected slots repeated source photos for every subject. Candidate-minus-raw whole/nose/scan RMS +0.0162/+0.0205/+0.0245 mm; scan CI [−0.0233,+0.0742]. `refRatio` APE +0.0397 pp (CI [−0.0309,+0.1115]); `baryRef` +0.0619 pp (CI [+0.0063,+0.1329], clear regression). Vs nonlocal scan +1.0063 mm (CI [+0.7965,+1.2251]); vs subject-shuffled null +0.0431 mm (CI [−0.0037,+0.0997]). 10,000 paired subject bootstrap; zero retained flips across 2,320 meshes. Gate failed.
- **Source audit:** selected five slots had only three unique source photos for 227 subjects and four for five subjects. The L4 full-trajectory audit found >=5 unique source photos for every subject (5:1, 6:35, 7:125, 8:59, 9:12), enabling W82's distinct-source selection. The first naive coverage count is not treated as valid distinct-view evidence.
- **Boundary/evidence:** synthetic fixed-photo sweep, not real phone capture; no production change. [`W81_PROTOCOL.md`](W81_PROTOCOL.md), [`W81_REPORT.md`](W81_REPORT.md), [`agent2_w81_cross_view_epipolar_landmark_denoising_result.json`](../agent2_colab_explorer/agent2_w81_cross_view_epipolar_landmark_denoising_result.json), and [`agent2_w81_source_view_diversity_audit_retry_result.json`](../agent2_colab_explorer/agent2_w81_source_view_diversity_audit_retry_result.json).

## W82 — Distinct-source five-view epipolar denoising (completed; no scan gain)

- **Hypothesis:** robust epipolar correction may reduce landmark noise when the five selected inputs are five genuinely distinct source photos; this directly tests whether W81's neutral/negative result came from repeated-photo pair inflation.
- **Selector:** per source ID, choose the cleanest trajectory instance (unit-scale proximity, fixed blur/eye-line penalties), then select five source IDs at evenly spaced estimated-yaw quantiles. The all-trajectory L4 audit found at least five source IDs for all 232 subjects. IDs are used only to de-duplicate benchmark selection, never as model input or calibration.
- **Method/controls:** preserve W81 alternating-index held-out Sampson fit and shuffled-index null, lambda=0.25 and 3 px per-pair cap, same five distinct images for raw/epipolar arms, W77 local/nonlocal controls, and subject-deranged residual null. Report unique source IDs and exact 10 pair diagnostics.
- **Gate:** require exactly five distinct photos per subject, >=95% usable distinct-source pairs, scan CIs below zero vs raw/nonlocal/shuffled, whole/nose upper CIs <=+0.05 mm, no `refRatio`/`baryRef` regression, zero flips. Synthetic fixed-photo scope; no production edits.
- **Run/result:** L4 job `20261228_181421_agent2_w82_distinct_source_epipolar_denoising`, exit 0, 558.10 s; exactly five distinct photos for all 232 subjects, 2,320/2,320 distinct-source pairs passed held-out-index fitting. Candidate-minus-raw whole/nose/scan RMS −0.0086/−0.0081/−0.0161 mm; scan CI [−0.0716,+0.0375]. `refRatio` APE −0.1021 pp (CI [−0.3164,+0.0500]); `baryRef` −0.0572 pp (CI [−0.2599,+0.1036]). Scan was +0.3185 mm worse than nonlocal (CI [+0.0988,+0.5390]) and −0.0165 mm versus shuffled null (CI [−0.0699,+0.0340]). 10k paired bootstrap; zero flips over 2,320 meshes. Scan-gain gates failed; no promotion.
- **Boundary/evidence:** synthetic fixed-photo trajectory replay; not real phone capture. [`W82_PROTOCOL.md`](W82_PROTOCOL.md), [`W82_REPORT.md`](W82_REPORT.md), and [`agent2_w82_distinct_source_epipolar_denoising_result.json`](../agent2_colab_explorer/agent2_w82_distinct_source_epipolar_denoising_result.json).


## W83 — Yaw-coverage versus random distinct-source selector (running)

- **Primary question:** does the W82 deterministic yaw-quantile selector beat a fixed subject-seeded random selector when both choose five distinct source photos?
- **Arms and metrics:** same RDF-232 fixed-photo trajectory, MediaPipe detector, fusion path and scan scoring; five views per arm; 10,000 paired subject bootstrap for whole/nose RMSE, registered scan RMS, `refRatio` and `baryRef` APE; paired selector contrast is yaw raw minus random-distinct raw. Gate requires scan CI upper bound <0, whole/nose upper bounds <=+0.05 mm, ratio APE upper bounds <=0, and zero flips.
- **Run:** queued on the live Colab Pro NVIDIA L4 as `20261228_183310_agent2_w83_distinct_source_selector_ablation`; result pending. The benchmark remains synthetic fixed-photo resampling, not real capture. No production edits.

## W83 — Yaw-coverage selector versus random distinct-source selector (completed; yaw selector rejected)

- **Hypothesis/contrast:** compare the W82 yaw-quantile selector with one fixed subject-seeded random selector, both choosing five distinct source photos. Both use the same detector and fusion pipeline; the primary contrast is yaw-quantile minus random-distinct error.
- **Execution:** L4 job `20261228_183310_agent2_w83_distinct_source_selector_ablation`, exit 0, bridge elapsed 622.77 s. All 232 subjects had five unique photos per arm; all 2,320 retained epipolar pair checks passed. 10,000 paired subject-bootstrap resamples; zero flips over 2,552 meshes and 11 methods.
- **Result:** yaw minus random whole/nose/5,023-surface RMS = +0.0914/+0.0377/+0.1812 mm; scan CI [+0.0101,+0.3565]. `refRatio` APE +0.0361 pp (CI [−0.3506,+0.4368]); `baryRef` APE +0.3430 pp (CI [−0.0400,+0.7362]). Distinct-photo and zero-flip gates passed; scan gain, whole/nose noninferiority, and ratio gates failed. No promotion.
- **Interpretation:** the scan result favors this one random draw over yaw quantiles, but a single random set per subject does not estimate random-selector seed variability. W84 will repeat distinct-source random selection with multiple prespecified seeds. This is synthetic fixed-photo replay, not real capture; no RDF-11, external cohort, or production changes.
- **Evidence:** [`W83_PROTOCOL.md`](W83_PROTOCOL.md), [`W83_REPORT.md`](W83_REPORT.md), and [`agent2_w83_distinct_source_selector_ablation_result.json`](../agent2_colab_explorer/agent2_w83_distinct_source_selector_ablation_result.json).

## W84 — Repeated random distinct-source selector sensitivity (prepared)

- **Hypothesis:** W83's one random draw may not represent the random-selector distribution. Five subject-seeded draws estimate within-subject seed variation and compare each draw and the per-subject seed mean against the same yaw-quantile selector.
- **Literature context:** recent view-selection work combines image quality and coverage or targets predicted reconstruction gain; these are broader scene/view-selection methods and do not establish face-specific gains in this uncalibrated RDF benchmark. W84 measures random draw variability directly instead of importing their claims.
- **Design:** same RDF-232 fixed-photo sweep, detector, cleanest-per-source representatives, fusion and exact scan metrics; five distinct source IDs in each of five random draws per subject; 10,000 paired-subject bootstrap CIs for yaw-minus-each-draw and yaw-minus-five-draw subject mean; report within-subject seed SD. Zero-flip audit across all output meshes. Characterization only, no production promotion.
- **Completed:** attempts 1 and 2 failed before scoring (oversized 15-arm Node JSON, then a stale shuffle reference). The six-arm run completed on L4 as `20261228_190808_agent2_w84_random_distinct_selector_seed_sensitivity_retry2`, exit 0, 419.90 s. Five distinct-source random draws per subject; 10,000 paired-subject bootstrap resamples; zero flips across 1,392 meshes. Yaw minus five-draw mean: whole/nose/scan +0.0946/+0.0499/+0.1670 mm; scan CI [+0.0308,+0.3036]. All five random draws had lower mean scan RMS than yaw; 3/5 per-seed scan CIs excluded zero. No production promotion; fixed-photo synthetic scope. The requested collector paths did not match the first output naming convention, so the exact JSON printed in L4 stdout was preserved locally; the builder now aligns output and collection filenames.

## W85 - Image-only within-source quality selection (prespecified)

- **Question:** can image-only sharpness and eye-openness signals replace synthetic sequence-index penalties when selecting one frame from each of five fixed source photos?
- **Control:** hold the yaw selector's five source-photo IDs fixed; compare the existing sequence-aware representative with a representative chosen from image-only quality. This isolates within-photo choice from source-photo selection.
- **Measures:** whole/nose RMSE, exact scan RMS, ratio metrics, selection scores/IDs, 10k paired subject bootstrap, and zero flips. The image-only score cannot use trajectory index, injected-stress labels, subject identity, target scans, camera calibration, or future frames.
- **Completed:** L4 job `20261228_192543_agent2_w85_image_only_within_source_quality_selection`, exit 0, 346.88 s. Same five source IDs for all 232 subjects; image-only composite changed 778/1,160 frame instances. Candidate-minus-sequence whole/nose/scan +0.0592/+0.0602/+0.0521 mm; scan CI [−0.0280,+0.1344]. Whole/nose regression CIs are above zero. Zero flips over 464 meshes. No promotion; synthetic fixed-photo replay. W86 isolates sharpness and eye-openness components. See [`W85_PROTOCOL.md`](W85_PROTOCOL.md) and [`W85_REPORT.md`](W85_REPORT.md).


## W86 - Image-only score component ablation (prespecified)

- **Question:** does face-crop sharpness alone or eye openness alone avoid the W85 composite score's face/nose regression while holding the same five source photos?
- **Arms:** sequence-aware baseline, sharpness-only, eye-openness-only, and W85 combined score; fixed source IDs.
- **Metrics:** whole/nose RMSE, exact scan RMS, ratio metrics, 10k paired subject bootstrap, selected frame audit and zero flips. No target-metric tuning.
- **Completed:** L4 job `20261228_193616_agent2_w86_image_only_score_component_ablation`, exit 0, 459.52 s. Across 232 subjects, sharpness-only significantly regressed whole/nose/scan RMS (+0.0610/+0.0554/+0.0661 mm; scan CI [+0.0018,+0.1408]); eye-only geometry changes were inconclusive but refRatio and baryRef APE improved (−0.737/−0.393 pp, both CIs below zero); combined whole/nose regressed (+0.0592/+0.0602 mm) and scan CI crossed zero. Zero flips across 928 meshes. No promotion; synthetic fixed-photo replay. See [`W86_PROTOCOL.md`](W86_PROTOCOL.md) and [`W86_REPORT.md`](W86_REPORT.md).


## W87 - Synthetic stress-label leakage audit

- **Completed:** L4 job `20261228_194901_agent2_w87_selection_stress_audit`, exit 0. W85/W86 baseline source selection explicitly penalized known injected global- and eye-region-blur slots. This makes its comparison against image-only arms unfair; observed stress-selection counts are descriptive only. W85/W86 geometry deltas are retained as exploratory, not evidence of improvement. See [`W87_REPORT.md`](W87_REPORT.md).

## W88 - Leakage-free image-quality ablation

- **Hypothesis:** the W85/W86 image-only frame scores may have a measurable geometry effect when compared with a baseline that receives no injected-stress labels.
- **Control:** choose each source photo's baseline frame only by closeness to neutral rescale factor, then select five source IDs by yaw quantiles. Candidate scores choose within those same IDs. No stress labels or target metrics enter selection.
- **Failure condition:** any subject/source support mismatch, nonzero retained triangle flips, or failure of prespecified geometry/ratio gates. Synthetic replay cannot promote a production change.
- **Completed:** L4 job `20261228_195136_agent2_w88_leakage_free_image_quality_ablation`, exit 0, 462.11 s. All 232 subjects used identical five distinct source IDs; zero flips over 928 meshes. Sharpness-only regressed whole/nose/scan (+0.0626/+0.0717/+0.0700 mm, all CIs above zero); combined regressed whole/nose (+0.0634/+0.0817 mm); eye-only regressed nose (+0.0718 mm, CI [+0.0062,+0.1398]) while reducing refRatio/baryRef APE (−0.671/−0.358 pp, CIs below zero), with whole/scan intervals crossing zero. No geometry-wide win or promotion; synthetic fixed-photo scope. See [`W88_PROTOCOL.md`](W88_PROTOCOL.md) and [`W88_REPORT.md`](W88_REPORT.md).


## W89 - Locked RDF-11 RGB input feasibility

- **Completed:** Colab inventory job `20261228_200231_agent2_w89_locked_validation_asset_inventory`, exit 0. Locked caches contain 11 subjects of 5-view landmarks and 5,023-point scans, but no staged RDF-11 RGB frame trajectories. The available RGB archive manifest covers the 232-subject development cohort only. No validation was run and no data was downloaded. See [`W89_REPORT.md`](W89_REPORT.md).

## W90 - Independent RGB plus scan benchmark scout

- **Question:** is there an authorized independent multi-view RGB and registered-scan dataset suitable for a five-view, subject-disjoint validation of capture selection?
- **Gate:** verify license/access, source-image availability, registered geometry, subject identity separation, and feasible five-view construction before staging any data.
- **Status:** research scout pending.


## W90 - RealDenseFace-Ava256 public validation candidate

- **Completed:** verified the public HF repo is ungated and tagged CC BY-NC 4.0; its validation split has 13 subjects and 18,635 RGB observations. A Colab L4 probe confirmed 60 frames × 24 cameras and 5,023 registered FLAME vertices for one subject. Exact validation subject image archives plus registrations were estimated at ~1.07 GiB by HTTP headers. See [`W90_REPORT.md`](W90_REPORT.md).

## W91 - Validation-only cohort ingest

- **Completed:** Colab L4 downloaded the 13 validation subjects only and SHA-256 checked 47 files. The staged cohort is 1,191,608,182 bytes (1.110 GiB), 18,635 image observations across 777 frames; all local files pass a second full hash audit. The data is locally excluded from Git. The target is a fitted FLAME registration, not a physical scan; triangle-surface metrics require further topology/license review. See [`W91_REPORT.md`](W91_REPORT.md) and the dataset [`README.md`](../../data/external_bench/realdenseface_ava256_validation/README.md).

## W92 - External five-view selector feasibility

- **Question:** can image-only face yaw select five views with better calibrated angular coverage than random five-view draws, without passing calibration to the selector?
- **Completed:** Colab Pro L4 job `20261228_204352_agent2_w92_uncalibrated_five_view_selection_feasibility`, exit 0, 372.05 s. On 13 held-out RealDenseFace-Ava256 validation identities, 776/777 registered frames (99.87%) had at least five detected views; 18,635 RGB images were decoded and 14,360 yielded landmarks. Yaw-quantile selection reduced the subject-weighted largest circular azimuth gap by 17.44° versus the mean of 10 fixed random draws (10,000 paired subject-cluster bootstrap; 95% CI [−19.14°, −15.82°]); the per-frame difference favored yaw on 714/776 frames and all 13 subject means were negative.
- **Interpretation:** the absolute yaw-selected maximum gap remained large (261.21° mean across valid frames), so five views still leave a major blind sector on this rig. This establishes only relative angle-coverage feasibility on synchronized multi-camera data. It does not show better reconstruction, natural handheld capture, or physical-scan accuracy. Target registrations are fitted FLAME surfaces. No production change or selector promotion.
- **Evidence:** [`W92_REPORT.md`](W92_REPORT.md), [`W92_PROTOCOL.md`](W92_PROTOCOL.md), and [`../agent2_colab_explorer/agent2_w92_uncalibrated_five_view_selection_feasibility_result.json`](../agent2_colab_explorer/agent2_w92_uncalibrated_five_view_selection_feasibility_result.json).

## W93 - Selector-to-production reconstruction feasibility

- **Question:** can the exact production Face Studio fusion and CGF v11.2 runtime be exercised on the external selector cohort and scored with the campaign's required continuous-surface metric?
- **Audit:** Colab L4 has Node v22 and Vite, and its `fusion.ts` hash matches this checkout. Its canonical-face source differs; `cgfProduction.ts`, `cgfNetProd.ts`, and the v11.2 binary weights are absent. The public validation registration NPZ contains fitted FLAME vertices but no triangle topology; the release notice says FLAME topology/model assets are separately licensed and not bundled.
- **Decision:** no reconstruction benchmark was run and no point-cloud metric was substituted for continuous-surface RMS. Exact production evaluation requires a controlled research-only source/weight staging path plus a separately authorized FLAME topology asset, or a new public benchmark that supplies legally usable surface faces. See [`W93_REPORT.md`](W93_REPORT.md).

## W94 - Follow-up external benchmark rights and fit scout

- **Question:** is there a newly identified public face/head benchmark that has multiview RGB, registered surface meshes, useful subject counts, and access terms compatible with the five-view out-of-sample protocol?
- **Findings:** FaceScape has 359 identities × 20 expressions of multiview RGB/camera/mesh tuples, but downloading requires a license agreement sent to the maintainers; use is noncommercial and publication is limited to a publishable subset. TopoRig has registered face meshes and MediaPipe mappings, but the released 121 GB package is a single-camera identity/expression corpus rather than multi-angle capture, so it cannot test five-view selection. 3dMDLab remains the existing eight-scan controlled benchmark; it does not supply a new identity-diverse handheld cohort.
- **Decision:** no gated/request-controlled source was accessed and no large archive was downloaded. No new qualifying dataset was found in this focused pass. Continue model work on already authorized cohorts and keep external physical-surface claims bounded to available evidence. See [`W94_REPORT.md`](W94_REPORT.md).

## W95 - DenseMarks multiview teacher feasibility

- **Paper/source:** Pozdeev et al., *DenseMarks: Learning Canonical Embeddings for Human Heads Images via Point Tracks*, ICLR 2026, arXiv:2511.02830. Official code is MIT; the 508 MB Hugging Face checkpoint is CC BY-NC 4.0 and publicly ungated. It predicts a 3D canonical embedding for every pixel and reports use in multiview correspondence/reconstruction.
- **Hypothesis:** the released teacher can run at 512×512 on the L4 in batch-one inference and produce canonical anchor coordinates that outperform a shuffled-anchor falsification control on held-out RealDenseFace images. This is a Tier B teacher-feasibility test, not a browser candidate.
- **Prespecified design:** 13 external validation subjects, three deterministic registered frames per subject, five W92 image-only yaw-selected RGB views per frame (195 scored images total). Crop each image from MediaPipe landmark bounds with fixed 1.35× square margin; pass only the RGB crop to DenseMarks. Sample its UVW map at the 79 official MediaPipe anchor indices, compare to the released fixed canonical coordinates, and compare against a deterministic within-image permutation of those 79 targets. Report 10,000 paired subject-bootstrap intervals, cross-view anchor spread, peak L4 memory, median/p95 latency, and all missingness.
- **Failure boundary:** stop if the public checkpoint is gated, weights/model code fail to load, the L4 is unavailable, fewer than 90% of selected images complete, output is nonfinite, or memory exceeds 21 GiB. Even a successful result is correspondence feasibility only: the anchor targets are the model's learned canonical convention, and this experiment does not measure Face Studio reconstruction or physical surface RMS.
- **Completed:** the retry exited 0 on Colab L4. All 195/195 selected images passed detection and inference; peak reserved memory was 0.697 GiB, median/p95 inference latency 25.08/26.14 ms. Aligned-minus-shuffled anchor error was −0.25172 L2 (subject-cluster bootstrap 95% CI [−0.25727, −0.24648], 13 subjects). This validates only compatibility with the published learned anchor convention. No production change or 3D accuracy claim. See [`W95_REPORT.md`](W95_REPORT.md).

## W96 - DenseMarks stereo implementation fit audit

- **Audit:** the official repository tree contains model/training and preprocessing code, but no stereo reconstruction module. The project page's stereo demo uses known camera poses and intrinsics; the paper appendix describes DLT over UVW maps.
- **Decision:** do not claim a reproduction or run calibrated stereo under the five-uncalibrated-RGB protocol. W95 remains canonical-anchor/inference feasibility only. A future stereo study needs an authorized runnable implementation and an explicit camera-pose input scope. See [`W96_REPORT.md`](W96_REPORT.md).

## W3 - SH9 photometric residual (historical evidence audit)

- **Design/status:** an earlier five-fold subject-group RDF-232 OOF experiment fit an SH9/photo-feature ridge residual with fold-local ridge/gamma/screened graph selection. The exact same pipeline was applied once to locked RDF-11 using RDF-232 fit only. Baseline was a fold-retrained CGF-v9 model, not current production CGF-v11.2.
- **RDF-232 OOF:** candidate-minus-v9 whole/nose/exact 5,023-triangle scan RMS = −0.1442/−0.1285/−0.3405 mm. Scan CI [−0.3681, −0.3130], whole [−0.1753, −0.1129], nose [−0.1862, −0.0715]. `refRatio` APE −0.8251 pp [−0.9911, −0.6597]; `baryRef` APE −0.1439 pp [−0.3224, +0.0340]. Zero retained flips.
- **Locked RDF-11:** candidate-minus-v9 whole/nose/exact scan = −0.1712/−0.1474/−0.3706 mm; scan CI [−0.4974, −0.2381], whole [−0.3335, −0.0088], nose [−0.3796, +0.1119]. `refRatio` APE −1.1534 pp [−1.6061, −0.6201]; `baryRef` APE +0.0594 pp [−0.7220, +0.8175]. Zero retained flips.
- **Limit:** no external zero-shot photometric feature/prediction pair is staged, and the v9 baseline is behind current v11.2. This is a real OOF/locked signal worth falsifying, not a production improvement claim. Evidence: `research/agent2_wave3_shading_residual_oof_l4.py`, `research/agent2_wave3_shading_locked_rdf11_l4.py`, and their result JSONs.

## W97 - External photometric-transfer asset audit

- **Completed on L4:** workspace inventory found the W3 feature cache only on the Drive bridge (`3,580,231` bytes, 232×468×18 RDF-232 features and 11×468×18 locked RDF-11 features) plus the corresponding W3 predictions. The only staged external cohort is 13-subject RealDenseFace-Ava256 validation: RGB archives and registered fitted-FLAME vertices, with no triangle topology. The remote workspace contains no matching external SH9 feature cache or aligned external baseline prediction. No RGB, scan, or model bytes were read/transferred by W97.
- **Decision:** external zero-shot transfer of W3 is not currently scoreable under the exact continuous-surface protocol. Do not replace the missing external surface with point-cloud distance. See [`W97_PROTOCOL.md`](W97_PROTOCOL.md) and the L4 inventory result.

## W98 - SH9 subject-derangement null

- **Question:** does W3's RDF-232 OOF scan gain depend on correctly paired per-subject photometric features and geometry residuals?
- **Prespecified control:** freeze W3's five outer-fold ridge/gamma/smoothing selections, fit the matched feature/residual model only on each fold's training identities, and compare with five deterministic fixed-point-free whole-subject feature derangements in train and held-out sets. Same correction bound, screened operator, topology guard, 10,000 paired subject bootstrap, and exact scan-surface metric; RDF-11 stays unopened.
- **Interpretation limit:** even a pass supports the SH9 feature-residual association only against this null on RDF-232 OOF. The base model is fold-retrained v9, so this is not evidence of beating current v11.2. No production change is allowed in W98.
- **Completed:** matched-minus-raw exact scan RMS −0.34048 mm (95% CI [−0.36830, −0.31152]), but matched-minus-mean-deranged-null was +0.00155 mm (CI [−0.01677, +0.02186]). The null-minus-raw scan gain was −0.34203 mm (CI [−0.36329, −0.32038]). Matched and null retained zero flips. The attribution gate failed: the null reproduced the entire scan gain within uncertainty. See [`W98_REPORT.md`](W98_REPORT.md).

## W99 - Mean-residual-only photometric control

- **Hypothesis:** a fold-training-subject mean residual, broadcast to held-out subjects and run through the same frozen W3 cap/smoother/guard, will reproduce W3's scan gain without RGB/SH9 features.
- **Control:** compare mean-only correction to raw and the saved matched W3 OOF candidate; same five RDF-232 subject folds, exact 5,023-triangle scan metric, five-fold-train-only residual means, 10,000 paired bootstrap, zero-flip gate. No RDF-11 or external cohort access.
- **Decision:** if mean-only beats raw and matched does not beat mean-only, treat the W3 effect as a cohort-level systematic residual, not subject-specific photometric evidence. Baseline is fold-retrained v9, so even a positive result cannot beat/current-v11.2 promotion gate.
- **Completed on L4:** train-fold mean-only minus raw exact scan RMS −0.47212 mm (95% CI [−0.50393, −0.44117]); W3 matched SH9 minus raw −0.34048 mm (CI [−0.36790, −0.31264]); matched minus mean-only +0.13164 mm (CI [+0.10838, +0.15602]). Whole/nose and refRatio favored mean-only; both arms had zero retained flips. The photo-specific attribution gate failed. Three attempts were needed; two earlier runs failed during final summary construction before producing a result. Still v9-base RDF-232 OOF only. See [`W99_REPORT.md`](W99_REPORT.md).
- **Next:** W100 will generate a compact, provenance-pinned exact CGF-v11.2 RDF-232 OOF cache using the original five-fold implementation, then enable paired challenger comparisons without opening locked/external cohorts.

## W100 - Exact v11.2 RDF-232 OOF cache

- **Completed on L4:** original five-fold CGF-v11.2 run reproduced whole/nose/exact scan RMS 5.51759/2.19032/4.50670 mm with zero flips. It wrote a 2.38 MB cache with subject/fold IDs, targets, predictions, seed and source/input hashes (SHA-256 `0ab2266a...9c533fc`). The full all-data checkpoint remained on Colab and was not collected. Two import-preflight attempts failed before training; the third completed. See [`W100_REPORT.md`](W100_REPORT.md).

## W101 - Transfer W3 matched and mean-only deltas to v11.2

- **Completed on L4:** matched SH9 delta reduced exact scan RMS by 0.2592 mm [CI −0.2857, −0.2326] but worsened nose RMSE by +0.1539 mm [CI +0.1013, +0.2085]. W99 mean-only reduced scan RMS by 0.3887 mm [CI −0.4164, −0.3599] and worsened nose by +0.0868 mm [CI +0.0377, +0.1369]. Both retained zero flips. Both fail the no-nose-regression gate; mean-only remains better on scan and `refRatio`. Three attempts, two pre-score failures. See [`W101_REPORT.md`](W101_REPORT.md).

## W102 - Non-nasal mean-only correction on v11.2

- **Completed on L4:** the fold-training mean residual was smoothed/capped as in W99 and forced to zero on all nasal vertices before the exact topology guard. On v11.2 RDF-232 OOF it reduced whole RMSE by 0.0686 mm [CI −0.1000, −0.0380], scan RMS by 0.3765 mm [−0.4046, −0.3481], and `refRatio` APE by 0.7044 pp [−0.8337, −0.5700]. Nose RMSE was exactly unchanged; `baryRef` CI crossed zero; zero flips. It passes the RDF-232 development gate and is frozen for one locked RDF-11 evaluation. No external claim or production promotion.

## W103 - Locked RDF-11 check of W102

- **Completed on L4:** the frozen W102 non-nasal correction reduced exact scan RMS by 0.3554 mm [CI −0.4809, −0.2226] and `refRatio` APE by 0.9961 pp [−1.3264, −0.5421] on 11 locked subjects. Nose RMSE stayed exactly fixed; whole-face and `baryRef` CIs crossed zero; both baseline/candidate had zero flips. Only RDF-11 was read; the external vault stayed closed. One locked check complete; see [`W103_REPORT.md`](W103_REPORT.md).

## W104 - Frozen W102 correction on established external cohorts

- **Completed on L4:** zero flips on all cohorts. AST-Face n=96 whole RMSE regressed +0.2391 mm [CI +0.2048,+0.2717]; nose stayed fixed. Pan Shot n=15 ratio MAPE regressed +0.7391 pp [+0.2453,+1.0926]. 3dMDLab n=8 ratio MAPE improved −0.7474 pp [−1.1984,−0.1762], while nasal surface IWD was inconclusive. Multiface n=8 ratio intervals crossed zero. The overall external transfer gate failed; do not promote or tune on these outcomes. These cohorts have prior project evaluation history, so this is not an untouched benchmark claim. See [`W104_REPORT.md`](W104_REPORT.md).

## W105 - Public five-view surface benchmark metadata scout

- **Completed on L4:** metadata-only audit of HSRD-100, Multi4D, RealDenseFace-Ava256, and Pixel3DMM. HSRD is public/ungated CC BY 4.0, but its 600-row manifest has zero sizes and the Hub tree returned only directories, so minimal five-photo-plus-scan staging size and exact pairing remain unverified. Multi4D API returned 401. RealDenseFace listed 41 files / 3.66 GB but is previously used and lacks independent physical-scan truth for this protocol. Pixel3DMM weights are 3.72 GB and the single-image FLAME method is not a direct five-view surface solution. No payload was downloaded. See [`W105_REPORT.md`](W105_REPORT.md).
- **Next:** retain HSRD as a metadata candidate only; do not download or claim external validation. Keep research development-only under RDF-232, with no further tuning on RDF-11 or the opened external bundle. A future HSRD step must first resolve exact source-photo/scan pairing and subset bytes using metadata only.

## W106–W108 — HSRD input scout and Face Anything feasibility

- **Completed on Colab L4:** W106 path-scoped HSRD metadata corrected W105's root-tree limitation and exposed exact one-pose sizes (Photos 1.167 GB; LOD2 scan 23.36 MB). W107 selected five RGB-only views from one 112-camera pose; no camera metadata entered selection. W108 ran the official Face Anything model jointly on those five crops at 504 px. All depth and canonical outputs were finite, predicted rotations were valid, and inference peak reserved VRAM was 12.32 GiB. This establishes execution feasibility only. It has no scan accuracy result; the checkpoint is CC BY-NC and stays research-only. One mask had full-crop support and one pose translation was near zero, so those inputs/outputs need review. See [`W106_W107_REPORT.md`](W106_W107_REPORT.md) and [`W108_REPORT.md`](W108_REPORT.md).
- **Next:** metadata-only HSRD pairing/size audit across identities, then preregister an identity-disjoint scan evaluation before opening scan geometry. Do not tune on RDF-11 or the previously opened external cohort.

## W109–W115 — HSRD pairing, registration, and metric-depth transfer

- **Completed on Colab L4:** W109 verified photo/LOD2 pairs for 100/100 HSRD poses. W110 found at least one Standing pose per identity and a license-field discrepancy (`Commercial` in pose metadata versus CC BY 4.0 on the dataset card). W111–W113 found locked/exact XMP and a coherent fixed projection on the HSR0040 pilot's five selected views. W114 found substantial depth bias and no consistent joint-view benefit on the excluded pilot identity. W115 then froze one Standing pose and five RGB-only views for each of nine other identities and evaluated independent-per-view, joint five-view, and identity-shuffled support.
- **W115 decision (authoritative Brown3 rerun):** all 45 XMPs specify Brown3 and zero trailing coefficients. Joint RMSE was higher on 8/9 subjects; mean paired delta +0.07884 m [95% CI +0.04292,+0.11584], and AbsRel delta +0.03473 [+0.01894,+0.05119]. Shuffled-support anchor results were inconclusive (n=7). Earlier zero-distortion figures are superseded. See [`W115_REPORT.md`](W115_REPORT.md) and [`W122_REPORT.md`](W122_REPORT.md).
- **W116 support finding:** 10/45 frozen views have zero raster support. In all ten, the mesh projects into the source frame but no vertices intersect the frozen crop. Support is only 2/5 views for HSR0102, 3/5 for HSR0112, and 1/5 for HSR0161. W115 per-identity scores use uneven supported-view counts; no view was replaced. This limits interpretation and is not a CGF 5,023-point result. See [`W116_REPORT.md`](W116_REPORT.md).
- **Next:** W117 evaluator-only forensic diagnosis of crop/mesh nonintersection distance and projection extent. Keep frozen crops and all W115 scores unchanged. Do not tune on this cohort or mix this endpoint into the CGF leaderboard.

## W117 — Frozen crop to projected-mesh distance

- **Completed on Colab L4 with Brown3:** the ten W116 zero-raster views had nearest projected mesh vertices a median 307.4 source-image px from the frozen crop (range 26.5–1,548.6 px). In 9/10 views, the full mesh bounding box overlapped the crop rectangle while no vertex or triangle raster entered it. Nearest vertices were inside the source frame in all ten. Earlier zero-distortion values are superseded. See [`W117_REPORT.md`](W117_REPORT.md).
- **Next:** W118 compare image-only MediaPipe head-box centers/extents with projected LOD2 head-vertex centers/extents in the original frame. Keep the W115 crops fixed and do not tune or replace views.

## W118 — RGB head box versus projected scan head region

- **Completed on Colab L4 with Brown3:** on the same 45 fixed crops, MediaPipe Pose detected a head box on 18/45; the projected top-six-percent mesh box existed in 40/45. Among 18 comparable views, median center distance was 508.4 source-image px and median box IoU 0.125. Detector coverage is too low for a cohort-wide alignment conclusion. No inputs changed and no score was adjusted. See [`W118_REPORT.md`](W118_REPORT.md).
- **Next:** W119 test a face-specific RGB-only detector on the exact same 45 frozen crops to diagnose whether W118's low coverage comes from using Pose on tight crops. Freeze detector support before opening scan geometry; no crops or W115 metrics may change.

## W119 — Face Landmarker on frozen RGB crops

- **Completed on Colab L4 with Brown3:** official Face Landmarker detected 26/45 crops, versus Pose's 18/45. Across the two, 16 were detected by both, 10 only by Face Landmarker, 2 only by Pose, and 17 by neither. On 26 scan-proxy pairs, median center distance was 584.1 px and median IoU 0.251. Alignment remains incomplete. See [`W119_REPORT.md`](W119_REPORT.md).
- **Next:** W120 run the same face-specific image-only detector on the original full-resolution JPEGs for the same 45 selected camera names, downscaled to the W107 1,600 px maximum dimension. This measures whether crop context causes detection loss. Freeze source-image boxes before accessing XMP or mesh; do not edit any W115 crop or score.

## W120 — Full-source face detector context check

- **Completed on Colab L4 with Brown3:** Face Landmarker detected 21/45 original images at 1,600 px max dimension, compared with 26/45 frozen crops. The same 21 were detected in both; five crop-only; none source-only; 19 neither. Every detected full-source face box intersected the frozen crop and its center was inside. On 21 scan-proxy pairs, median IoU was 0.284 and center distance 581.0 px. Photo archives were deleted after processing. See [`W120_REPORT.md`](W120_REPORT.md).
- **Next:** W121 audit mesh-axis and scan-head proxy assumptions using fixed XMP and the same RGB-only detections. Do not change W115 crops, rerun or reinterpret its scores, or enter these diagnostics into the CGF accuracy ranking.

## W121–W122 — Signed-axis proxy and camera distortion audit

- **W121:** RGB detector comparisons across six signed mesh axes were exploratory. Its scan projections used zero distortion and remain provisional until rerun with Brown3. Detector boxes and counts are unchanged by that correction.
- **W122 completed on Colab L4:** all 45 selected XMP sidecars specify Brown3; trailing coefficients are zero. Brown3 changed raster pixel counts in 33/45 views, with median per-view median vertex displacement 1.51 px and p95 847.15 px. Zero-raster count remained 10/45. Corrected W115 is the authoritative metric-depth report; corrected W116 confirms the same ten unsupported views, and corrected W117 reports 307.4 px median nearest-mesh distance and 9/10 full-mesh-bbox intersections. W118–W121 scan-proxy comparisons require Brown3 reruns. See [`W122_REPORT.md`](W122_REPORT.md).
- **W121 completed on Colab L4 with Brown3:** across 21 frozen source RGB detections, +Z remained closest among six signed mesh-axis tails (median center distance 581.0 px, median IoU 0.284); all other axis-tail median IoUs were zero. This is exploratory proxy evidence, not true-head ground truth. See [`W121_REPORT.md`](W121_REPORT.md).
- **Next:** develop a new capture-guidance hypothesis using development-only data and independent surface evaluation. Keep HSRD separate from the CGF 5,023-point metric and do not promote an HSRD-based adjustment.


## W139 - Staged fusion input-signal inventory

- **Completed on Colab L4:** the W124 fusion cache contains 232 RDF-232 rows and five per-view dictionaries per fusion arm. The W78 support artifact also contains cached metric summaries; W139 emitted only schema and field names, no metric values. No scan mesh values, fitting, feature selection, locked/external access, or production claim.
- **Decision:** top-level schema is insufficient to define a new input-only test. W140 inventories nested fields from W124 fusion inputs only. See [`W139_REPORT.md`](W139_REPORT.md).

## W140 - Nested five-view fusion input schema (preregistered)

- **Question:** which nested fields are actually present in the five per-view dictionaries consumed by W124 fusion arms, and are they consistently available across all 232 subjects?
- **Frozen audit:** schema and missingness only for `raw`, `local`, and W70-W74. No numeric values, mesh/support/metric/ratio/target/scan/identity values, fitting, scoring, or feature selection.
- **Boundary:** RDF-232 metadata audit on Colab L4. RDF-11 and external cohorts remain closed. Use the schema to preregister a later development experiment before evaluating metrics. See [`W140_PROTOCOL.md`](W140_PROTOCOL.md).


## W140 - Nested five-view fusion input schema

- **Completed on Colab L4:** all seven W124 arms contained five records for each of 232 RDF-232 subjects. Every record had `landmarks`, `width`, `height`, and `weight`; all fields were present in 1,160/1,160 views per arm. W124 supplies a fixed weight of 1.0, not measured confidence. No numeric values or metrics were inspected. See [`W140_REPORT.md`](W140_REPORT.md).
- **Decision:** test cross-view landmark consistency as a deterministic reliability signal; no explicit confidence, blur, or occlusion input exists in this cache.

## W141 - Input-derived cross-view landmark reliability weights (preregistered)

- **Hypothesis:** fixed weights from each view's normalized residual to the aligned four-view landmark consensus improve the exact surface and ratio gate over uniform weighting and a within-subject permuted-weight null.
- **Frozen method:** similarity-align the other four views using the existing eight upper-face anchors; compute median 2D landmark distance to their pointwise median, normalized by interocular pixel distance; use `exp(-r / median(r))`, mean-one normalize and clip to [0.5, 2.0]. Fixed permutation seed 2026141. No learned parameters or tuning.
- **Evaluation:** 232 RDF-232 subjects, exact 5,023-triangle scan RMS, whole/nose and both ratio APEs, 10,000 paired subject bootstrap, frozen topology guard, zero-flip and >=90% support gates.
- **Boundary:** development-only. RDF-11 and external cohorts stay closed. The strict gate and null comparison are unchanged. See [`W141_PROTOCOL.md`](W141_PROTOCOL.md).

- **Implementation note:** the first W141 scoring job normalized weights again after clipping, which violated the frozen [0.5, 2.0] bound (observed minimum 0.4272). That run is preserved as `agent2_w141_weight_clip_implementation_check_result.json` and is invalid for hypothesis interpretation. Corrected the runner to normalize then clip once; only the protocol-faithful rerun is confirmatory for W141.


## W141 - Input-derived cross-view landmark reliability weights

- **Completed on Colab L4; hypothesis rejected:** corrected weights ranged 0.5–1.8805. Weighted-minus-uniform scan RMS was +0.0318 mm [95% CI −0.0649,+0.1292]; `refRatio` APE regressed +0.3613 pp [+0.0694,+0.6790] and nose error regressed +0.0833 mm [+0.0143,+0.1505]. Weighted did not beat the permuted-weight null; all 696 meshes retained zero flips. No candidate promotion. See [`W141_REPORT.md`](W141_REPORT.md).
- **Implementation audit:** first scoring attempt renormalized after clipping and violated the frozen floor. It is explicitly excluded and preserved as a separate implementation-check JSON. The corrected rerun followed the protocol.

## W142 - Cross-view residual as per-view surface-error signal (preregistered)

- **Question:** does the frozen W141 normalized residual positively predict exact scan RMS for a mesh fused from that single RGB view, within each subject, and beat a fixed within-subject residual permutation?
- **Frozen evaluation:** 232 subjects × five views; exact 5,023-triangle scan RMS; within-subject-centered Spearman; 10,000 paired subject-block bootstrap; fixed permutation seed 2026142; topology guard and zero-flip report. No weights or model fitting.
- **Decision:** validate the proxy only if matched correlation and matched-minus-null CIs are both entirely above zero. Otherwise abandon this residual as an input-quality signal. RDF-11 and external cohorts remain closed. See [`W142_PROTOCOL.md`](W142_PROTOCOL.md).


## W142 - Cross-view residual as a per-view surface-error signal

- **Completed on Colab L4; residual penalty rejected:** within-subject-centered residual versus per-view exact scan RMS Spearman rho was −0.7064 [95% CI −0.7363,−0.6753]. The fixed permuted-residual null was +0.0663 [−0.0038,+0.1349]; matched-minus-null was −0.7727 [−0.8484,−0.6946]. All 1,160 guarded meshes retained zero flips. High residual marked lower-error single-view outputs, so it is not a reliability penalty. See [`W142_REPORT.md`](W142_REPORT.md).

## W143 - Upweighting cross-view-distinct landmark observations (preregistered)

- **Hypothesis:** if larger residual identifies a more informative distinct view, deterministic `exp(+r / median(r))` weights may improve fused surface accuracy. Normalize to mean one, clip once to [0.5,2.0], and compare with uniform and a within-subject permuted-weight null.
- **Evaluation:** 232 RDF-232 subjects; exact 5,023-triangle scan RMS, whole/nose and both ratio APEs; 10,000 paired subject bootstrap; zero retained flips.
- **Boundary:** fixed development test only. RDF-11 and external cohorts stay closed. See [`W143_PROTOCOL.md`](W143_PROTOCOL.md).


## W143 - Upweighting cross-view-distinct landmark observations

- **Completed on Colab L4; strict gate failed:** distinct-weighted minus raw scan RMS −0.1834 mm [95% CI −0.3192,−0.0524]; whole −0.1543 mm and nose −0.2188 mm; `refRatio` APE −0.2984 pp. `baryRef` APE +0.1332 pp [−0.1270,+0.3747] was inconclusive. Scan gain over the permuted-weight null was also inconclusive: −0.1220 mm [−0.2718,+0.0290]. Zero flips/696. See [`W143_REPORT.md`](W143_REPORT.md).

## W144 - Distinct-view weighting with frozen ratio-anchor transfer (preregistered)

- **Hypothesis:** W125's four-anchor post-fusion transfer can preserve W143's scan gain while preventing `baryRef` regression and resolving the permuted-null comparison.
- **Frozen method:** recompute W143 weights and null, copy only raw-fusion vertices [129,358,133,362] into weighted and null meshes, then use the same topology guard.
- **Evaluation:** compare to raw, W143 unanchored weighted, and anchored permuted null; exact 5,023-triangle scan RMS, whole/nose and both ratio APEs; 10,000 paired subject bootstrap; zero flips.
- **Boundary:** RDF-232 development only; RDF-11 and external cohorts stay closed. See [`W144_PROTOCOL.md`](W144_PROTOCOL.md).

- **Completed on Colab L4; strict gate failed:** anchored-weighted minus raw scan RMS −0.1874 mm [95% CI −0.3239,−0.0557], whole −0.1784 mm, nose −0.2181 mm; `refRatio` +0.0250 pp [−0.2472,+0.2836] and `baryRef` +0.1057 pp [−0.1240,+0.3231]. Anchor transfer versus W143 unanchored improved scan by only −0.0040 mm and regressed `refRatio` by +0.3234 pp [+0.0929,+0.5482]. Versus anchored permutation null, scan −0.1233 mm [−0.2753,+0.0288], inconclusive. Zero flips/1,160. Do not promote. See [`W144_REPORT.md`](W144_REPORT.md).

## W145 - Ten-null sensitivity check for distinct-view weights (preregistered)

- **Hypothesis:** W143's unchanged input-derived weights beat uniform fusion and the subject-wise mean of ten deterministic within-subject permutation nulls on exact scan RMS while satisfying its unchanged regional, ratio, and topology gates.
- **Frozen method:** exact W143 `exp(+r / median(r))`, mean-one normalization, one `[0.5,2.0]` clip; ten distinct nonidentity permutations with fixed seeds 20261451–20261460. No ratio-anchor transfer or outcome-dependent seed selection.
- **Evaluation:** 232 RDF-232 subjects, five views, exact 5,023-triangle scan RMS, whole/nose, both ratio APEs, 10,000 paired subject bootstrap, and zero-flip guard. Report each null and the subject-wise mean-null contrast.
- **Boundary:** development-only. RDF-11 and external cohorts stay closed. L4 only. See [`W145_PROTOCOL.md`](W145_PROTOCOL.md).

- **Completed on Colab L4; strict gate failed on inconclusive `baryRef` non-regression:** weighted-minus-raw scan RMS −0.18344 mm [95% CI −0.32011,−0.05107], whole −0.15433 mm, nose −0.21876 mm, and `refRatio` −0.29844 pp [−0.59599,−0.01558]. Against the per-subject mean of ten nulls, scan was −0.12783 mm [−0.25863,−0.00023], narrowly below zero; only 3/10 individual null scan CIs excluded zero. `baryRef` versus raw was +0.13322 pp [−0.13084,+0.37442], crossing zero. Zero flips/2,784. Keep research-only. See [`W145_REPORT.md`](W145_REPORT.md).

## W146 - Fresh-seed null sensitivity (preregistered)

- **Question:** does the fixed W143 weighted candidate beat a fresh block of 20 deterministic permutation nulls, or was W145's barely significant mean-null scan contrast seed-sensitive?
- **Frozen method:** unchanged W143 weights and fusion; 20 distinct within-subject nonidentity permutations with seeds 20261461–20261480. No anchor transfer, candidate change, seed selection, or gate relaxation.
- **Evaluation:** 232 RDF-232 subjects, five views, exact scan surface, whole/nose, both ratio APEs, 10,000 paired subject bootstrap, and zero-flip guard. Report mean-null and each seed contrast.
- **Boundary:** development-only; RDF-11 and all external cohorts closed; L4 only. See [`W146_PROTOCOL.md`](W146_PROTOCOL.md).

- **Completed on Colab L4; strict gate failed on inconclusive `baryRef` non-regression:** weighted-minus-raw scan RMS −0.18344 mm [95% CI −0.32011,−0.05107], `refRatio` −0.29844 pp [−0.59599,−0.01558], and `baryRef` +0.13322 pp [−0.13084,+0.37442]. Against a fresh subject-wise mean of 20 nulls, scan −0.12685 mm [−0.24926,−0.00629], `refRatio` −0.27171 pp [−0.52616,−0.01651], `baryRef` +0.04413 pp [−0.16719,+0.25740]. Eight of 20 individual null scan CIs excluded zero. Zero flips/5,104. Scan signal replicated; do not promote because the strict `baryRef` gate remains unresolved. See [`W146_REPORT.md`](W146_REPORT.md).

## W147 - Ratio-component attribution for distinct-view fusion (preregistered)

- **Question:** does the unresolved `baryRef` change come primarily from numerator edge 129–358 or denominator edge 133–362, and is either movement associated with the scan gain?
- **Frozen comparison:** W143 weighted candidate versus raw, after the unchanged W125/B0 topology guard. No arm edits or subject selection.
- **Evaluation:** exact scan RMS, both ratio APEs, signed log-ratio residual, numerator/denominator lengths and relative errors; 10,000 paired subject bootstrap and subject-level scan/ratio-change association CI.
- **Boundary:** diagnostic only; RDF-11 and external cohorts closed; L4 only. See [`W147_PROTOCOL.md`](W147_PROTOCOL.md).

- **Completed on Colab L4; diagnostic only:** weighted-minus-raw scan RMS −0.18344 mm [95% CI −0.32074,−0.05036]; numerator edge 129–358 +0.03646 mm [−0.06809,+0.13552]; denominator edge 133–362 +0.32737 mm [+0.26263,+0.39216]. Mean denominator relative error moved from −2.864% to −2.006%. Signed log-ratio residual improved −0.00773 [−0.01050,−0.00514], but absolute `baryRef` APE remained inconclusive at +0.13322 pp [−0.13076,+0.37211]. Scan-gain vs `baryRef`-change Spearman ρ +0.0607 [−0.0828,+0.2001]. Zero flips/464. See [`W147_REPORT.md`](W147_REPORT.md).

## W148 - Signed-ratio-error direction diagnostic (preregistered)

- **Question:** does the fixed weighting move barycentric ratio errors in different directions for subjects whose raw ratio is above versus below the target-derived ratio?
- **Frozen groups:** sign of raw `log(rawRatio / targetBaryRatio)`; no threshold fitting or subgroup selection.
- **Evaluation:** paired weighted-minus-raw signed log residual, absolute `baryRef` APE, exact scan RMS and whole/nose within each group; 10,000 paired bootstrap and between-group interaction CI.
- **Boundary:** diagnostic only; no subgroup candidate or production claim; RDF-11/external remain closed; L4 only. See [`W148_PROTOCOL.md`](W148_PROTOCOL.md).

- **Completed on Colab L4; sign-dependent diagnostic:** for 152 raw-overestimate subjects, weighted-minus-raw `baryRef` APE was −0.338 pp [95% CI −0.696,−0.031], scan RMS −0.074 mm [−0.225,+0.083]. For 80 raw-underestimate subjects, `baryRef` APE was +1.029 pp [+0.731,+1.334] while scan RMS improved −0.391 mm [−0.655,−0.150]. Between-group APE-change difference was −1.368 pp [−1.821,−0.940]. Zero flips/464. This target-defined grouping is diagnostic only. See [`W148_REPORT.md`](W148_REPORT.md).

## W149 - Input-only prediction of ratio-error direction (preregistered)

- **Question:** can a fixed low-dimensional classifier predict raw ratio over/underestimation from only five-view RGB-landmark and raw-fusion features?
- **Frozen model:** one `StandardScaler + LogisticRegression(C=1, class_weight='balanced')`, five-fold subject-disjoint OOF, fixed seed 2026149; feature set and null procedure are in `W149_PROTOCOL.md`.
- **Evaluation:** OOF AUC, balanced accuracy, Brier, log loss, 10,000 subject-bootstrap CIs and 999 cross-validation label permutations. No tuning or candidate correction.
- **Boundary:** RDF-232 diagnostic only; locked/external cohorts closed; L4 only. See [`W149_PROTOCOL.md`](W149_PROTOCOL.md).

- **Completed on Colab L4; moderate above-chance sign prediction:** guarded-label five-fold subject-disjoint OOF AUC 0.6219 [95% bootstrap CI 0.5418,0.7027], balanced accuracy 0.6095 [0.5437,0.6744], Brier 0.2432, log loss 0.6864. The 999-permutation AUC null mean was 0.5004 (95% range 0.3773–0.6009), p=0.008. Counts 152/80; raw label guard had zero flips. The first unguarded-label run is preserved as a non-confirmatory implementation audit. No correction selected. See [`W149_REPORT.md`](W149_REPORT.md).

## W150 - Frozen OOF routing between raw and distinct-weighted fusion (preregistered)

- **Hypothesis:** W149's frozen OOF probability routing rule (`p(overestimate) >= 0.5` selects W143 weighted; otherwise raw) may reduce the W148 ratio tradeoff while preserving exact scan gain.
- **Frozen method:** exact W149 features/model/folds and raw/weighted fusion arms, one fixed 0.5 threshold; no tuning or target-based inference-time routing.
- **Evaluation:** all 232 RDF-232 subjects; raw, weighted, and routed meshes under identical topology guard; exact scan surface, whole/nose, both ratio APEs, 10,000 paired bootstrap; unchanged strict gates.
- **Boundary:** internal development OOF only; no locked/external cohort or production change. See [`W150_PROTOCOL.md`](W150_PROTOCOL.md).

- **Completed on Colab L4; strict gate failed on both ratio CIs:** the fixed 0.5 OOF route selected weighted for 129/232 subjects. Routed-minus-raw scan RMS −0.08088 mm [95% CI −0.14508,−0.02006], whole −0.06290 mm and nose −0.10626 mm; `refRatio` −0.06692 pp [−0.22850,+0.09645] and `baryRef` +0.04257 pp [−0.10060,+0.19331]. Zero flips/696. The route gave up some whole/nose gains versus full weighting. No promotion. See [`W150_REPORT.md`](W150_REPORT.md).

## W151 - Fixed OOF routing threshold sensitivity (preregistered)

- **Question:** how do three predeclared classifier probability thresholds affect route coverage and the scan/ratio tradeoff?
- **Frozen thresholds:** 0.50, 0.65, and 0.80 on the same W149 OOF probabilities; no threshold selection after results.
- **Evaluation:** raw, full weighted, and each route under identical topology guard; exact scan surface, whole/nose, both ratio APEs, 10,000 paired bootstraps, all arms reported.
- **Boundary:** exploratory RDF-232 OOF only; no threshold promotion or external cohort access. See [`W151_PROTOCOL.md`](W151_PROTOCOL.md).

- **Completed on Colab L4; routing branch closed without promotion:** threshold 0.50 routed 129/232 weighted and retained scan gain −0.08088 mm [95% CI −0.14508,−0.02006], but both ratio CIs crossed zero. Threshold 0.65 routed 41/232 and had scan −0.02968 mm [−0.06823,+0.00115] and both ratio CIs crossing zero. Threshold 0.80 routed nobody to weighted, giving no scan gain. Zero flips/1,160. No threshold selected. See [`W151_REPORT.md`](W151_REPORT.md).

## W152 - Public data and raw RGB readiness audit (completed)

- **Question:** do newly surfaced public head datasets or the current Colab workspace support a bounded new RGB/geometry experiment?
- **Frozen scope:** Hugging Face metadata only for TopoRig, HSRD-100, RealDenseFace-Ava256, and Multi4D; count image files in three named Colab workspace roots. No payloads or weights downloaded.
- **Result:** initial loose-file-only scan was incomplete. Archive-aware correction completed on Colab L4 in 4.281 s: 13 TARs (1,069,783,040 compressed bytes) contained 37,270 RGB image members (1,041,073,149 declared bytes); no payload was extracted. TopoRig was ungated but tagged `license: other`; HSRD-100 was ungated CC BY 4.0; RealDenseFace-Ava256 was ungated CC BY-NC 4.0; Multi4D returned 401. No new bulk acquisition was needed. Earlier HSRD W106–W123 evidence remains valid for its stated scope.
- **Boundary:** metadata/readiness only; no accuracy result, no cohort opened, no model change. See [`W152_REPORT.md`](W152_REPORT.md), [`W152_PROTOCOL.md`](W152_PROTOCOL.md), and [`OBJECTIVE_REQUIREMENTS_AUDIT_W152.md`](OBJECTIVE_REQUIREMENTS_AUDIT_W152.md).

## W153 - Greedy submodular yaw coverage (preregistered)

- **Hypothesis:** a five-view greedy facility-location selector over image-only yaw estimates, with fixed 20-degree Laplace-kernel similarity, reduces the five-view camera-azimuth blind sector versus fixed W92 yaw quantiles.
- **Frozen objective:** `F(S) = sum_i max_{j in S} exp(-abs(yaw_i-yaw_j)/20 degrees)`, greedily maximize marginal gain to five distinct RGB images; ties by RGB SHA-256.
- **Evaluation:** 13 RealDenseFace-Ava256 validation subjects; W92 quantile, W123 sequential yaw-gap, and ten fixed-seed random controls. Calibration/registered pose are joined only after choices freeze. Primary is subject-mean facility-minus-W92 five-view max circular azimuth gap, 10,000 subject-cluster bootstrap CIs. At least 90% of 777 frames need five detected views.
- **Boundary:** synchronized fixed-camera coverage only, not hand-held capture or reconstruction accuracy; no production promotion. Existing staged TARs only; no download. See [`W153_PROTOCOL.md`](W153_PROTOCOL.md).

- **Pre-W144 paper/data scout (2026-12-29):** MOCHI (arXiv:2605.01450) is face-specific but calibrated-multiview; MUSt3R (arXiv:2503.01661) is uncalibrated but general-scene; FaceSnap/Multi4D (arXiv:2608.31033) is personalized/calibrated and its 6 identities derive from Multiface; RealDenseFace-Ava256 uses fitted FLAME registrations rather than independent physical scan truth. Multi4D is ~44 GB under a research-only copyleft license and was not downloaded. No source changes W144's RDF-232 scope. Full notes and links: [`LITERATURE_SCOUT_W144_2026-12-29.md`](LITERATURE_SCOUT_W144_2026-12-29.md).

## W154 - Geometry-linked frozen quality-weighted selector (preregistered)

- **Hypothesis:** the W153 image-only quality-weighted yaw facility selector lowers exact 5,023-vertex scan RMS versus W70 uniform five-slot selection on RDF-232 synthetic fixed-photo development trajectories.
- **Falsification:** same-yaw candidate set with within-subject shuffled W153 quality weights must also be beaten; otherwise the image-quality weighting claim fails.
- **Frozen method:** `exp(-abs(yaw_i-yaw_j)/20 degrees)`, log-Laplacian ROI quality mapped by within-subject 5th–95th percentiles to `[0.5,1.0]`, deterministic RGB SHA-256 ties; no scan or target input to selection.
- **Gates:** 10,000 paired subject bootstrap; scan CI below zero against uniform and shuffled-quality null; whole/nose noninferiority +0.05 mm; separate `refRatio`/`baryRef`; zero flips; at least 90% of 6,960 possible slots detected. Dev-only; no locked/external cohort access. Protocol: [`W154_PROTOCOL.md`](W154_PROTOCOL.md).

## W154 - Result (completed; strict gate failed)

- Facility-minus-uniform exact scan RMS was -0.1539 mm [95% CI -0.3615,+0.0500]; the interval crossed zero. Facility-minus-shuffled-quality was -0.0428 mm [-0.1578,+0.0669], also inconclusive. Whole/nose noninferiority gates failed, both ratio CIs crossed zero, candidate support was 99.15%, and all 1,160 meshes retained zero flips.
- Follow-up source audit found uniform selected a mean 3.02 distinct original photos (0/232 subjects had five), while facility and shuffled-quality had five for 230/232 and 229/232 subjects. Uniform comparison is source-diversity-confounded; the clean quality-weight contrast did not show a gain. No promotion. See [`W154_REPORT.md`](W154_REPORT.md).

## W155 - DAViD normal-teacher inference feasibility (passed; no accuracy claim)

- Official Microsoft DAViD Base was checksum-verified and ran one RGB image on the Colab L4 with ONNX Runtime GPU 1.30.0. The 449,232,211-byte model stayed on Colab ephemeral storage. One finite `(1,3,512,512)` result and 1.280 s first-call latency establish runtime feasibility only. See [`W155_REPORT.md`](W155_REPORT.md).

## W156 - Five-view landmark-pose DAViD normal consistency (failed under explicit axis assumption)

- 232 RDF-232 development identities, each with five detected distinct source photos and 468 valid landmark samples per view. Normalized landmarks were passed to the Face Studio fusion API. No scan targets or locked/external cohorts were opened.
- Raw disagreement was 40.448°, pose-canonicalized 68.327°, and shuffled-rotation 59.171°. Canonicalized-minus-shuffled was +9.155° [95% CI +8.512,+9.790]; canonicalized-minus-raw was +27.879° [+27.309,+28.443], using 10,000 paired subject bootstraps. Gate failed. See [`W156_REPORT.md`](W156_REPORT.md).
- DAViD's output axis convention was not documented. The tested `diag(1,-1,-1)` conversion was an assumption, so this result is conditional and says nothing about normal accuracy. Do not tune alternate axes on the same RDF-232 cohort.

## W157 - Official DAViD output-axis contract audit (failed)

- Official Microsoft model-card and runtime source specify tensor format and preserve/normalize output channels but do not state axis signs, handedness, or front-facing convention. No unique Face Studio mapping can be derived from those sources. DAViD scan scoring is blocked until an independent contract exists. See [`W157_REPORT.md`](W157_REPORT.md) and [`W157_PROTOCOL.md`](W157_PROTOCOL.md).


## W158 - Pixel3DMM canonical-frame normal teacher feasibility (preregistered)

- Pixel3DMM is face-specific; the official README states normal predictions use the FLAME coordinate frame. Its code and weights are CC BY-NC 4.0, suitable for this research-only campaign. The author-hosted normal checkpoint is about 1.47 GB; the separate UV model is not needed.
- Colab L4 had 188.5 GiB free. The author checkpoint passed its frozen 1,469,022,184-byte and SHA-256 checks and produced a finite `(1,1,3,512,512)` tensor in 0.408 s on L4. A PyTorch weights-only loading failure was fixed with an explicit trusted-source loader flag; no inference occurred on the failed attempt. The runtime smoke used square-resized RGB and an all-foreground mask, not official face-crop/parser preprocessing. No accuracy claim. See [`W158_REPORT.md`](W158_REPORT.md).
- Sapiens2 is excluded because its license prohibits biometric processing; DSINE's camera-intrinsics dependence is a lower fit to the no-calibration contract.


## W159 - Pixel3DMM five-view FLAME-frame consistency (completed; consistency gate passed)

- Reuse W156 image-only yaw-quantile photo selection; crop each image from the 468-point box with frozen 1.8 expansion and replicated borders; predict per-view Pixel3DMM normals without Face Studio pose rotation. This is explicitly a Face Studio crop adaptation, not official MICA/parser preprocessing.
- Primary paired 10k-bootstrap contrast is matched landmark correspondence versus an independent per-view landmark-index shuffle. Secondary contrasts use W156 raw and assumed-canonical DAViD scores on the same photos. Require ≥90% complete five-view support and direction dispersion. No scans or production claim. See [`W159_PROTOCOL.md`](W159_PROTOCOL.md).
- **Completed on L4; consistency gate passed:** all 232 subjects had five exact W156-selected photos and 468 valid normal samples per view. Matched-minus-shuffle disagreement was −25.911° [95% CI −26.408,−25.417]; matched-minus-W156 raw was −12.007° [−12.475,−11.540]; matched-minus-W156 assumed-canonical was −39.886° [−40.635,−39.132]. Mean within-view RMS dispersion was 41.630°. This establishes consistency only under a nonofficial crop adaptation, not normal or scan accuracy. No scan targets, locked/external cohorts, or production files were used. See [`W159_REPORT.md`](W159_REPORT.md).

## W160 - UVFaceFusion five-view compatibility (asset audit complete; inference gate pending)

- Pinned the official UVFaceFusion repository revision and verified its variable-view input path. The fixed first-ten W156-selected RDF-232 pilot subjects each have five distinct source photos. No scan metric was computed.
- Retrieved the official author-hosted `fusion_net.pth` on Colab only: 1,430,579,542 bytes; SHA-256 `8ee865aa105045a30164edca9cf4edd1f1c973659b45de68ccbe9f037ca4288d`. Its separate checkpoint license was not found. Do not claim that the repo GPL-3.0 file covers the checkpoint.
- **Completed on L4; compatibility gate passed:** all 10 prespecified subjects completed with exactly five views, finite coordinates, valid triangle indices, and common 6,986-vertex/13,632-triangle topology. Peak observed GPU memory was 10,810 MiB; pilot runtime was 280.35 seconds. No scan metric was computed. The fusion checkpoint has no separate license text located; restrict this work to noncommercial research. See [`W160_PROTOCOL.md`](W160_PROTOCOL.md) and [`W160_REPORT.md`](W160_REPORT.md).

## W161 - UVFaceFusion full RDF-232 development surface diagnostic (preregistered)

- W160 passed technical feasibility. Evaluate the frozen five-view pipeline on all 232 development subjects and measure registered dense surface discrepancy only after inference completes. Use one-start RMS-radius normalization plus 30-iteration trimmed rigid ICP, then symmetric point-to-triangle distances and 10,000-resample subject bootstrap CIs. No locked/external cohorts, tuning, or model comparison. See [`W161_PROTOCOL.md`](W161_PROTOCOL.md).
