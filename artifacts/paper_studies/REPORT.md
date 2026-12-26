# Face Studio CGF-Net paper studies

## Scope and evidence

This report joins the saved subject-disjoint CGF-Net v3 results with the new five-view Shapley, dense-scan, and active-capture analyses. All research numbers below are conditional on the cohorts and protocols named here.

## CGF-Net v3 reconstruction

Five-fold subject-disjoint RealDenseFace evaluation (n=232) reports whole-face RMSE **5.913 mm**, nose RMSE **2.281 mm**, direct reference-ratio MAPE **10.070%**, mapped-target ratio MAPE **4.685%**, tip-projection slope **0.421**, and alar-width slope **0.670**. The locked validation set (n=11) reports whole-face RMSE **6.126 mm**, nose RMSE **2.071 mm**, and 0 topology flips. This is internal benchmark evidence, not a real-phone clinical accuracy claim.

![Whole-face and nose RMSE comparison](rmse_comparison.svg)

![Nasal tip and alar width calibration slopes](calibration_slopes.svg)

The aggregate method-slope figure above summarizes the existing five-fold Full-model results. This subject scatter uses the saved 232 out-of-fold **Stage 1** five-view predictions; slopes are predicted versus scan with 10,000-resample subject bootstrap intervals. It is a separate estimator and should not be conflated with the Full-model aggregate slopes.

![Out-of-fold Stage 1 predicted versus scan calibration](calibration_scatter_oof_stage1.svg)

Nasal-tip projection slope: **0.467** [0.380, 0.561]. Alar-width slope: **0.611** [0.573, 0.648].

The separate v5 subject-level calibration figure includes both fold-held-out Stage1 and Full prediction exports:

![CGF-Net v5 Stage1 and Full OOF calibration scatter](v5_calibration_scatter_oof.svg)

For v5 Stage1, tip and alar slopes are **0.464** [0.378, 0.559] and **0.614** [0.576, 0.651]. For v5 Full they are **0.405** [0.343, 0.474] and **0.656** [0.616, 0.698].

On the same saved 232 OOF Stage 1 predictions, direct scan reference-ratio MAPE is **11.24%** and mapped-target ratio MAPE is **5.05%**. Their paired difference is **6.20 percentage points** (95% subject-bootstrap CI **[5.47, 6.93]**). This isolates target-definition sensitivity on identical predictions. It does not assign the difference to chordal inset or establish the direct-scan versus detached-baryRef gap.

## CGF-Net v5 aggregate results

| Model | OOF whole RMSE | OOF nose RMSE | OOF ref MAPE | OOF bary MAPE | Locked whole RMSE | Locked nose RMSE |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 10.546 | 4.413 | 12.12% | nan% | nan | nan |
| CGF-v5-Stage1 | 8.934 | 4.176 | 11.09% | 11.02% | 9.127 | 4.234 |
| CGF-v5-E3-Control | 5.729 | 2.279 | 9.99% | 9.49% | 5.933 | 1.921 |
| CGF-v5-Full | 5.557 | 2.158 | 10.03% | 9.48% | 5.947 | 2.023 |


![CGF-Net v5 OOF calibration slopes](v5_calibration_slopes.svg)

The checkpoint summary is aggregate-only (peak reported VRAM 291.8 MiB), but strict fold-held-out v5/v5.1 prediction exports and exact continuous-surface scans are now evaluated separately below. The v5 corruption stress figure still uses aggregate scores and has no subject-paired intervals.

The frozen v5 checkpoints were separately replayed on the **11 available locked subjects** and scored against the continuous registered scan triangles. Mean pre-ICP distance is **5.718 mm** for B0, **5.205 mm** for Stage 1, **2.585 mm** for E3-Control, and **2.628 mm** for Full. Full minus B0 is **-3.090 mm** (paired 95% CI **[-3.552, -2.665]**). Full minus E3-Control is **0.043 mm** (CI **[-0.117, 0.160]**). These are locked-set results.

## Strict OOF continuous-scan surface results

Each method is measured against the registered continuous surface with 10,000 subject-bootstrap resamples. The evaluator uses exact point-to-triangle distances for all 468 output points before and after rigid upper-face ICP. All model OOF exports are strictly fold-held-out. CGF-v3 Full has pre-ICP mean **2.593 mm** [2.492, 2.699] and post-ICP mean **2.691 mm** [2.573, 2.814]. Paired with B0, its mean delta is **-3.222 mm** [-3.317, -3.128] pre-ICP and **-2.674 mm** [-2.944, -2.408] post-ICP.

| Method | Pre-ICP mean mm [95% subject CI] | Post-ICP mean mm [95% subject CI] |
|---|---:|---:|
| B0 | 5.815 [5.686, 5.945] | 5.365 [5.154, 5.579] |
| CGF-v3 Full | 2.593 [2.492, 2.699] | 2.691 [2.573, 2.814] |
| CGF-v5 Stage 1 | 5.194 [5.051, 5.340] | 5.801 [5.576, 6.026] |
| CGF-v5 E3-Control | 2.495 [2.395, 2.600] | 2.710 [2.585, 2.839] |
| CGF-v5 Full | 2.427 [2.330, 2.527] | 2.689 [2.560, 2.822] |
| CGF-v5.1 Stage 1 | 5.214 [5.071, 5.359] | 5.785 [5.563, 6.009] |
| CGF-v5.1 E3-Control | 2.514 [2.412, 2.622] | 2.722 [2.595, 2.851] |
| CGF-v5.1 Full | 2.452 [2.354, 2.554] | 2.705 [2.576, 2.836] |

Paired 10,000-resample subject bootstrap contrasts use identical held-out subjects; negative deltas indicate lower distance for the candidate.

| Paired contrast, candidate minus comparator | Pre-ICP delta mm [95% CI] | Post-ICP delta mm [95% CI] |
|---|---:|---:|
| CGF-v3-Full minus B0 | -3.222 [-3.317, -3.128] | -2.674 [-2.944, -2.408] |
| CGF-v5-Full minus B0 | -3.388 [-3.486, -3.292] | -2.676 [-2.950, -2.399] |
| CGF-v5-Full minus CGF-v5-E3-Control | -0.067 [-0.125, -0.009] | -0.021 [-0.101, 0.061] |

For CGF-v5.1 Full, direct scan reference-ratio MAPE is **9.971%** and mapped-468 target MAPE is **4.591%** on the same 232 OOF predictions. Their paired difference is **5.380 pp** (95% CI **[4.593, 6.171]**). The 11 locked subjects give **12.303%** versus **5.978%**, gap **6.325 pp**. These are target-definition comparisons on identical predictions; they do not prove chordal inset is the sole physical cause.
Post-ICP paired deltas are **-2.384 mm** versus B0 (95% CI **[-3.573, -1.075]**) and **0.100 mm** versus E3-Control (CI **[-0.203, 0.485]**).

![CGF-Net v5 aggregate corruption stress](v5_corruption_aggregate.svg)

## Coalition Shapley attribution

All 31 non-empty subsets of five cached views were evaluated for each subject and region in a visibility-weighted averaging proxy game. Full-context leave-one-out versus proxy Shapley Spearman is **0.143** on OOF training subjects and **0.170** on the locked set. It does not support a claim that LOO preserves more than 90% of Shapley rank structure. These are exact Shapley values for the proxy coalition values, not for `fuseShape`.

The frozen v3 Full and E3 checkpoints were also evaluated on all 31 subsets of the 11 locked-validation cases. Their utility encoders and Stage 1 fusion were rerun for each subset. Learned utility versus exact subset Shapley rank agreement is Spearman **0.122** for Full and **0.212** for E3. Subset baselines use the mean selected-view mesh, and Stage 2 is omitted because it was trained with five-view parallax features. These are Stage 1 locked-set results.

The fold-isolated Stage 1 study trains CGF and E3 on four subject folds and evaluates all 31 coalitions on the fifth, covering **232** unique identities. The coalition input mesh is the mean of cached selected-view meshes; this is a subset-mean proxy and is not production `fuseShape`. Maximum Shapley additivity error is **3.55e-15 mm** for CGF. LOO versus exact Shapley for this proxy game is Spearman **0.240**, Pearson **0.428**, pairwise accuracy **58.8%**. E3 gives Spearman **0.260** and pairwise accuracy **59.1%**. This does not support the requested >90% rank-structure claim. Learned utility versus this proxy Shapley is Spearman **-0.070** for CGF and **0.101** for E3. The comparison is 31 coalition evaluations versus five LOO evaluations per subject (6.2x fewer subset evaluations for LOO).

The rank intervals below resample subjects as paired observations and recompute the 40 view-region mean scores before ranking (10,000 replicates for each cohort):

| Comparison | Spearman [subject-bootstrap 95% CI] | Pearson | Sign accuracy | Pairwise accuracy |
|---|---:|---:|---:|---:|
| CGF Stage 1 LOO vs subset-mean proxy Shapley, OOF n=232 | 0.240 [0.125, 0.411] | 0.428 | 77.5% | 58.8% |
| E3 Stage 1 LOO vs subset-mean proxy Shapley, OOF n=232 | 0.260 [0.144, 0.406] | 0.505 | 82.5% | 59.1% |
| CGF Stage 1 learned utility vs subset-mean proxy Shapley, OOF n=232 | -0.070 [-0.173, 0.054] | -0.174 | 57.5% | 47.7% |
| E3 Stage 1 learned utility vs subset-mean proxy Shapley, OOF n=232 | 0.101 [-0.031, 0.178] | 0.144 | 15.0% | 52.8% |
| Full checkpoint LOO vs subset-mean proxy Shapley, locked n=11 | 0.051 [-0.603, 0.176] | 0.073 | 30.0% | 49.5% |
| E3 checkpoint LOO vs subset-mean proxy Shapley, locked n=11 | -0.066 [-0.683, 0.062] | 0.000 | 35.0% | 46.1% |


### Same-operator exact `fuseShape` coalition replay

To isolate the subset-mean and operator confounds, all 31 nonempty coalitions were replayed through production `src/reconstruct/fusion.ts::fuseShape` for 232 OOF subjects plus 11 locked subjects. Full-context leave-one-out meshes also rerun `fuseShape` after dropping each view. The empty coalition uses the canonical template. OOF utility prediction is fold-held-out; the locked utility predictor is fit only on the 232 training subjects.

For exact B0, OOF LOO versus full 31-subset Shapley is Spearman **0.755** [0.712, 0.801], Pearson **0.883**, sign accuracy **92.5%**, and pairwise accuracy **78.1%**. Fold-trained Ridge `u_hat` versus exact Shapley is Spearman **0.721** [0.686, 0.769]. Stereo-valid truncated Shapley (added coalition sizes 3, 4, 5) versus full exact Shapley is Spearman **0.913** [0.897, 0.938].

The exact B0 Ridge predictor's sign agreement is **90.0%**, equivalent to **10.0%** view-region sign flips. v5 Stage1 `U_aniso` sign agreement is **85.0%**, or **15.0%** sign flips. These are exact Shapley versus utility-head sign disagreements, not a causal isolation of backbone versus operator.

For newly trained, fold-isolated CGF-v5 Stage1 with exact `fuseShape` baselines and exact leave-one-out contexts, OOF LOO versus full Shapley is Spearman **0.716** [0.652, 0.761], Pearson **0.859**, sign accuracy **95.0%**, and pairwise accuracy **76.9%**. Bilevel `U_aniso` versus exact Shapley is Spearman **0.224** [0.145, 0.340]. This exact-input fold study reports zero topology flips and peak GPU allocation **275.2 MiB**. It is a research fold model retrained with exact inputs, not the saved Agent 1 checkpoint.

### Frozen Agent 1 v5 Stage1 on exact locked coalitions

The saved Agent 1 checkpoint was also evaluated on the 11 locked subjects using all 31 exact production `fuseShape` coalitions and exact leave-one-out meshes. It is not scored on OOF identities because the saved checkpoint was trained on them. Frozen checkpoint LOO versus exact Shapley is Spearman **0.550** [0.376, 0.664], Pearson **0.527**, sign accuracy **85.0%**, and pairwise accuracy **68.4%**. Frozen `U_aniso` versus exact Shapley is Spearman **0.073** [-0.140, 0.271]. Stereo-valid truncated versus full exact Shapley is Spearman **0.805** [0.637, 0.824]. It had zero topology flips, additivity residual at numerical precision, and peak CUDA memory **20.1 MiB**.

Cardinality-stratified marginal rank correlations against full Shapley were computed from the saved OOF coalition values. For CGF, Spearman is 0.637, 0.086, 0.085, and 0.186 for marginal coalition sizes 1–4, respectively. Stereo-valid truncated Shapley using added-view coalition sizes 3–5 has Spearman 0.152 with subject-bootstrap 95% CI [0.045, 0.312]. The corresponding E3 truncated Spearman is 0.156.

![Cardinality-stratified Shapley rank agreement](shapley_cardinality.svg)

![Exact out-of-fold Shapley by yaw and pitch](shapley_yaw_pitch.svg)

![Learned out-of-fold utility by yaw and pitch](learned_utility_yaw_pitch.svg)

![Regional Shapley heatmap](shapley_heatmap.svg)

This figure is a five-view by eight-region attribution heatmap. The staged cache has no yaw/pitch-resolved utility values, so it does not satisfy the requested yaw-pitch heatmap diagnostic.

## Dense registered scan surface

The historical `dense_scan_surface.json` covers **11** locked subjects. Mean point-to-triangle distance is **5.686 mm** before ICP and **5.316 mm** after rigid upper-face ICP; peak CUDA allocation was **30.1 MiB**. The current full-cohort model results and matched-subject contrasts are in Table 1 and `dense_scan_all_model_paired_comparisons.json`; they cover B0, v3 Full, v5 Full/E3-Control, and v5.1 Full/E3-Control on OOF n=232 and locked n=11. The point-to-triangle algorithm searches all registered FLAME triangles after four-anchor similarity initialization.

Paired whole-face dense-surface deltas (candidate minus comparator; negative is lower error):

\begin{tabular}{llrr}\toprule
Split & Paired contrast & Pre-ICP delta [95\% CI] mm & Post-ICP delta [95\% CI] mm \\ \midrule
oof & CGF-v3 Full - B0 & -3.222 [-3.318,-3.130] & -2.674 [-2.936,-2.415] \\
oof & CGF-v5 Full - B0 & -3.388 [-3.487,-3.290] & -2.676 [-2.949,-2.396] \\
oof & CGF-v5 Full - CGF-v5 E3-Control & -0.067 [-0.125,-0.010] & -0.021 [-0.101,0.062] \\
oof & CGF-v5.1 Full - B0 & -3.363 [-3.462,-3.266] & -2.660 [-2.930,-2.396] \\
oof & CGF-v5.1 Full - CGF-v5.1 E3-Control & -0.062 [-0.122,0.000] & -0.017 [-0.092,0.063] \\
locked & CGF-v3 Full - B0 & -3.049 [-3.410,-2.692] & -2.901 [-3.991,-1.688] \\
locked & CGF-v5 Full - B0 & -3.090 [-3.537,-2.664] & -2.384 [-3.564,-1.086] \\
locked & CGF-v5 Full - CGF-v5 E3-Control & 0.043 [-0.118,0.164] & 0.100 [-0.208,0.489] \\
locked & CGF-v5.1 Full - B0 & -3.073 [-3.519,-2.635] & -2.261 [-3.533,-0.884] \\
locked & CGF-v5.1 Full - CGF-v5.1 E3-Control & 0.048 [-0.101,0.195] & 0.210 [-0.020,0.553] \\
\bottomrule\end{tabular}

Paired held-out 468-point RMSE and ratio-APE contrasts:

| Split | Paired contrast | 468 RMSE delta mm [95% CI] | refRatio APE delta pp [95% CI] | tgtRatio APE delta pp [95% CI] |
|---|---|---:|---:|---:|
| oof | CGF-v3 Full - B0 | -4.633 [-4.837, -4.421] | -2.051 [-2.419, -1.671] | -0.772 [-1.160, -0.378] |
| oof | CGF-v5 Full - B0 | -4.989 [-5.183, -4.793] | -2.095 [-2.463, -1.715] | -0.876 [-1.257, -0.493] |
| oof | CGF-v5 Full - CGF-v5 E3-Control | -0.172 [-0.256, -0.088] | 0.035 [-0.194, 0.263] | -0.100 [-0.290, 0.092] |
| oof | CGF-v5.1 Full - B0 | -4.955 [-5.150, -4.755] | -2.150 [-2.526, -1.783] | -0.866 [-1.258, -0.479] |
| oof | CGF-v5.1 Full - CGF-v5.1 E3-Control | -0.169 [-0.257, -0.084] | -0.036 [-0.261, 0.191] | -0.111 [-0.304, 0.076] |
| locked | CGF-v3 Full - B0 | -4.811 [-5.799, -3.822] | -2.491 [-4.022, -0.606] | -0.563 [-2.533, 1.519] |
| locked | CGF-v5 Full - B0 | -4.991 [-5.938, -4.071] | -2.686 [-4.257, -0.797] | -0.828 [-2.900, 1.272] |
| locked | CGF-v5 Full - CGF-v5 E3-Control | 0.013 [-0.172, 0.219] | -0.512 [-1.096, 0.103] | -0.206 [-0.800, 0.419] |
| locked | CGF-v5.1 Full - B0 | -4.895 [-5.861, -3.965] | -2.648 [-4.194, -0.790] | -1.198 [-3.179, 0.830] |
| locked | CGF-v5.1 Full - CGF-v5.1 E3-Control | 0.090 [-0.267, 0.479] | -0.247 [-1.062, 0.686] | -0.383 [-1.165, 0.509] |

Paired regional deltas for all eight regions, before and after ICP:

| Split | Paired contrast | Region | Pre-ICP delta mm [95% CI] | Post-ICP delta mm [95% CI] |
|---|---|---|---:|---:|
| oof | CGF-v3 Full - B0 | forehead | -2.989 [-3.054, -2.922] | -1.103 [-1.229, -0.973] |
| oof | CGF-v3 Full - B0 | jaw_chin | -8.993 [-9.342, -8.647] | -8.403 [-9.169, -7.636] |
| oof | CGF-v3 Full - B0 | left_cheek | -2.231 [-2.335, -2.124] | -4.457 [-4.704, -4.212] |
| oof | CGF-v3 Full - B0 | left_eye | -0.959 [-1.035, -0.880] | -0.615 [-0.669, -0.562] |
| oof | CGF-v3 Full - B0 | mouth | -5.225 [-5.474, -4.970] | -2.805 [-3.471, -2.123] |
| oof | CGF-v3 Full - B0 | nose | -1.476 [-1.537, -1.416] | -0.927 [-1.148, -0.694] |
| oof | CGF-v3 Full - B0 | right_cheek | -2.816 [-2.920, -2.707] | -4.093 [-4.352, -3.830] |
| oof | CGF-v3 Full - B0 | right_eye | -0.268 [-0.293, -0.242] | -0.401 [-0.452, -0.352] |
| oof | CGF-v5 Full - B0 | forehead | -3.030 [-3.096, -2.963] | -1.141 [-1.269, -1.009] |
| oof | CGF-v5 Full - B0 | jaw_chin | -9.692 [-10.056, -9.329] | -8.494 [-9.313, -7.678] |
| oof | CGF-v5 Full - B0 | left_cheek | -2.364 [-2.472, -2.253] | -4.448 [-4.706, -4.197] |
| oof | CGF-v5 Full - B0 | left_eye | -0.987 [-1.065, -0.907] | -0.621 [-0.674, -0.568] |
| oof | CGF-v5 Full - B0 | mouth | -5.513 [-5.768, -5.259] | -2.680 [-3.362, -2.016] |
| oof | CGF-v5 Full - B0 | nose | -1.511 [-1.576, -1.448] | -1.026 [-1.243, -0.797] |
| oof | CGF-v5 Full - B0 | right_cheek | -2.898 [-3.004, -2.786] | -4.076 [-4.335, -3.808] |
| oof | CGF-v5 Full - B0 | right_eye | -0.282 [-0.307, -0.257] | -0.408 [-0.460, -0.357] |
| oof | CGF-v5 Full - CGF-v5 E3-Control | forehead | 0.002 [-0.021, 0.025] | -0.002 [-0.020, 0.016] |
| oof | CGF-v5 Full - CGF-v5 E3-Control | jaw_chin | -0.107 [-0.278, 0.063] | 0.048 [-0.181, 0.290] |
| oof | CGF-v5 Full - CGF-v5 E3-Control | left_cheek | 0.003 [-0.053, 0.061] | 0.002 [-0.047, 0.052] |
| oof | CGF-v5 Full - CGF-v5 E3-Control | left_eye | -0.013 [-0.033, 0.007] | -0.004 [-0.015, 0.008] |
| oof | CGF-v5 Full - CGF-v5 E3-Control | mouth | -0.239 [-0.434, -0.043] | -0.114 [-0.353, 0.127] |
| oof | CGF-v5 Full - CGF-v5 E3-Control | nose | -0.034 [-0.063, -0.007] | -0.009 [-0.079, 0.061] |
| oof | CGF-v5 Full - CGF-v5 E3-Control | right_cheek | 0.021 [-0.022, 0.066] | 0.023 [-0.040, 0.084] |
| oof | CGF-v5 Full - CGF-v5 E3-Control | right_eye | 0.005 [-0.005, 0.014] | 0.000 [-0.012, 0.013] |
| oof | CGF-v5.1 Full - B0 | forehead | -3.031 [-3.098, -2.962] | -1.150 [-1.277, -1.021] |
| oof | CGF-v5.1 Full - B0 | jaw_chin | -9.650 [-10.011, -9.285] | -8.456 [-9.236, -7.643] |
| oof | CGF-v5.1 Full - B0 | left_cheek | -2.378 [-2.486, -2.267] | -4.455 [-4.711, -4.200] |
| oof | CGF-v5.1 Full - B0 | left_eye | -0.986 [-1.064, -0.906] | -0.628 [-0.683, -0.574] |
| oof | CGF-v5.1 Full - B0 | mouth | -5.424 [-5.690, -5.157] | -2.643 [-3.329, -1.968] |
| oof | CGF-v5.1 Full - B0 | nose | -1.495 [-1.558, -1.430] | -1.000 [-1.226, -0.766] |
| oof | CGF-v5.1 Full - B0 | right_cheek | -2.904 [-3.010, -2.796] | -4.070 [-4.333, -3.805] |
| oof | CGF-v5.1 Full - B0 | right_eye | -0.282 [-0.308, -0.256] | -0.402 [-0.453, -0.351] |
| oof | CGF-v5.1 Full - CGF-v5.1 E3-Control | forehead | -0.001 [-0.024, 0.023] | -0.007 [-0.023, 0.008] |
| oof | CGF-v5.1 Full - CGF-v5.1 E3-Control | jaw_chin | -0.100 [-0.276, 0.074] | 0.071 [-0.140, 0.283] |
| oof | CGF-v5.1 Full - CGF-v5.1 E3-Control | left_cheek | -0.016 [-0.076, 0.043] | -0.014 [-0.059, 0.030] |
| oof | CGF-v5.1 Full - CGF-v5.1 E3-Control | left_eye | -0.011 [-0.032, 0.008] | -0.012 [-0.023, -0.002] |
| oof | CGF-v5.1 Full - CGF-v5.1 E3-Control | mouth | -0.213 [-0.419, -0.008] | -0.109 [-0.345, 0.131] |
| oof | CGF-v5.1 Full - CGF-v5.1 E3-Control | nose | -0.022 [-0.051, 0.006] | 0.002 [-0.063, 0.067] |
| oof | CGF-v5.1 Full - CGF-v5.1 E3-Control | right_cheek | 0.014 [-0.028, 0.057] | 0.033 [-0.020, 0.088] |
| oof | CGF-v5.1 Full - CGF-v5.1 E3-Control | right_eye | 0.004 [-0.005, 0.013] | 0.006 [-0.006, 0.017] |
| locked | CGF-v3 Full - B0 | forehead | -2.888 [-3.187, -2.635] | -1.053 [-1.663, -0.437] |
| locked | CGF-v3 Full - B0 | jaw_chin | -9.098 [-10.692, -7.508] | -9.969 [-12.845, -6.725] |
| locked | CGF-v3 Full - B0 | left_cheek | -1.770 [-2.176, -1.344] | -4.670 [-5.937, -3.360] |
| locked | CGF-v3 Full - B0 | left_eye | -0.690 [-0.986, -0.404] | -0.452 [-0.747, -0.135] |
| locked | CGF-v3 Full - B0 | mouth | -4.723 [-5.907, -3.524] | -3.393 [-6.717, 0.307] |
| locked | CGF-v3 Full - B0 | nose | -1.616 [-1.779, -1.489] | -0.664 [-1.419, 0.147] |
| locked | CGF-v3 Full - B0 | right_cheek | -2.732 [-3.100, -2.300] | -4.053 [-5.028, -3.144] |
| locked | CGF-v3 Full - B0 | right_eye | -0.221 [-0.346, -0.095] | -0.436 [-0.696, -0.183] |
| locked | CGF-v5 Full - B0 | forehead | -2.863 [-3.102, -2.665] | -1.070 [-1.659, -0.480] |
| locked | CGF-v5 Full - B0 | jaw_chin | -9.128 [-10.764, -7.498] | -8.580 [-11.989, -4.784] |
| locked | CGF-v5 Full - B0 | left_cheek | -1.875 [-2.341, -1.336] | -4.564 [-5.860, -3.163] |
| locked | CGF-v5 Full - B0 | left_eye | -0.701 [-0.978, -0.423] | -0.506 [-0.741, -0.272] |
| locked | CGF-v5 Full - B0 | mouth | -4.774 [-6.173, -3.385] | -2.257 [-5.717, 1.480] |
| locked | CGF-v5 Full - B0 | nose | -1.661 [-1.799, -1.546] | -0.308 [-1.304, 0.809] |
| locked | CGF-v5 Full - B0 | right_cheek | -2.817 [-3.134, -2.421] | -3.541 [-4.696, -2.412] |
| locked | CGF-v5 Full - B0 | right_eye | -0.221 [-0.355, -0.083] | -0.296 [-0.673, 0.094] |
| locked | CGF-v5 Full - CGF-v5 E3-Control | forehead | 0.045 [-0.034, 0.128] | 0.009 [-0.130, 0.123] |
| locked | CGF-v5 Full - CGF-v5 E3-Control | jaw_chin | 0.004 [-1.009, 0.958] | 0.206 [-0.537, 1.248] |
| locked | CGF-v5 Full - CGF-v5 E3-Control | left_cheek | 0.030 [-0.118, 0.183] | -0.015 [-0.252, 0.215] |
| locked | CGF-v5 Full - CGF-v5 E3-Control | left_eye | -0.047 [-0.119, 0.026] | -0.024 [-0.143, 0.066] |
| locked | CGF-v5 Full - CGF-v5 E3-Control | mouth | 0.239 [-0.156, 0.595] | 0.248 [-0.527, 1.041] |
| locked | CGF-v5 Full - CGF-v5 E3-Control | nose | 0.012 [-0.109, 0.140] | 0.072 [-0.325, 0.541] |
| locked | CGF-v5 Full - CGF-v5 E3-Control | right_cheek | -0.140 [-0.351, 0.098] | 0.065 [-0.342, 0.597] |
| locked | CGF-v5 Full - CGF-v5 E3-Control | right_eye | -0.020 [-0.045, 0.004] | 0.095 [0.003, 0.210] |
| locked | CGF-v5.1 Full - B0 | forehead | -2.876 [-3.134, -2.658] | -1.072 [-1.663, -0.478] |
| locked | CGF-v5.1 Full - B0 | jaw_chin | -9.428 [-11.027, -7.814] | -8.394 [-12.060, -4.226] |
| locked | CGF-v5.1 Full - B0 | left_cheek | -1.902 [-2.381, -1.368] | -4.554 [-5.893, -3.135] |
| locked | CGF-v5.1 Full - B0 | left_eye | -0.739 [-1.026, -0.439] | -0.552 [-0.804, -0.303] |
| locked | CGF-v5.1 Full - B0 | mouth | -4.537 [-5.950, -3.120] | -1.882 [-5.605, 2.207] |
| locked | CGF-v5.1 Full - B0 | nose | -1.644 [-1.755, -1.540] | -0.185 [-1.199, 0.916] |
| locked | CGF-v5.1 Full - B0 | right_cheek | -2.857 [-3.132, -2.519] | -3.543 [-4.688, -2.363] |
| locked | CGF-v5.1 Full - B0 | right_eye | -0.217 [-0.356, -0.076] | -0.268 [-0.638, 0.134] |
| locked | CGF-v5.1 Full - CGF-v5.1 E3-Control | forehead | 0.032 [-0.075, 0.115] | 0.003 [-0.118, 0.091] |
| locked | CGF-v5.1 Full - CGF-v5.1 E3-Control | jaw_chin | -0.379 [-1.408, 0.573] | 0.389 [-0.348, 1.327] |
| locked | CGF-v5.1 Full - CGF-v5.1 E3-Control | left_cheek | 0.038 [-0.139, 0.208] | 0.110 [-0.104, 0.366] |
| locked | CGF-v5.1 Full - CGF-v5.1 E3-Control | left_eye | -0.071 [-0.163, 0.013] | -0.065 [-0.175, 0.013] |
| locked | CGF-v5.1 Full - CGF-v5.1 E3-Control | mouth | 0.418 [0.048, 0.853] | 0.433 [-0.147, 1.100] |
| locked | CGF-v5.1 Full - CGF-v5.1 E3-Control | nose | 0.045 [-0.063, 0.154] | 0.274 [-0.039, 0.692] |
| locked | CGF-v5.1 Full - CGF-v5.1 E3-Control | right_cheek | -0.171 [-0.390, 0.035] | 0.091 [-0.326, 0.678] |
| locked | CGF-v5.1 Full - CGF-v5.1 E3-Control | right_eye | -0.016 [-0.040, 0.007] | 0.132 [0.023, 0.272] |

| Region | Before ICP mm [95% CI] | After ICP mm [95% CI] |
|---|---:|---:|
| forehead | 5.868 [5.528, 6.230] | 3.288 [2.741, 3.818] |
| left_eye | 2.119 [1.687, 2.575] | 1.394 [1.206, 1.600] |
| right_eye | 1.269 [1.184, 1.355] | 1.311 [1.072, 1.594] |
| nose | 2.495 [2.332, 2.675] | 3.031 [2.603, 3.481] |
| left_cheek | 4.118 [3.530, 4.782] | 5.964 [4.941, 6.935] |
| right_cheek | 4.806 [4.485, 5.160] | 6.151 [5.466, 6.836] |
| mouth | 9.549 [8.145, 10.997] | 7.693 [5.705, 9.668] |
| jaw_chin | 13.362 [11.217, 15.663] | 12.787 [10.483, 14.940] |


Across subjects, mean normal displacement RMSE is **7.501 mm** and mean tangent displacement RMSE is **1.342 mm**. The pooled normal squared-energy share is **96.8%**, paired subject-bootstrap 95% CI **[96.2%, 97.4%]**. This decomposes the current depth-4 prediction's residual from its closest scan-surface point along the nearest triangle normal. It does not decompose mapped FLAME 468 minus Stage1, and it is not an independently observed biological geometry error estimate.

The requested mapped-FLAME-to-Stage1 decomposition is now computed separately. The 468 canonical UV points were barycentrically mapped to the registered 5,023-vertex surface, resolving overlapping UV triangles against the canonical projected face under the four scan anchors. The selected mapping's four anchor points match the independent references with **1.20 mm** mean error and **2.72 mm** maximum error. Across 243 subjects (232 OOF train and 11 locked validation), the pooled squared displacement share along local surface normals is **66.1%**, paired subject-bootstrap 95% CI **[65.1%, 67.0%]**. The tangent-sliding share is **33.9%**, CI **[33.0%, 34.9%]**. Mean per-subject normal RMSE is **26.82 mm** and tangent-sliding RMSE is **19.25 mm**. This is the mapped scan minus full-view Stage1 prediction after four-anchor similarity alignment; train predictions are out-of-fold.

![Mapped scan and Stage1 normal/tangent decomposition](stage1_scan_decomposition.svg)

## Active fifth-view capture

The staged 24-camera manifest provides calibrated camera poses for 13 validation identities. MediaPipe detects faces in 249/312 candidate images, with 13 to 24 detections per identity. Exact `source_subject` comparison finds **0** overlaps with the official training manifest. Subjects 3 and 4 have candidate detector rows but are absent from both the prior-surface prediction export and validation geometric cache, leaving 11 replay targets. The available artifacts do not record why those exports omitted them. The TypeScript UI helper consumes four canonical camera rays, regional landmark visibility, and optional frozen-model utility predictions; its six isolated Vitest tests include a measured 2 ms average-call budget.

Calibrated DLT triangulation was added using detected normalized 2D landmarks and per-camera intrinsics/extrinsics. It scored 11 validation subjects, using detector-valid candidate cameras (13 to 20 fifth-view candidates per subject). Each prediction is similarity-aligned on four upper-face anchors before scoring. Both active policies use target-free camera-ray convergence for the face center and regional tangent-plane ray-precision gain; the learned variant weights this gain by regional visibility and a frozen train-only CGF-v3-Full encoder's predicted utility. Mean whole-face RMSE is 12.715 mm for geometry-only active, 12.647 mm for learned-utility active, 12.029 mm for random, 11.875 mm for yaw spread, and 10.916 mm for the per-subject ground-truth oracle. Learned utility has numerically lower means than geometry-only active on all four metrics, but the paired intervals reach zero. Its whole-face RMSE is higher than random and yaw spread (paired intervals exclude zero); its tip error is lower than random but not yaw spread, while its ratio APE is lower than both. The oracle selects the lowest whole-face RMSE and is not a deployable policy.

| Policy | Whole RMSE mm | Nose RMSE mm | Tip error mm | Bary ratio APE % |
|---|---:|---:|---:|---:|
| Active geometry | 12.715 [11.185, 14.296] | 4.733 [4.074, 5.438] | 5.764 [4.061, 7.665] | 13.077 [7.026, 19.625] |
| Active + learned utility | 12.647 [11.055, 14.209] | 4.574 [3.939, 5.264] | 5.427 [3.908, 7.026] | 12.606 [6.548, 19.236] |
| Random | 12.029 [10.809, 13.243] | 4.123 [3.742, 4.535] | 9.038 [7.436, 10.653] | 14.546 [8.348, 21.392] |
| Yaw spread | 11.875 [10.717, 13.052] | 4.580 [3.946, 5.300] | 4.988 [3.420, 6.528] | 13.971 [7.738, 20.862] |
| GT oracle | 10.916 [9.731, 12.043] | 4.112 [3.678, 4.584] | 7.305 [5.395, 9.098] | 14.365 [8.024, 21.200] |


The paired subject-bootstrap contrasts use the same 11 cases for both policies (positive means learned has higher error):

| Paired contrast (learned minus reference) | Whole RMSE mm | Nose RMSE mm | Tip error mm | Bary ratio APE % |
|---|---:|---:|---:|---:|
| Learned minus Geometry-only active | -0.068 [-0.365, 0.253] | -0.159 [-0.367, 0.000] | -0.337 [-2.047, 1.074] | -0.472 [-1.061, 0.000] |
| Learned minus Random | 0.618 [0.022, 1.152] | 0.451 [0.041, 0.922] | -3.612 [-5.099, -2.103] | -1.941 [-3.432, -0.534] |
| Learned minus Yaw spread | 0.772 [0.018, 1.495] | -0.006 [-0.118, 0.125] | 0.439 [-0.883, 1.911] | -1.365 [-2.472, -0.398] |
| Learned minus GT oracle | 1.731 [1.125, 2.328] | 0.462 [0.117, 0.872] | -1.878 [-3.075, -0.694] | -1.759 [-3.010, -0.588] |


![Active next-best-view reconstruction metrics](active_nbv_reconstruction.svg)

The per-method means and subject-bootstrap intervals for whole face, nose, tip, and barycentric reference-ratio APE are in `active_nbv_reconstruction.json`. The DLT evaluation uses the complete-detection subset and does not evaluate FaceStudio's neural five-view fusion output. Learned utility is from a frozen train-only encoder, but the triangulated DLT benchmark is still a geometry proxy rather than a learned FaceStudio reconstruction.

### Frozen neural fusion under the selected views

The same preselected five-view sets were then run through the saved `CGF-v3-Full` checkpoint, including its utility encoder, Stage 1 fusion, Stage 2 refiner, saved OOD gate, and topology guard. The checkpoint was frozen and no validation targets were used in input construction or policy selection. The neural predictions were aligned and scored on the same four anchors and locked target rows as the DLT comparison. All **11** subjects and **55** policy outputs had zero topology flips.

| Policy | Whole RMSE mm | Nose RMSE mm | Tip error mm | Bary ratio APE % |
|---|---:|---:|---:|---:|
| Active geometry | 7.792 [7.117, 8.481] | 3.545 [2.959, 4.161] | 4.801 [3.195, 6.845] | 9.209 [4.845, 14.004] |
| Active + learned utility | 7.792 [7.119, 8.497] | 3.622 [3.025, 4.220] | 3.765 [1.955, 6.111] | 9.481 [5.365, 14.089] |
| Random | 8.155 [7.356, 8.976] | 3.430 [2.956, 3.911] | 5.777 [3.701, 8.029] | 11.814 [6.289, 17.682] |
| Yaw spread | 7.782 [7.056, 8.513] | 3.651 [3.035, 4.281] | 4.117 [2.681, 5.934] | 9.829 [5.366, 14.653] |
| DLT-selected oracle | 7.994 [7.232, 8.776] | 3.716 [3.101, 4.328] | 4.938 [2.777, 7.527] | 11.206 [6.587, 16.175] |

Paired subject-bootstrap contrasts (learned minus reference; positive means learned has higher error):

| Paired contrast (learned minus reference) | Whole RMSE mm | Nose RMSE mm | Tip error mm | Bary ratio APE % |
|---|---:|---:|---:|---:|
| Learned minus Geometry-only active | -0.000 [-0.193, 0.212] | 0.077 [-0.014, 0.185] | -1.037 [-2.227, -0.142] | 0.272 [-0.034, 0.660] |
| Learned minus Random | -0.363 [-0.738, -0.007] | 0.192 [-0.029, 0.395] | -2.012 [-3.252, -0.844] | -2.333 [-4.130, -0.707] |
| Learned minus Yaw spread | 0.010 [-0.213, 0.255] | -0.029 [-0.303, 0.182] | -0.352 [-1.217, 0.408] | -0.348 [-1.049, 0.371] |
| Learned minus DLT-selected oracle | -0.202 [-0.693, 0.249] | -0.094 [-0.368, 0.139] | -1.174 [-1.804, -0.558] | -1.725 [-2.769, -0.597] |


![Frozen CGF-v3-Full neural NBV reconstruction metrics](active_nbv_neural_fusion.svg)

On neural whole-face RMSE, the learned-minus-random paired delta is **-0.363 mm** with paired 95% CI **[-0.738, -0.007] mm**. It does not show a whole-face improvement over yaw spread. The DLT-selected oracle is not a neural oracle; its fifth view was selected using DLT whole-face error and the scan target.

Input-side limitation: the original FaceStudio baseline and leave-one-out meshes are not cached for these new 24-camera five-view subsets. This run builds those inputs as the mean of the selected per-view MediaPipe meshes and uses their four-view means for leave-one-out contexts. The result exercises the frozen neural inference path, but the baseline-input approximation is a distribution shift from the original five-photo replay. Camera capture is also a calibrated multi-camera rig, not a phone capture.

For the local ray-precision inverse, let `A = sum_i P_i + lambda I`, `E=P_candidate`, and `H=A^(-1/2) E A^(-1/2)`. Then `(A+E)^(-1) = A^(-1) - A^(-1) E A^(-1) + R`; because `E` and `H` are PSD, `||R||_2 <= ||A^(-1)||_2 ||H||_2^2 / (1+||H||_2)`. On the active candidate for each of 11 subjects and eight regions, the bound held in **88/88** cases. Maximum measured remainder was **0.1138**, against a maximum bound of **0.1176**; maximum remainder/bound ratio was **0.999997**. These are spectral norms of the dimensionless precision inverse. The bound validates the first-order inverse approximation for these matrices; it does not imply a reconstruction gain or bound error in the minimum-eigenvalue NBV objective.

## Exact CGF-v5 active fifth-view replay

The two regimes cover **11 locked subjects** (IDs 1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13). Subjects 3 and 4 remain excluded because their cached locked target and geometric-cache rows are absent. Across 348 detected candidate/regime rows, production `fuseShape` ran **2088 times**: once for each five-view context and once for each of its five exact four-view leave-one-out contexts. The frozen CGF-v5 Stage1 and Full checkpoints used those exact meshes to build their saved 20D features. Peak measured CUDA allocation was **49.4 MiB**. No locked subject was used for fitting or policy tuning.

The initial four-view context is clustered within +/-15 degrees yaw on one frontal side. The heterogeneous regime applies deterministic 0.8 cm IPD-scaled XY landmark jitter, far-side per-landmark weight 0.15, and the existing corruption protocol's +2.5 shift on v5 feature indices 15, 17, and 18 to each of the four most extreme-yaw remaining candidates for each subject. This is a synthetic quality proxy, not a phone-capture sample. Combined v5 selection weights regional minimum-eigenvalue gain by frozen Full utility and the candidate's rigid epipolar residual. The true neural oracles are selected by target scan RMSE and are evaluation-only.

| Regime | Model | Policy | Whole RMSE mm [95% CI] | Nose RMSE mm [95% CI] | Dense surface RMSE mm [95% CI] | Tip error mm [95% CI] | baryRef APE % [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|
| Clean frontal cluster | CGF-v5-Stage1 | Random | 9.740 [8.815, 10.734] | 5.267 [4.785, 5.862] | 6.301 [5.624, 7.034] | 5.936 [3.920, 7.935] | 12.657 [6.522, 19.411] |
| Clean frontal cluster | CGF-v5-Stage1 | Max yaw | 10.064 [8.929, 11.280] | 4.924 [4.646, 5.227] | 6.814 [5.952, 7.775] | 4.071 [2.794, 5.341] | 12.733 [6.576, 19.567] |
| Clean frontal cluster | CGF-v5-Stage1 | Eigen gain | 9.738 [8.768, 10.715] | 4.953 [4.606, 5.339] | 6.317 [5.691, 7.017] | 4.407 [3.251, 5.564] | 12.545 [6.348, 19.334] |
| Clean frontal cluster | CGF-v5-Stage1 | Combined v5 | 9.666 [8.656, 10.703] | 5.344 [4.916, 5.849] | 6.144 [5.467, 6.903] | 5.554 [4.304, 6.932] | 13.393 [7.170, 20.311] |
| Clean frontal cluster | CGF-v5-Stage1 | Neural oracle | 9.243 [8.278, 10.230] | 4.979 [4.596, 5.489] | 6.136 [5.473, 6.905] | 4.027 [2.724, 5.508] | 12.148 [6.083, 19.140] |
| Clean frontal cluster | CGF-v5-Full | Random | 7.260 [6.491, 8.032] | 3.219 [2.624, 3.875] | 3.353 [2.795, 3.988] | 3.363 [1.730, 5.128] | 11.494 [5.618, 17.909] |
| Clean frontal cluster | CGF-v5-Full | Max yaw | 6.546 [5.787, 7.372] | 2.428 [1.965, 2.897] | 3.328 [2.690, 4.145] | 1.595 [0.710, 2.642] | 11.380 [5.752, 17.514] |
| Clean frontal cluster | CGF-v5-Full | Eigen gain | 7.204 [6.323, 8.152] | 3.031 [2.324, 3.749] | 3.571 [2.807, 4.426] | 2.589 [1.525, 3.775] | 11.840 [5.885, 18.227] |
| Clean frontal cluster | CGF-v5-Full | Combined v5 | 7.177 [6.405, 7.964] | 3.009 [2.324, 3.702] | 3.372 [2.733, 4.072] | 3.289 [2.218, 4.675] | 12.302 [6.491, 18.867] |
| Clean frontal cluster | CGF-v5-Full | Neural oracle | 5.949 [5.310, 6.632] | 2.406 [1.946, 2.879] | 2.970 [2.552, 3.438] | 2.568 [1.301, 4.069] | 11.674 [5.832, 18.046] |
| Quality heterogeneous | CGF-v5-Stage1 | Random | 9.908 [8.765, 11.168] | 5.162 [4.693, 5.781] | 6.565 [5.677, 7.677] | 5.091 [3.868, 6.433] | 13.229 [6.784, 20.275] |
| Quality heterogeneous | CGF-v5-Stage1 | Max yaw | 9.749 [8.746, 10.775] | 4.971 [4.699, 5.283] | 6.477 [5.707, 7.345] | 4.771 [3.185, 6.322] | 13.220 [6.973, 20.122] |
| Quality heterogeneous | CGF-v5-Stage1 | Eigen gain | 9.666 [8.729, 10.642] | 5.003 [4.657, 5.392] | 6.181 [5.542, 6.895] | 5.693 [4.424, 7.045] | 12.384 [6.260, 19.088] |
| Quality heterogeneous | CGF-v5-Stage1 | Combined v5 | 9.666 [8.646, 10.690] | 5.344 [4.914, 5.847] | 6.144 [5.460, 6.925] | 5.554 [4.280, 6.953] | 13.393 [7.215, 20.296] |
| Quality heterogeneous | CGF-v5-Stage1 | Neural oracle | 9.282 [8.332, 10.281] | 5.160 [4.683, 5.772] | 6.072 [5.411, 6.871] | 4.975 [3.863, 6.214] | 12.884 [6.445, 20.168] |
| Quality heterogeneous | CGF-v5-Full | Random | 7.279 [6.429, 8.192] | 3.189 [2.611, 3.826] | 3.693 [2.970, 4.619] | 2.246 [1.186, 3.412] | 12.140 [6.030, 18.711] |
| Quality heterogeneous | CGF-v5-Full | Max yaw | 6.813 [6.075, 7.664] | 2.690 [2.192, 3.190] | 3.449 [2.774, 4.294] | 2.540 [1.490, 3.679] | 11.760 [5.978, 18.058] |
| Quality heterogeneous | CGF-v5-Full | Eigen gain | 7.284 [6.489, 8.144] | 3.045 [2.361, 3.755] | 3.528 [2.801, 4.389] | 2.570 [1.562, 3.735] | 11.717 [5.882, 18.147] |
| Quality heterogeneous | CGF-v5-Full | Combined v5 | 7.177 [6.407, 7.957] | 3.009 [2.337, 3.704] | 3.372 [2.706, 4.086] | 3.289 [2.189, 4.711] | 12.302 [6.498, 18.664] |
| Quality heterogeneous | CGF-v5-Full | Neural oracle | 6.014 [5.397, 6.689] | 2.673 [2.096, 3.259] | 2.985 [2.579, 3.468] | 2.293 [1.143, 3.779] | 12.116 [6.511, 18.354] |

Combined minus max-yaw paired whole-face RMSE (negative favors combined):

| Regime | Model | Delta mm | Paired 95% CI |
|---|---|---:|---:|
| Clean frontal cluster | CGF-v5-Stage1 | -0.399 | [-0.802, 0.004] |
| Clean frontal cluster | CGF-v5-Full | 0.632 | [0.219, 1.099] |
| Quality heterogeneous | CGF-v5-Stage1 | -0.083 | [-0.243, 0.116] |
| Quality heterogeneous | CGF-v5-Full | 0.364 | [-0.055, 0.805] |

Selected corrupted candidates in the heterogeneous regime:

| Regime | Model | Policy | Corrupted selections |
|---|---|---|---:|
| Clean frontal cluster | CGF-v5-Stage1 | random | 0/11 |
| Clean frontal cluster | CGF-v5-Stage1 | max_yaw_spread | 0/11 |
| Clean frontal cluster | CGF-v5-Stage1 | pure_eigenvalue_gain | 0/11 |
| Clean frontal cluster | CGF-v5-Stage1 | combined_v5_active_nbv | 0/11 |
| Clean frontal cluster | CGF-v5-Full | random | 0/11 |
| Clean frontal cluster | CGF-v5-Full | max_yaw_spread | 0/11 |
| Clean frontal cluster | CGF-v5-Full | pure_eigenvalue_gain | 0/11 |
| Clean frontal cluster | CGF-v5-Full | combined_v5_active_nbv | 0/11 |
| Quality heterogeneous | CGF-v5-Stage1 | random | 4/11 |
| Quality heterogeneous | CGF-v5-Stage1 | max_yaw_spread | 11/11 |
| Quality heterogeneous | CGF-v5-Stage1 | pure_eigenvalue_gain | 4/11 |
| Quality heterogeneous | CGF-v5-Stage1 | combined_v5_active_nbv | 0/11 |
| Quality heterogeneous | CGF-v5-Full | random | 4/11 |
| Quality heterogeneous | CGF-v5-Full | max_yaw_spread | 11/11 |
| Quality heterogeneous | CGF-v5-Full | pure_eigenvalue_gain | 4/11 |
| Quality heterogeneous | CGF-v5-Full | combined_v5_active_nbv | 0/11 |

For v5 Full, combined selected **0/11** corrupted candidates and max-yaw selected **11/11**. In the heterogeneous regime, combined minus max-yaw whole-face RMSE is **-0.083 mm** (paired 95% CI **[-0.243, +0.116]**) for Stage1 and **+0.364 mm** (**[-0.055, +0.805]**) for Full. Neither interval is wholly below zero; the quality-aware policy avoids flagged corruptions, but this run does not demonstrate a statistically clear whole-face win over yaw spread.

![Exact CGF-v5 active-view results](active_nbv_v5_exact.svg)

Full candidate scores, exact replay inputs and meshes, policy metrics, paired intervals, and split notes are saved in `active_nbv_v5_exact_replay.json`, `v5_exact_nbv_fuseshape_input.json`, and `v5_exact_nbv_fuseshape_replay.f32`.

## Corrupted-view degradation

The paired corruption study now covers **k=0,1,2,3** on the same 11 locked validation subjects. For each subject and k, one selected-view set and Gaussian perturbation (`sigma=0.8 cm`) is shared across all three methods. Each method/k cohort mean has a 10,000-resample subject bootstrap interval; deltas versus k=0 use paired subject resampling. At k=3, Full has whole-face RMSE **7.104 mm**, with CI **[6.437, 7.875] mm** and paired delta from k=0 **0.978 mm**, CI **[0.493, 1.470] mm**. See `corruption_curve.json` for per-subject results and intervals. This paired run replaces the earlier unpaired external stress summary in the figure.

## Tangent displacement and template sliding

On 243 subjects (232 strict OOF plus 11 locked), Stage-1 interior-sheet tangent MSE correlates with the canonical template's scan-measured interior-sheet tangent MSE: Pearson **0.800** [0.689, 0.881], Spearman **0.774** [0.718, 0.819]. Correlation with the anchor-fitted template scale is weaker (Pearson **0.150** [0.046, 0.263]); correlation with Stage-1 ridge normal MSE is near zero (Pearson **0.012** [-0.083, 0.134]).

This supports a link between tangent error and interior-sheet mismatch after four-anchor alignment more than a link to ridge normal error. It does **not** establish scale sliding as the physical cause: the direct scale correlation is modest, and template tangent MSE is a scan-measured proxy. See `tangent_template_sliding_association.json` for per-subject values and paired 10,000-resample intervals.

## Ratio target transfer and detached baryRef

Holding the same B0 `fuseShape` predictions fixed, direct scan reference-ratio APE is **14.950%** on the 11 locked subjects, while mapped-468 target-ratio APE is **7.176%**. The paired direct-minus-mapped change is **7.775 pp** (10,000-resample 95% CI **[5.181, 10.580]**). On 232 OOF subjects the values are **12.121%** and **5.457%**, delta **6.664 pp** [5.977, 7.377]. This reproduces the 14.950% versus 7.176% locked-set comparison. The entire paired score difference is the exact effect of changing target definitions while holding each prediction fixed; mapped-target APE is lower for **11/11** locked subjects and **206/232** OOF subjects. Mean signed relative error is **13.353%** versus **5.117%** on locked subjects.

The mapped target ratio itself differs from the registered scan ratio by **6.995%** on OOF subjects [6.386, 7.607], with mean mapped-minus-scan alar-width shift **0.499 mm** and ICD shift **-1.468 mm**. On locked subjects those are **7.681%**, **0.668 mm**, and **-1.473 mm**. These endpoint changes document deterministic target mapping; APE uses an absolute value, so its difference is not an additive decomposition of reconstruction error.

With a detached baryRef readout fitted only on OOF training folds, B0 OOF direct-scan APE is **12.120%**; the paired direct-minus-baryRef delta is **0.001 pp** [-0.049, 0.052]. The readout is fitted on all 232 training subjects for the locked evaluation: locked baryRef APE is **15.002%**, and direct-minus-baryRef is **-0.051 pp** [-0.079, -0.015]. This B0-specific detached readout does not close the target-definition gap. Full per-subject estimates are in `b0_chordal_baryref_analysis.json`.

## External v3 diagnostics

- `multiface_n8` / `B0`: {"pooledBaryRefRatioMapePercent": null, "pooledRefRatioMapePercent": 12.516245646180288, "subjects": 8}
- `multiface_n8` / `CGF-v3-Stage1`: {"pooledBaryRefRatioMapePercent": 12.055992929910225, "pooledRefRatioMapePercent": 12.643175698916538, "subjects": 8}
- `multiface_n8` / `CGF-v3-E3-Control`: {"pooledBaryRefRatioMapePercent": 11.053047796427158, "pooledRefRatioMapePercent": 11.414715673555232, "subjects": 8}
- `multiface_n8` / `CGF-v3-Full-eta0.0`: {"pooledBaryRefRatioMapePercent": 11.257699803790178, "pooledRefRatioMapePercent": 11.949139024264236, "subjects": 8}
- `multiface_n8` / `CGF-v3-Full-eta0.5`: {"pooledBaryRefRatioMapePercent": 11.146580697620138, "pooledRefRatioMapePercent": 11.909770771709685, "subjects": 8}
- `ibug3dmdlab_8scans` / `B0`: {"nasalSurfaceIwdPercent": 6.905914741021238, "ratioMapePercent": 6.824445185136923, "scansScored": 8}
- `ibug3dmdlab_8scans` / `CGF-v3-Stage1`: {"nasalSurfaceIwdPercent": 6.9058447400053105, "ratioMapePercent": 6.852874612363641, "scansScored": 8}
- `ibug3dmdlab_8scans` / `CGF-v3-E3-Control`: {"nasalSurfaceIwdPercent": 7.3395932861426, "ratioMapePercent": 6.366344451383172, "scansScored": 8}
- `ibug3dmdlab_8scans` / `CGF-v3-Full-eta0.0`: {"nasalSurfaceIwdPercent": 6.767776935616526, "ratioMapePercent": 6.889729918229083, "scansScored": 8}
- `ibug3dmdlab_8scans` / `CGF-v3-Full-eta0.5`: {"nasalSurfaceIwdPercent": 6.7467991584020615, "ratioMapePercent": 6.821490061239616, "scansScored": 8}
- `panshot_n15_full` / `B0`: {"baryRatioMapePercent": null, "ratioMapePercent": 14.503419489448044, "subjects": 15}
- `panshot_n15_full` / `CGF-v3-Stage1`: {"baryRatioMapePercent": 14.909363542474374, "ratioMapePercent": 14.49565249129208, "subjects": 15}
- `panshot_n15_full` / `CGF-v3-E3-Control`: {"baryRatioMapePercent": 14.740290515714575, "ratioMapePercent": 14.187242734755225, "subjects": 15}
- `panshot_n15_full` / `CGF-v3-Full-eta0.0`: {"baryRatioMapePercent": 15.40023708217527, "ratioMapePercent": 14.913615402014866, "subjects": 15}
- `panshot_n15_full` / `CGF-v3-Full-eta0.5`: {"baryRatioMapePercent": 15.522690977644881, "ratioMapePercent": 14.969167879619723, "subjects": 15}
- `astFace_n96_zeroShot` / `B0`: {"noseRmseMm": 1.9487328499903038, "ratioMapePercent": 1.215477733875156, "subjects": 96, "wholeRmseMm": 3.3259425701768968}
- `astFace_n96_zeroShot` / `CGF-v3-Stage1`: {"noseRmseMm": 1.8795564165486949, "ratioMapePercent": 1.3200612556507394, "subjects": 96, "wholeRmseMm": 3.1414530535297835}
- `astFace_n96_zeroShot` / `CGF-v3-E3-Control`: {"noseRmseMm": 2.8538110104280583, "ratioMapePercent": 3.357943347172043, "subjects": 96, "wholeRmseMm": 4.073674974466041}
- `astFace_n96_zeroShot` / `CGF-v3-Full-eta0.0`: {"noseRmseMm": 1.8393023456802704, "ratioMapePercent": 1.3973535980114509, "subjects": 96, "wholeRmseMm": 3.522523239503975}
- `astFace_n96_zeroShot` / `CGF-v3-Full-eta0.5`: {"noseRmseMm": 2.418039523212237, "ratioMapePercent": 1.3992772173213999, "subjects": 96, "wholeRmseMm": 4.690101957692193}

## Scope and remaining limitations

- Five-photo RealDenseFace MICA transfer is evaluated on all 13 subjects in `mica_v5_utility_transfer.json`; all 65 photo hashes map to calibrated manifest camera views. Each record contains alar right, alar left, inner eye right, and inner eye left in millimeters. Uniform fusion gives 12.048% direct-scan ratio MAPE and 1.830 mm similarity-aligned four-anchor RMSE. Frozen Stage1 weighting changes these by -0.038 pp (paired 95% CI [-0.341, 0.249]) and -0.030 mm ([-0.066, 0.001]); Full gives the same point deltas. Neither interval establishes improvement. For subjects 3 and 4, one missing extreme-view detection each was recovered using the same frozen MediaPipe task on the hash-verified image and a manifest bbox expanded by 15%; this detector fallback is recorded per view. The previous four-subject/two-photo audit describes a separate iBUG 3dMDLab cohort, not these RealDenseFace records.
- Strict five-fold subject-held-out prediction exports cover all 232 RealDenseFace OOF subjects for v3 Full, v5 Stage1/E3/Full and v5.1 Stage1/E3/Full. Frozen v3 Full is now also replayed and scored on all 11 locked subjects against the continuous registered scan surface; see the locked row in Table 1.
- Exact B0 and fold-isolated v5 Stage1 Shapley analyses are present above, along with the saved Agent 1 v5 Stage1 exact locked-coalition analysis. The older v3/E3 rows remain subset-mean proxy results and must not be read as exact operator attribution.
- Exact CGF-v5 fifth-view replay is computed on 11 locked subjects. Its heterogeneous proxy includes 0.8 cm-equivalent landmark jitter, far-side weight 0.15, and the existing +2.5 v5 feature shifts on indices 15/17/18. In the updated run, the v5 Full combined selector picked 0/11 flagged candidates versus 11/11 for max-yaw. Combined-minus-yaw whole-face deltas are Stage1 -0.083 mm [-0.243, +0.116] and Full +0.364 mm [-0.055, +0.805]; neither establishes a whole-face win. The degradation remains synthetic.
- The paired corruption curve now covers k=0,1,2,3. The older stress block in the external v3 artifact still covers only k=0,1,2 and used independent corruption draws across methods.
- The 24-camera manifest contains 13 held-out validation identities, but subjects 3 and 4 lack cached five-view replay targets/predictions and are absent from the validation geometric cache. The source-identity audit verifies disjointness from the training manifest. Candidate detection coverage is 13–24 views per identity; the upstream omission reason is not recorded in inspected artifacts.
- Image detection and camera-ray feature extraction are not rerun per coalition. The fold-isolated 232-subject Stage 1 coalition study uses the cached per-view geometry and features.
- Learned-utility-weighted candidate selection has been evaluated with both DLT and frozen CGF-v3-Full neural fusion. The neural study uses approximate selected-view baseline and leave-one-out meshes, as described above; the DLT-selected oracle is not a neural oracle.
- The tables compile with Tectonic and include exact B0/v5 Stage1 Shapley rows, the five-photo MICA transfer summary, exact active NBV policy means, and 10,000-resample intervals for dense-scan, 468 RMSE, and direct/mapped ratio scores where prediction records are available. v5 Stage1 and Full subject-level tip/alar calibration scatterplots are now present; detached readout calibration slopes are not separately evaluated.

## Artifacts

- `shapley_attribution.json`
- `oof_fuseshape_shapley.json`
- `dense_scan_surface.json`
- `stage1_scan_normal_tangent.json`
- `stage1_scan_decomposition.svg`
- `active_nbv_neural_fusion.json`
- `active_nbv_neural_fusion.svg`
- `active_nbv_v5_exact_replay.json`
- `mica_v5_utility_transfer.json`
- `cgf_v5_saved_stage1_exact_locked_shapley.json`
- `active_nbv_v5_exact.svg`
- `v5_calibration_scatter_oof.json`
- `v5_calibration_scatter_oof.svg`
- `active_nbv_reconstruction.json`
- `split_integrity_audit.json`
bv_matrix_perturbation.json`
- `active_nbv_reconstruction.svg`
- `corruption_curve.json`
- `calibration_slopes.svg`
- `calibration_scatter_oof_stage1.svg`
- `calibration_scatter_oof_stage1.json`
- `shapley_heatmap.svg`
- `rmse_comparison.svg`
- `corruption_degradation.svg`
- `results_table.tex`

The LaTeX table reports paired subject-bootstrap 95% intervals for five-fold CV metric differences (
=232`), sourced from the saved 10,000-resample analysis. The displayed interval is the delta CI, not a CI around each method's standalone score.
