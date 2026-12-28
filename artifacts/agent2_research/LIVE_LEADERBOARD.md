# Agent 2 live leaderboard

**Campaign status:** active. W1-E1 already exists in project history and was verified from its source logs and result JSON; it was not rerun. W62 found no compatible independent physical-scan cohort. W63 L4 metadata audit found HumanStereoPreview is 3.80 GiB, synthetic and CC BY-NC 4.0; its 1,113.6 GiB parent repo is not viable to stage. No dataset bytes were downloaded. Current bridge status and L4 smoke test pass.

| Method | RDF-232 OOF | RDF-11 locked | AST-Face | 3dMDLab | Multiface | Pan Shot | Triangle flips | Evidence status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| B0 | — | — | — | — | — | — | — | Per-metric B0 rows are in source reports; not one pooled score |
| CGF-v9.1 | — | 5.803 / 2.146 / 4.932 mm | 4.845 / 1.989 mm | 6.982% / 6.756 %IWD | 11.272% | 14.519% | 0 | Existing v11.1 champion-challenger table |
| CGF-v11 | — | 6.185 / 2.953 / 5.140 mm | 3.351 / 1.961 mm | 6.743% / 6.864 %IWD | 11.639% (`11.019%` baryRef) | 14.532% | 0 | Verified in `cgf_v11_summary.json` |
| CGF-v11.1 | 6.188 / 2.713 / 4.959 mm (5-fold CV) | 6.439 / 2.605 / 5.323 mm | 3.280 / 1.934 mm | 6.780% / 6.869 %IWD | 10.604% (`10.019%` baryRef) | 14.550% | 0 | Existing L4 log and summary; composite 5.8494 |
| CGF-v11.2 | 5.518 / 2.190 / 4.507 mm (5-fold CV) | 5.681 / 2.334 / 4.833 mm | 3.390 / 1.888 mm | 6.923% / 6.830 %IWD | 9.961% (`9.332%` baryRef) | 14.605% | 0 | Existing L4 champion; composite 5.7543 |
| CGF-v11.3 | 5.572 / 2.233 / 4.502 mm (5-fold CV) | 5.842 / 2.030 / 5.090 mm | 3.482 / 1.875 mm | 6.701% / 6.862 %IWD | 10.601% (`10.105%` baryRef) | 14.505% | 0 | Composite 5.8317; not promoted over v11.2 |
| W62 benchmark scout | — | — | — | — | — | — | — | 16 HF listings reviewed; no compatible independent scan cohort; no data downloaded |
| W63 HumanStereo metadata audit | — | — | — | — | — | — | — | L4 metadata-only: 103 subjects, 1,438 stereo sessions, depth/normal labels, zero meshes; preview 3.80 GiB; no data downloaded |
| W61 iris residual alpha=0.25 | whole +0.008 / nose +0.144 / exact scan −0.104 mm vs OOF | — | — | — | — | — | 5 pre-guard / 0 retained | Exploratory 232-subject fixed grid; scan CI [−0.133, −0.072], nose CI [+0.090, +0.195]; whole CI crosses zero; no nested alpha selection or external validation |
| W64 nested iris policy | selected alpha=0 in all 5 outer folds; exactly 0 change vs same-fold alpha=0 on all endpoints | — | — | — | — | — | 0 retained | 5×4 subject nested CV, 25 L4 fits; identity policy rejected the fixed correction; result recovered from stdout after final JSON serialization KeyError; absolute means unavailable |
| W65 five-view selector feasibility | not rerun | — | — | — | — | — | — | Original scout correctly found no inputs in the then-current Colab workspace; later worktree/Drive audit found archived Wave 5 assets and completed W27–W29 comparisons |
| W27 random 5-of-30 vs uniform | −1.077 mm whole / −0.642 mm nose / −0.800 mm scan RMS (232 RDF subjects) | RDF-11 n=11; CI crosses zero | — | — | — | — | 0 retained | Synthetic resampling of fixed photos; ratio-error CIs cross zero; research-only |
| W28 condition selector vs 3-seed random average | −1.516 mm whole / −1.738 mm nose / −1.225 mm scan RMS | locked RDF-11, small n | — | — | — | — | 0 retained | 232 paired RDF subjects; all three primary CIs exclude zero; refRatio APE improves, baryRef APE inconclusive; synthetic sweep, not phone capture |
| W29 nested iris shrinkage | no positive beta selected | frozen beta evaluated | — | — | — | — | 0 retained | GroupKFold selected beta 0 or off only; no iris-correction gain |
| W66 HumanStereoPreview ingest | not scored | — | — | — | — | — | — | Complete on L4: 17,261 files / 4.081 GB on Colab ephemeral NVMe; 103 subjects, 1,438 matched sessions; supervision feasibility only, no meshes |
| W67 tiny RGB map student | normal −2.709° (CI [−3.410, −2.029]); depth RMSE +0.142 (CI [+0.120, +0.164]) vs train-identity pixel mean | — | — | — | — | — | — | L4, 82/21 identity split, 10 epochs; shuffled control showed no gain; joint gate failed on depth, W68 remains gated |
| W69 depth-loss weight follow-up | normal −1.349° (CI [−2.250, −0.478]); depth RMSE +0.0447 (CI [+0.0177, +0.0705]) vs train-identity pixel mean | — | — | — | — | — | — | L4, coefficient 1.0, same 82/21 identity split; null control had no gain; depth gate failed, HumanStereo line stopped and W68 gated |

Metric triplets in millimeters are whole-face / nose / 5,023-vertex scan RMS where that report defines them. Other cohorts use their separately declared metrics. Do not pool metrics across cohorts. Fill cells only from traceable artifacts with definitions, evaluated subject counts, and uncertainty. Promotion requires prespecified paired-subject evidence and zero flips.
