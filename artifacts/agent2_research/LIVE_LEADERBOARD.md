# Agent 2 live leaderboard

**Campaign status:** active. W1-E1 already exists in project history and was verified from its source logs and result JSON; it was not rerun. W62 found no compatible independent physical-scan cohort. W63 L4 metadata audit found HumanStereoPreview is 3.80 GiB, synthetic and CC BY-NC 4.0; its 1,113.6 GiB parent repo is not viable to stage. W70 completed on L4: local burst consensus reduced exact surface RMS by 0.420 mm (95% CI [−0.610, −0.244]) and beat the nonlocal control by 0.167 mm, but support was only 29.91%, failing the 90% gate. W78 ratio-anchor holdout and W79 scale TTA did not pass promotion gates. W80 flip TTA had no scan gain over raw and was worse than the nonlocal control; its canonical mirror map was verified. W81 epipolar denoising did not pass; its 5 slots repeated source photos. W95 DenseMarks ran on all 195 external validation images, passed runtime/memory gates, and beat a shuffled canonical-anchor control; it is not independent geometry validation. W96 found no official stereo module and the demonstrated stereo path requires known camera poses/intrinsics. W97 found no staged external photometric feature/prediction plus independent surface bundle. W98 found W3's subject-deranged SH9 null reproduced its RDF-232 OOF scan gain. W99 found a no-photo train-fold mean residual beat W3 matched SH9 by 0.132 mm scan RMS (95% CI [0.108, 0.156]) on RDF-232 OOF; both retained zero flips. This remains a fold-retrained v9 comparison. W100-W104 completed exact-baseline, locked, and external transfer checks. W104 failed the external transfer gate. No production files changed.

## Recent input-fusion diagnostics (W138–W151)

These rows are RDF-232 development diagnostics and are not additions to the cross-cohort champion table below. W138 ran the full W125 gate at topology thresholds 0.05/0.10/0.20; every setting passed scan and `refRatio` but failed the strict `baryRef` CI. W139–W140 found only landmarks, width, height, and constant weight in the cached per-view inputs. No explicit detector confidence or image-quality field exists.

| Experiment | Paired result vs raw/uniform | Null / guard | Decision |
|---|---|---|---|
| W141 downweight high cross-view residual | scan +0.0318 mm [−0.0649,+0.1292]; `refRatio` +0.3613 pp [+0.0694,+0.6790]; nose +0.0833 mm [+0.0143,+0.1505] | Did not beat permuted-weight null; 0/696 flips | Rejected; first clip-order implementation is separately marked invalid |
| W142 residual vs single-view scan error | within-subject Spearman ρ −0.7064 [−0.7363,−0.6753] | Permuted residual ρ +0.0663 [−0.0038,+0.1349]; difference −0.7727 [−0.8484,−0.6946]; 0/1,160 flips | Residual is not validated as a reliability penalty; higher residual marked lower-error views |
| W143 upweight cross-view-distinct views | scan −0.1834 mm [−0.3192,−0.0524]; whole −0.1543 mm; nose −0.2188 mm; `refRatio` −0.2984 pp [−0.5916,−0.0157] | `baryRef` +0.1332 pp [−0.1270,+0.3747]; vs permuted null scan −0.1220 mm [−0.2718,+0.0290]; 0/696 flips | Partial gains; strict gate failed |
| W144 distinct weights + four-anchor transfer | scan −0.1874 mm [−0.3239,−0.0557]; whole −0.1784 mm; nose −0.2181 mm | `refRatio` +0.0250 pp [−0.2472,+0.2836]; `baryRef` +0.1057 pp [−0.1240,+0.3231]; vs anchored null scan −0.1233 mm [−0.2753,+0.0288]; 0/1,160 flips | Strict gate failed; anchor transfer worsened `refRatio` vs W143 by +0.3234 pp |
| W145 fixed distinct weights vs ten nulls | scan −0.18344 mm [−0.32011,−0.05107]; whole −0.15433 mm; nose −0.21876 mm; `refRatio` −0.29844 pp | vs subject-mean null scan −0.12783 mm [−0.25863,−0.00023]; `baryRef` vs raw +0.13322 pp [−0.13084,+0.37442]; 0/2,784 flips | Borderline mean-null support; `baryRef` non-regression inconclusive; not promoted |
| W146 fixed distinct weights vs fresh 20-null block | scan −0.18344 mm [−0.32011,−0.05107]; whole −0.15433 mm; nose −0.21876 mm; `refRatio` −0.29844 pp | vs fresh mean null scan −0.12685 mm [−0.24926,−0.00629]; `baryRef` vs raw +0.13322 pp [−0.13084,+0.37442]; 0/5,104 flips | Scan gain replicated; strict gate still fails on inconclusive `baryRef` |
| W147 ratio-component attribution | scan −0.18344 mm [−0.32074,−0.05036]; denominator edge +0.32737 mm [+0.26263,+0.39216]; numerator +0.03646 mm [−0.06809,+0.13552] | signed log-ratio residual −0.00773 [−0.01050,−0.00514]; `baryRef` APE +0.13322 pp [−0.13076,+0.37211]; 0/464 flips | Denominator correction is systematic; absolute ratio gate remains inconclusive; diagnostic only |

| W148 signed-error direction diagnostic | 152 raw-overestimate subjects: `baryRef` APE −0.338 pp [−0.696,−0.031], scan −0.074 mm [−0.225,+0.083] | 80 raw-underestimate subjects: `baryRef` APE +1.029 pp [+0.731,+1.334], scan −0.391 mm [−0.655,−0.150]; 0/464 flips | Opposing absolute ratio outcomes explain aggregate uncertainty; target sign is diagnostic only |

| W149 guarded-label sign classifier | OOF AUC 0.6219 [0.5418,0.7027]; balanced accuracy 0.6095 [0.5437,0.6744] | 999-permutation p=0.008; Brier 0.2432; zero flips in guarded labels | Moderate above-chance input-only signal; not an accuracy or promotion result |

| W150 frozen 0.5 OOF route | scan −0.08088 mm [−0.14508,−0.02006]; whole −0.06290 mm; nose −0.10626 mm | `refRatio` −0.06692 pp [−0.22850,+0.09645]; `baryRef` +0.04257 pp [−0.10060,+0.19331]; 0/696 flips | Scan gain retained; ratio gate inconclusive; not promoted |
| W151 fixed route thresholds | 0.50: scan −0.08088 mm [−0.14508,−0.02006], weighted 129/232; 0.65: −0.02968 [−0.06823,+0.00115], weighted 41/232; 0.80: 0.00000, weighted 0/232 | all thresholds: ratio CIs do not establish both gates; 0/1,160 flips | No threshold selected; routing branch closed |

W151 closes the fixed-threshold routing branch without promotion. W152's archive-aware correction found 37,270 staged RGB members inside 13 TARs (no payload extraction or download); the first loose-file-only count was incomplete. W153 now tests a frozen submodular five-view selector against W92/W123 coverage policies. This remains fixed-rig coverage research, not reconstruction or handheld evidence. RDF-11 and established physical-scan external cohorts remain closed. See [`W152_REPORT.md`](W152_REPORT.md), [`W153_PROTOCOL.md`](W153_PROTOCOL.md), and [`OBJECTIVE_REQUIREMENTS_AUDIT_W152.md`](OBJECTIVE_REQUIREMENTS_AUDIT_W152.md).

| Method | RDF-232 OOF | RDF-11 locked | AST-Face | 3dMDLab | Multiface | Pan Shot | Triangle flips | Evidence status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| B0 | — | — | — | — | — | — | — | Per-metric B0 rows are in source reports; not one pooled score |
| CGF-v9.1 | — | 5.803 / 2.146 / 4.932 mm | 4.845 / 1.989 mm | 6.982% / 6.756 %IWD | 11.272% | 14.519% | 0 | Existing v11.1 champion-challenger table |
| CGF-v11 | — | 6.185 / 2.953 / 5.140 mm | 3.351 / 1.961 mm | 6.743% / 6.864 %IWD | 11.639% (`11.019%` baryRef) | 14.532% | 0 | Verified in `cgf_v11_summary.json` |
| CGF-v11.1 | 6.188 / 2.713 / 4.959 mm (5-fold CV) | 6.439 / 2.605 / 5.323 mm | 3.280 / 1.934 mm | 6.780% / 6.869 %IWD | 10.604% (`10.019%` baryRef) | 14.550% | 0 | Existing L4 log and summary; composite 5.8494 |
| CGF-v11.2 | 5.518 / 2.190 / 4.507 mm (5-fold CV) | 5.681 / 2.334 / 4.833 mm | 3.390 / 1.888 mm | 6.923% / 6.830 %IWD | 9.961% (`9.332%` baryRef) | 14.605% | 0 | Existing L4 champion; composite 5.7543 |
| CGF-v11.3 | 5.572 / 2.233 / 4.502 mm (5-fold CV) | 5.842 / 2.030 / 5.090 mm | 3.482 / 1.875 mm | 6.701% / 6.862 %IWD | 10.601% (`10.105%` baryRef) | 14.505% | 0 | Composite 5.8317; not promoted over v11.2 |
| W95 DenseMarks teacher feasibility | 195/195 images inferred; anchor error 0.04256 vs shuffled 0.29427 L2 | — | — | — | — | — | — | L4; 13 external validation subjects; aligned-minus-shuffled −0.25172 (95% CI [−0.25727, −0.24648]); learned anchor convention only; no reconstruction claim |
| W3 SH9 residual (historical) | −0.144 / −0.129 / −0.340 mm vs fold-local v9 raw | −0.171 / −0.147 / −0.371 mm vs fold-local v9 raw | — | — | — | — | 0 retained | RDF-232 OOF / locked RDF-11; useful but not current-v11.2 baseline; W98 deranged null matches scan gain |
| W99 train-fold mean residual | −0.222 / −0.245 / −0.472 mm vs fold-local v9 raw | — | — | `refRatio` −1.143 pp; `baryRef` −0.229 pp vs raw | matched SH9 is +0.132 mm scan RMS vs mean-only (CI [+0.108,+0.156]) | — | 0 retained | L4; 232 RDF-232 OOF subjects; photo-specific attribution unsupported; v9 baseline only; see W99 report |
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
| W70 local-burst landmark consensus | local −0.385 / −0.319 / −0.420 mm vs raw; scan CI [−0.610, −0.244] | — | — | — | `refRatio` APE −0.049 pp (CI crosses 0); `baryRef` −0.232 pp (CI crosses 0) | — | 0 retained | L4, 232 subjects, 10k paired bootstrap; local beat nonlocal scan RMS by 0.167 mm, but support only 29.91% vs 90% gate; no promotion; synthetic fixed-photo sweep |
| W71 wider local temporal window | −0.539 / −0.419 / −0.664 mm vs raw; scan CI [−0.883, −0.466] | — | — | — | `refRatio` APE −0.083 pp (CI crosses 0); `baryRef` −0.291 pp (CI crosses 0) | — | 0 retained | L4, 232 subjects, 10k paired bootstrap; scan beats W70 by 0.244 mm and nonlocal by 0.449 mm; support 35.34% (<90%); no promotion; synthetic fixed-photo sweep |
| W72 wider yaw tolerance | −0.801 / −0.541 / −0.982 mm vs raw; scan CI [−1.237, −0.728] | — | — | — | `refRatio` APE +0.119 pp (CI crosses 0); `baryRef` −0.112 pp (CI crosses 0) | — | 0 retained | L4, 232 subjects, 10k paired bootstrap; scan beats W71 by 0.318 mm and nonlocal by 0.599 mm; support 56.72% (<90%); no promotion; synthetic fixed-photo sweep |
| W73 further yaw tolerance | −0.669 / −0.394 / −0.838 mm vs raw; scan CI [−1.117, −0.558] | — | — | — | `refRatio` APE +0.399 pp (CI crosses 0); `baryRef` +0.012 pp (CI crosses 0) | — | 0 retained | L4, 232 subjects, 10k paired bootstrap; support 72.84% (<90%); scan vs W72 +0.144 mm CI crosses 0 and whole/nose regress; no promotion; synthetic fixed-photo sweep |
| W74 wider temporal radius | −0.806 / −0.510 / −1.121 mm vs raw; scan CI [−1.419, −0.813] | — | — | — | `refRatio` APE +0.592 pp (CI crosses 0); `baryRef` +0.101 pp (CI crosses 0) | — | 0 retained | L4, 232 subjects, 10k paired bootstrap; scan beats W73 by 0.283 mm and nonlocal by 0.615 mm; support 78.10% (<90%); W72 diff inconclusive; no promotion; synthetic fixed-photo sweep |
| W75 radius twelve at 25° yaw | −0.806 / −0.510 / −1.121 mm vs raw; scan CI [−1.418, −0.822] | — | — | — | `refRatio` APE +0.592 pp (CI crosses 0); `baryRef` +0.101 pp (CI crosses 0) | — | 0 retained | L4, 232 subjects, 10k paired bootstrap; identical to W74 radius 8 on all endpoints; support 78.10% (<90%); no promotion; synthetic fixed-photo sweep |
| W76 radius eight, 35° yaw | −0.883 / −0.581 / −1.198 mm vs raw; scan CI [−1.508, −0.886] | — | — | — | `refRatio` APE +0.704 pp (CI [+0.049, +1.376]); `baryRef` −0.141 pp (CI crosses 0) | — | 0 retained | L4, 232 subjects, 10k paired bootstrap; scan vs W74 −0.078 mm CI crosses 0; support 89.57% (<90%); no promotion; synthetic fixed-photo sweep |

Metric triplets in millimeters are whole-face / nose / 5,023-vertex scan RMS where that report defines them. Other cohorts use their separately declared metrics. Do not pool metrics across cohorts. Fill cells only from traceable artifacts with definitions, evaluated subject counts, and uncertainty. Promotion requires prespecified paired-subject evidence and zero flips.

| W77 radius eight, 40° yaw | −1.011 / −0.644 / −1.353 mm vs raw; scan CI [−1.668, −1.034] | — | — | — | `refRatio` APE +0.693 pp (CI [+0.046, +1.360]); `baryRef` −0.141 pp (CI crosses 0) | — | 0 retained | L4, 232 subjects, 10k paired bootstrap; scan beats W74 by 0.232 mm and nonlocal by 0.371 mm; support 92.84%; ratio gate failed; no promotion; synthetic fixed-photo sweep |
| W78 ratio-anchor holdout | −1.069 / −0.844 / −1.427 mm vs raw; scan CI [−1.738, −1.107] | — | — | — | `refRatio` APE +1.484 pp (CI [+0.811, +2.168]); `baryRef` +1.031 pp (CI [+0.451, +1.623]) | — | 0 retained | L4, 232 subjects, 10k paired bootstrap; ratio anchors worsened ratios vs W77; support 92.84%; shuffled residual null also improved scan vs raw; rejected; synthetic fixed-photo sweep |
| W79 three-scale landmark TTA | +0.008 / −0.004 / +0.014 mm vs raw; scan CI [−0.080, +0.106] | — | — | — | `refRatio` APE −0.130 pp (CI crosses 0); `baryRef` −0.066 pp (CI crosses 0) | — | 0 retained | L4, 232 subjects, 10k paired bootstrap; 97.76% full-scale detection; no scan gain vs raw or shuffled null; whole/nose noninferiority gate narrowly failed; no promotion; synthetic fixed-photo sweep |
| W80 flip-equivariant TTA | -0.034 / -0.071 / -0.055 mm vs raw; scan CI [-0.151, +0.039] | -- | -- | -- | refRatio APE +0.084 pp (CI crosses 0); baryRef -0.079 pp (CI crosses 0) | -- | 0 retained | L4, 232 subjects, 10k paired bootstrap; 98.88% flip detections; scan gain CI crosses zero, +0.927 mm worse than nonlocal; canonical map exact; rejected; synthetic fixed-photo sweep |
| W81 epipolar denoising | +0.016 / +0.021 / +0.025 mm vs raw; scan CI [-0.023, +0.074] | -- | -- | -- | refRatio APE +0.040 pp; baryRef APE +0.062 pp (CI [+0.006, +0.133]) | -- | 0 retained | L4, 232 subjects, 10k bootstrap; pair coverage invalidated because each five-slot set repeated source photos; +1.006 mm vs nonlocal; rejected |
| W82 distinct-source epipolar denoising | -0.009 / -0.008 / -0.016 mm vs raw; scan CI [-0.072, +0.038] | -- | -- | -- | refRatio APE -0.102 pp; baryRef -0.057 pp (CIs cross/meet 0) | -- | 0 retained | L4; five unique sources per subject; all 2,320 pair fits passed held-out gate; no scan gain vs raw or shuffled; +0.319 mm worse than nonlocal; rejected |
| W83 yaw-quantile vs one random distinct-source selector | +0.091 / +0.038 / +0.181 mm yaw-minus-random; scan CI [+0.010,+0.356] | -- | -- | -- | refRatio APE +0.036 pp; baryRef +0.343 pp (CIs cross 0) | -- | 0 retained | L4, 232 subjects, 10k paired bootstrap; five unique photos in both arms; scan favored this random draw; whole/nose noninferiority and ratio gates failed; random seed variability unmeasured; rejected; synthetic fixed-photo sweep |
| W84 five-seed random distinct selector sensitivity | +0.095 / +0.050 / +0.167 mm yaw-minus-random-mean; scan CI [+0.031,+0.304] | -- | -- | -- | refRatio APE +0.083 pp; baryRef +0.235 pp (CIs cross 0) | -- | 0 retained | L4, 232 subjects, five random seeds per subject, 10k paired bootstrap; all five random draws had lower mean scan RMS than yaw (3/5 per-seed CIs exclude zero); 0 flips/1,392 meshes; fixed-photo replay; rejects yaw selector, random policy still needs real and external validation |
| W85 image-only within-source quality score | +0.059 / +0.060 / +0.052 mm image-only-minus-sequence-aware; scan CI [-0.028,+0.134] | -- | -- | -- | refRatio APE -0.035 pp; baryRef +0.074 pp (CIs cross 0) | -- | 0 retained | L4, 232 subjects, same five source IDs in both arms; 778/1,160 frame instances changed; whole/nose RMSE regressed with CIs above zero; scan inconclusive; 0 flips/464 meshes; synthetic fixed-photo replay; no promotion |
| W86 image-only component ablation | sharpness +0.0610 / +0.0554 / +0.0661 mm; eye openness +0.0630 / +0.0572 / +0.0576 mm; combined +0.0592 / +0.0602 / +0.0521 mm vs sequence-aware | — | — | — | Eye-only refRatio/baryRef APE −0.737/−0.393 pp (CIs below 0); combined ratio CIs cross 0 | 0 retained | L4, 232 subjects, 10k paired bootstrap, zero flips across 928 meshes; sharpness scan regression significant, other scan CIs cross 0; no promotion; synthetic fixed-photo replay |
| W88 leakage-free image-quality ablation | sharpness +0.0626 / +0.0717 / +0.0700 mm; eye openness +0.0581 / +0.0718 / +0.0493 mm; combined +0.0634 / +0.0817 / +0.0595 mm vs neutral baseline | — | — | — | Eye-only refRatio/baryRef APE −0.671/−0.358 pp (both CIs below 0); other arms ratio CIs cross 0 | 0 retained | L4, 232 subjects, 10k paired bootstrap; 5 distinct fixed sources per subject; zero flips across 928 meshes; no geometry win; synthetic fixed-photo replay; no promotion |

## Capture coverage evidence (separate endpoint; not a reconstruction leaderboard score)

W92 on 13 RealDenseFace-Ava256 validation identities passed the detection-support gate (776/777 frames, 99.87%). Five image-only landmark-yaw quantiles reduced the post-selection maximum circular camera azimuth gap by 17.44° versus ten random five-view draws (95% paired subject-bootstrap CI [−19.14°, −15.82°]). The yaw-selected absolute gap was still 261.21° on average, leaving a large blind sector. No geometry was reconstructed or scored; no production policy is promoted. See [`W92_REPORT.md`](W92_REPORT.md).

W93 source/runtime audit: the Colab worker has Node/Vite, but lacks the exact CGF production runtime and v11.2 weights from this checkout. The RealDenseFace validation NPZ has fitted FLAME vertices but no triangles, and its notice says FLAME topology is a separately licensed dependency. No surface-accuracy result is available; see [`W93_REPORT.md`](W93_REPORT.md).

## Latest current-baseline wave

W100 reproduced exact v11.2 RDF-232 OOF at 5.518/2.190/4.507 mm with zero flips. W101 found transferred W3 corrections lower scan RMS but regress nose RMSE. W102's frozen non-nasal mean-only correction lowered scan RMS by 0.377 mm (95% CI [−0.405, −0.348]), kept nose RMSE exactly fixed, improved whole RMSE and `refRatio`, and retained zero flips. It is nominated for one locked RDF-11 check; no external or production claim yet.

| Method | RDF-232 OOF vs exact v11.2 | RDF-11 locked | AST-Face | 3dMDLab | Multiface | Pan Shot | Flips | Evidence |
|---|---|---|---|---|---|---|---:|---|
| W102 non-nasal mean-only transfer | whole −0.069 mm; nose 0.000 mm; scan −0.377 mm; `refRatio` APE −0.704 pp; `baryRef` −0.023 pp (CI crosses 0) | pending | — | — | — | — | 0 | 232 subjects; 10k paired bootstrap; nasal vertices held fixed; dev gate passed, not promoted |

## Latest current-baseline wave

W100 reproduced exact v11.2 RDF-232 OOF at 5.518/2.190/4.507 mm with zero flips. W101 found transferred W3 corrections lower scan RMS but regress nose RMSE. W102's frozen non-nasal mean-only correction lowered scan RMS by 0.377 mm (95% CI [−0.405, −0.348]), kept nose RMSE exactly fixed, improved whole RMSE and `refRatio`, and retained zero flips. W103 confirmed scan and `refRatio` gains on locked RDF-11 with fixed nose and zero flips. W104 then found significant AST-Face whole and Pan Shot ratio regressions, so the external gate failed. No production promotion.

W105 did not evaluate reconstruction accuracy. Its metadata-only public benchmark scout found no newly cleared independent surface cohort: HSRD-100's manifest has no usable per-file sizes, Multi4D metadata returned 401, RealDenseFace is previously used and lacks physical-scan truth for this protocol, and Pixel3DMM is a single-image FLAME method. No dataset payload or model weights were downloaded. See [`W105_REPORT.md`](W105_REPORT.md).

| Method | RDF-232 OOF vs exact v11.2 | RDF-11 locked | AST-Face | 3dMDLab | Multiface | Pan Shot | Flips | Evidence |
|---|---|---|---|---|---|---|---:|---|
| W102 non-nasal mean-only transfer | whole −0.069 mm; nose 0.000 mm; scan −0.377 mm; `refRatio` APE −0.704 pp | scan −0.355 mm; `refRatio` −0.996 pp; whole CI crosses 0 | whole +0.239 mm [CI +0.205,+0.272]; nose 0.000 | ratio −0.747 pp [CI −1.198,−0.176]; nasal IWD +0.017 pp (CI crosses 0) | `refRatio` −0.788 pp (CI crosses 0); baryRef −0.511 pp (CI crosses 0) | ratio +0.739 pp [CI +0.245,+1.093] | 0 | external gate failed; not promoted; W102-W104 reports |

## W108 model execution feasibility (not an accuracy leaderboard row)

Face Anything completed joint five-view inference at 504 px on one HSRD identity on Colab L4. Peak allocated/reserved VRAM was 9.15/12.32 GiB. Depth and canonical coordinates were finite across all pixels; predicted camera rotations were numerically valid. No scan was scored, so this is excluded from reconstruction rankings. Mask coverage and pose translation diagnostics require follow-up. CC BY-NC checkpoint is research-only. See [`W108_REPORT.md`](W108_REPORT.md).

## W109–W115 metric-depth transfer (separate endpoint; not a CGF ranking row)

W115 evaluated Face Anything against XMP-projected HSRD LOD2 depth for nine identity-disjoint subjects, with exactly five RGB-only views per subject. The authoritative Brown3 rerun gives joint five-view minus independent per-view RMSE +0.0788 m (95% paired identity bootstrap CI [+0.0429,+0.1158]); AbsRel +0.0347 [+0.0189,+0.0512]. Joint depth was worse on 8/9 subjects. W116 Brown3 confirmed zero scan-raster support in 10/45 views, including identities with only 2/5, 3/5, and 1/5 supported views. The identity-shuffled anchor control was inconclusive (n=7). This is not the CGF 5,023-point scan RMS, does not include triangle flips, and cannot be pooled with the rows above. No HSRD tuning or production promotion. Earlier W115 zero-distortion scores are superseded. See [`W115_REPORT.md`](W115_REPORT.md), [`W116_REPORT.md`](W116_REPORT.md), and [`W122_REPORT.md`](W122_REPORT.md).

W117's Brown3 rerun found that, in those ten unsupported views, the nearest projected scan vertex was a median 307.4 source-image px from the frozen crop; nine full-mesh bounding boxes overlapped the crop even though no vertex or rasterized triangle did. Earlier zero-distortion values are superseded. This is support forensics only and does not alter W115 scores.

W118's Brown3 RGB head-box comparison had only 18/45 MediaPipe Pose detections on the tight frozen crops. Among those 18 matches, median center distance was 508.4 px and median IoU was 0.125. This diagnostic does not change W115 metrics or enter the CGF ranking.

W119's Brown3 face-specific MediaPipe Face Landmarker detected 26/45 crops (versus 18/45 for Pose). On those 26 scan-proxy pairs, median center distance was 584.1 px and median IoU 0.251. This does not change W115 metrics or enter the CGF ranking.

W120 detected 21/45 original selected photos, below the 26/45 frozen-crop detections. All 21 detected source boxes had their centers inside the frozen crop. Under Brown3, the 21 scan-proxy pairs had median IoU 0.284 and center distance 581.0 px. This remains a separate diagnostic only.

W121's six-axis comparison with Brown3 still places +Z closest to the frozen RGB face boxes (21 comparable views, median IoU 0.284, center gap 581.0 px); the other signed axes have zero median IoU. This remains an exploratory proxy comparison. W122 found that every selected HSRD XMP specifies Brown3; applying it changed raster pixel counts in 33/45 views. The zero-support count stayed at ten. All W115–W121 scan projections now use Brown3. See [`W121_REPORT.md`](W121_REPORT.md) and [`W122_REPORT.md`](W122_REPORT.md).

## W154 preregistration (result pending)

No metrics yet. W154 will compare frozen W153 quality-weighted facility selection to W70 uniform selection and a within-subject shuffled-quality null on 232 RDF-232 development subjects, using the same exact FusionShape + 5,023-vertex scan scorer. Colab L4 execution pending. Synthetic fixed-photo trajectory only; no promotion claim. See [`W154_PROTOCOL.md`](W154_PROTOCOL.md).

| W154 frozen facility selector | −0.154 mm scan vs uniform [CI −0.362,+0.050]; −0.043 vs shuffled-quality [−0.158,+0.067] | — | — | — | — | — | 0/1,160 | 232 RDF-232 dev subjects, L4, 10k paired bootstrap; strict gate failed (whole/nose CI upper +0.074/+0.299 mm). Uniform arm used mean 3.02 distinct original photos vs facility/null 4.99; clean quality-weight contrast inconclusive. No promotion. [`W154_REPORT.md`](W154_REPORT.md) |

W155 is an asset/input-contract feasibility scout for DAViD normals. No model download or accuracy result yet; see [`LITERATURE_SCOUT_W155_2026-12-29.md`](LITERATURE_SCOUT_W155_2026-12-29.md).

W155 asset/input-contract audit: no exact DAViD or Skullptor checkpoint was staged; no downloads, inference, or accuracy metrics. Face Studio has landmark-derived per-view rotations that may align single-view normals, but DAViD axis convention remains open. See [`LITERATURE_SCOUT_W155_2026-12-29.md`](LITERATURE_SCOUT_W155_2026-12-29.md).

W155 stage 1 is preregistered as one-image CUDA inference feasibility only. No model has been downloaded yet and no accuracy metric is available. See [`W155_PROTOCOL.md`](W155_PROTOCOL.md).

W155 DAViD Base one-image CUDA feasibility: passed on L4, finite 512x512 normal output, 1.280 s first call. This is not a reconstruction or normal-accuracy score. Model remained on Colab ephemeral storage. [`W155_REPORT.md`](W155_REPORT.md)

W156 is preregistered to test landmark-pose canonical normal consistency against raw and shuffled-rotation controls; no scan endpoint. [`W156_PROTOCOL.md`](W156_PROTOCOL.md)


## W155 - DAViD runtime feasibility (not a geometry leaderboard row)

Official DAViD Base: one-image CUDA inference passed on Colab L4; finite normal tensor, 1.280 s first call. Model remained on Colab ephemeral storage. No accuracy claim. [`W155_REPORT.md`](W155_REPORT.md)

## W156 - DAViD pose-normal consistency (failed; conditional axis convention)

| Method | Mean angular disagreement | Paired contrast, 95% CI | Subjects / support | Gate | Evidence |
|---|---:|---:|---:|---|---|
| Raw camera-frame normals | 40.448° | — | 232; all five photos and 468 samples | Reference | [`W156_REPORT.md`](W156_REPORT.md) |
| Landmark-pose canonicalized | 68.327° | +9.155° vs shuffled [+8.512,+9.790]; +27.879° vs raw [+27.309,+28.443] | 232; 10,000 bootstrap draws | Failed; more disagreement, and axis mapping is unverified | [`W156_REPORT.md`](W156_REPORT.md) |
| Shuffled landmark rotations | 59.171° | — | 232; paired by subject | Null control | [`W156_REPORT.md`](W156_REPORT.md) |

W157 official source audit found DAViD does not define an output coordinate contract sufficient to resolve the assumed mapping. No scan evaluation or promotion. [`W157_REPORT.md`](W157_REPORT.md)


## W158 - Pixel3DMM one-image L4 feasibility (passed; not a geometry leaderboard row)

One-image runtime feasibility passed on L4: official 1,469,022,184-byte checkpoint, verified SHA-256, finite `(1,1,3,512,512)` output, 0.408 s two-pass inference. Direct resize/all-foreground input is a smoke-only preprocessing path; no accuracy claim. Checkpoint remained in Colab ephemeral storage. [`W158_REPORT.md`](W158_REPORT.md)

## W159 - Pixel3DMM five-view consistency (passed; not a geometry leaderboard row)

On L4, all 232 subjects had five views and 468 samples per view. Matched landmark disagreement was 28.441° versus 54.352° for the per-view landmark-index shuffle. Matched-minus-shuffle was −25.911° [95% CI −26.408,−25.417]; matched-minus-W156 raw was −12.007° [−12.475,−11.540]; matched-minus-W156 assumed-canonical was −39.886° [−40.635,−39.132]. Mean within-view RMS direction dispersion was 41.630°; all preregistered consistency gates passed. This is a consistency result under a Face Studio crop adaptation, not normal or scan accuracy; it is not comparable as a validated DAViD ranking because W156's axis convention is undocumented. No scan endpoint or production change. [`W159_REPORT.md`](W159_REPORT.md)

## W160 - UVFaceFusion five-view compatibility (passed; not a geometry leaderboard row)

On L4, all ten prespecified exact five-view subjects completed with finite coordinates, valid faces, and shared 6,986-vertex / 13,632-triangle topology. Peak observed GPU memory was 10,810 MiB; runtime 280.35 seconds. This is compatibility only; no scan metric or leaderboard score. Five-view transfer is outside the paper's reported configurations, and separate fusion-checkpoint terms were not found. [`W160_REPORT.md`](W160_REPORT.md)
