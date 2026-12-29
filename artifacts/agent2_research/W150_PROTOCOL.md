# W150 protocol: frozen OOF routing between raw and distinct-weighted fusion

## Question

Does routing each RDF-232 subject to raw or W143 distinct-weighted fusion using a frozen, subject-disjoint OOF probability preserve scan gains while preventing the sign-dependent `baryRef` tradeoff found in W148?

## Frozen routing rule

Recompute W149's exact five input-only features, guarded raw sign label, fixed `StandardScaler + LogisticRegression(C=1, class_weight='balanced', solver='lbfgs')`, and five-fold shuffled OOF predictions with seed 20261490. For each subject, route to the W143 distinct-weighted arm when its OOF probability of raw overestimation is `>= 0.5`; otherwise route to raw. No threshold fitting, model selection, extra feature, target-based routing, or arm blending. Topology-guard raw, weighted, and routed meshes with the same B0-relative guard.

## Evaluation and gates

Score raw, weighted, and routed arms on all 232 RDF-232 subjects and five views. Report exact 5,023-triangle scan RMS, whole/nose error, both ratio APEs, 10,000 paired subject-bootstrap CIs, route frequency, OOF classifier metrics, and retained triangle flips. Compare routed against raw and weighted. The unchanged strict gate against raw requires scan improvement, whole/nose noninferiority within 0.05 mm, both ratio APE CI upper bounds at or below zero, finite five-view inputs, and zero retained flips. Report all results even if the gate fails.

## Scope

Development-only internal OOF evaluation. RDF-11 and all external cohorts remain closed. Colab Pro NVIDIA L4 through the bridge. No production changes or promotion claim. The model's development OOF predictions are not independent locked validation.

## Motivation

W148 found opposite `baryRef` APE outcomes by the sign of raw ratio error. W149's corrected fixed input-only classifier predicted that sign above chance (AUC 0.622, permutation p=0.008), but only moderately. W150 measures the frozen routing policy's actual surface/ratio tradeoff without tuning. See [`W148_REPORT.md`](W148_REPORT.md) and [`W149_REPORT.md`](W149_REPORT.md).
