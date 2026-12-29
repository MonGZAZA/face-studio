# W151 protocol: fixed OOF routing threshold sensitivity

## Question

How do fixed probability thresholds change route coverage and the surface/ratio tradeoff when routing between raw and W143 distinct-weighted fusion with W149's subject-disjoint OOF classifier?

## Frozen arms

Recompute W149's exact guarded label, five input-only features, `StandardScaler + LogisticRegression(C=1, class_weight='balanced', solver='lbfgs')`, and five-fold OOF probabilities with seed 20261490. Construct three routed arms: use weighted when the OOF overestimate probability is `>= 0.50`, `>= 0.65`, or `>= 0.80`; otherwise use raw. These thresholds are all fixed in advance. No thresholds are added or selected after results.

## Evaluation

Score raw, full distinct-weighted, and all three routed arms after the same B0-relative topology guard. For every routed threshold, report route count, exact 5,023-triangle scan RMS, whole/nose error, both ratio APEs, and paired 10,000-subject bootstrap CIs versus raw and weighted. Report all arms and the unchanged strict-gate outcome for each threshold. Verify five finite views and zero retained triangle flips across every arm. Treat the full curve as exploratory; no multiple-testing-adjusted promotion or threshold selection follows from it.

## Scope

RDF-232 internal OOF diagnostic only. RDF-11 and external cohorts remain closed. Use Colab Pro NVIDIA L4 through the bridge. No production changes or promotion claim.

## Motivation

W150's frozen 0.5 route kept a scan gain but left both ratio CIs crossing zero and lost some whole/nose gains versus full weighting. W151 measures three predeclared route coverages without choosing the best one. See [`W150_REPORT.md`](W150_REPORT.md).
