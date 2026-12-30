# W147 protocol: ratio-component attribution for distinct-view fusion

## Question

Which component of the barycentric ratio (`numerator` edge 129–358 or `denominator` edge 133–362) contributes to W143's unresolved `baryRef` non-regression interval, and how does that component movement relate to the exact-scan gain?

## Frozen comparison

Use only W124 cached raw inputs and the W146 fused outputs for the unchanged W143 distinct-weighted candidate. Compare raw and weighted meshes after the same B0-relative topology guard (`min_ratio=0.10`, 12 steps). Do not add an intervention or select subjects. Compute numerator/denominator edge lengths against the registered target mesh, signed log-ratio residual against the target-derived barycentric ratio, `baryRef` APE, and exact scan RMS on the 5,023-triangle registered scan.

## Statistics

Use all 232 RDF-232 subjects, paired 10,000-subject bootstrap CIs for candidate-minus-raw scan RMS, whole/nose error, both ratio APEs, each edge length and relative edge-length error, and signed log-ratio residual. Report the subject-level association between scan-RMS change and `baryRef` APE change with a paired subject bootstrap CI. Verify all five source views are finite and report zero retained triangle flips. This is a diagnostic decomposition; association does not establish causality or authorize a new candidate.

## Scope

RDF-232 development only. RDF-11 and all external cohorts remain closed. Use Colab Pro NVIDIA L4 through the bridge. No production changes or promotion claim. Inputs are W124's cached RDF-232 rows and the W146 fused artifact already present in the Colab workspace.

## Motivation

W146 found a repeated exact-surface gain against raw and a fresh 20-null block, but `baryRef` non-regression remained inconclusive. W147 diagnoses which ratio edge moves and whether the movement co-occurs with scan gains, without changing W143's candidate. See [`W146_REPORT.md`](W146_REPORT.md).
