# W104 protocol: frozen W102 correction on the authorized external suite

**Status: completed.** The frozen transfer failed the external gate: AST-Face whole RMSE and Pan Shot ratio MAPE significantly regressed. 3dMDLab ratio improved; other cohort intervals were mixed/inconclusive. Zero flips throughout. See [`W104_REPORT.md`](W104_REPORT.md).

## Question

Does the frozen W102 non-nasal mean-only correction preserve its geometry and measurement behavior on the authorized external cohorts available in the existing sealed evaluation bundle?

## Frozen procedure

- Reuse the exact W100 CGF-v11.2 all-training checkpoint and the single W102 correction computed from RDF-232 W3 OOF residuals. Do not refit, tune, or alter the beta 0.05 screen, 0.15 cm cap, `region_labels == 3` zero-support mask, or topology guard.
- Open the existing sealed external evaluation bundle once, only after W102 passed RDF-232 OOF and locked RDF-11 gates. Run exact v11.2 inference, then score both baseline and frozen correction on the external cohorts and endpoints already defined by the repository's v11.2 evaluator: AST-Face whole/nose geometry, 3dMDLab ratio and nasal ROI surface metric, Multiface ratio and barycentric ratio, and Pan Shot ratio.
- Report cohort sizes, paired per-subject deltas and 10,000 paired bootstrap intervals where endpoint definitions support them, all topology flips, source/checkpoint hashes, and missingness. Do not pool distinct metrics across cohorts.
- No model or correction fitting may use external targets. No production source or weights are changed.

## Decision

Report each external endpoint independently. Any regression or missing cohort is explicit. Results are a zero-shot transfer check on these cohorts, not a general population or production claim.
