# W103 protocol: single locked RDF-11 evaluation of W102

**Status: completed.** Exact scan RMS improved by 0.355 mm [−0.481, −0.223], `refRatio` APE improved by 0.996 pp [−1.326, −0.542], nose RMSE stayed exactly fixed, and flips remained zero. Whole-face and `baryRef` intervals cross zero. See [`W103_REPORT.md`](W103_REPORT.md).

## Question

Does the frozen W102 non-nasal mean-only correction improve locked RDF-11 predictions from the exact full CGF-v11.2 checkpoint without changing nasal vertices or causing triangle flips?

## Frozen procedure

- Load the exact all-232-subject CGF-v11.2 checkpoint produced by the W100 development run and the existing RDF geometric/scan cache. Do not load, enumerate, or open `sealed_blind_vault.npz` or any external cohort.
- Fit one mean residual from all 232 W3 RDF-232 OOF raw predictions and geometric targets. Apply the already frozen beta 0.05 screened operator, 0.15 cm per-vertex cap, and zero support on `region_labels == 3`; transfer the fixed mesh delta to RDF-11 v11.2 predictions and use the exact topology guard.
- Compare v11.2 and corrected meshes using whole/nose RMSE, exact 5,023-triangle scan RMS, `refRatio` APE, and `baryRef` APE. Report paired 10,000-subject-bootstrap intervals, all 11 per-subject metrics, checkpoint/input hashes, and flip counts.
- The candidate and hyperparameters are frozen from W102. This is the single locked check; do not tune after observing RDF-11.

## Decision

Require zero flips and no nose regression. Report every endpoint even if mixed. A pass would support only the one locked RDF-11 cohort; independent external validation is still required before any generalization or production claim.
