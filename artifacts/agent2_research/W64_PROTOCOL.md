# W64 nested iris residual policy protocol (locked before run)

- **Question:** can a fixed, label-free iris/perspective residual correction improve CGF v11.2 without degrading whole-face or nose error?
- **Baseline:** a new v11.2 architecture fit that excludes each outer RDF-232 test fold; five uncalibrated original RGB views, same fold preprocessing and scan targets.
- **Factor:** one global alpha from {0, 0.25, 0.5}, selected only by four-fold subject-disjoint inner OOF outcomes inside each outer training fold. The correction is the already frozen W60 inference-only output from original five 478-point inputs; no target labels are used to create it.
- **Selection rule:** retain candidates with mean whole and nose change each <= +0.05 mm relative to inner-fold v11.2; among them minimize exact 5,023-vertex scan RMS. Fall back to alpha=0 if none qualify.
- **Outer evaluation:** 5x4 nested RDF-232 GroupKFold; 20 inner fits plus 5 outer refits. Compare selected policy against the same outer model at alpha=0. Report exact scan RMS, whole, nose, refRatio, baryRef, tgtRatio, paired 10,000-subject bootstrap CIs, selected-alpha counts, per-fold outcomes, and a shuffled residual-to-subject control.
- **Integrity gates:** verify 232 unique subjects, exact W60 B0 parity, subject-disjoint train/test indices, NVIDIA L4, and zero retained triangle flips for every baseline/candidate/control mesh. RDF-11 and external cohorts remain untouched.
- **Failure/stop conditions:** abort on cache/identity mismatch, any retained flip, non-L4 execution, invalid sample order, or missing frozen W60 correction. Do not promote based on inner-fold results.
- **Compute budget:** 25 v11.2 fits on Colab L4; one job; preserve fold-level stdout progress and one result JSON. No dataset download or checkpoint collection.
- **Status:** protocol written before submission; no W64 outputs have been inspected.
