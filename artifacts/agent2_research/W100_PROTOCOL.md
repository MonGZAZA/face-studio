# W100 protocol: exact v11.2 RDF-232 OOF cache for challenger comparisons

**Status: completed.** See [`W100_REPORT.md`](W100_REPORT.md) for the L4 run, exact metrics, cache hash, and retry history.

## Question

Can the W3-era residual controls be evaluated against the exact current CGF-v11.2 five-fold subject-disjoint RDF-232 predictions rather than the fold-retrained v9 baseline?

## Frozen procedure

- Run the repository's existing `research/run_cgf_v11_2_dev.py` on Colab Pro NVIDIA L4 with its pinned seed and original five-fold subject grouping. Do not open the locked RDF-11 or external vault for this run.
- Preserve the existing model code, fold logic, training schedule, and prediction/topology guard. Add only an OOF prediction-cache write at the point all five folds have populated `oof_rdf`, before the script's separate all-data final-checkpoint training. Cache the subject IDs, targets, OOF v11.2 predictions, scan references, exact scan topology, fold IDs, seed, source-code hash, and input-cache hashes. Write atomically and record SHA-256.
- Score the saved OOF mesh against the existing whole-face, nose, and exact 5,023-triangle scan metrics with 10,000 paired subject bootstrap intervals and assert zero retained flips. Also report reference-ratio and barycentric-reference APE using existing definitions where available.
- Collect only the compact OOF cache and JSON summary to the local research artifact directory. Do not collect the full training checkpoint. Do not alter `src/**` or production model assets.

## Gate and interpretation

This wave's first deliverable is a reproducible exact-v11.2 OOF cache, not a claimed challenger win. W3's matched and mean-only candidates may be compared only if identity ordering, targets, topology, and fold mapping match exactly. A candidate must be scored paired to v11.2, retain zero flips, and pass the prespecified geometry and ratio gates before any claim. RDF-232 remains development data; the locked RDF-11 and external suite remain sealed for a later frozen candidate.

## Compute and storage

Use an `agent2_` job through `research/colab_bridge.py`, with `python -u`, `--wait`, and explicit collection globs. No new datasets or large checkpoints are to be copied to the local C: drive. Record the L4 worker health and job exit code.
