# W98 protocol: SH9 photometric feature derangement null

## Question and hypothesis

Does the W3 SH9/photo residual mapper improve RDF-232 out-of-fold surface error because each subject's five-view photometric features are matched to that subject's geometry residual, or would equally distributed but subject-mismatched photometric features yield the same gain?

The falsification hypothesis is that correct feature/residual pairing beats a five-replicate subject-deranged null on the exact 5,023-triangle scan RMS, while retaining W3's zero-flip and whole/nose/ratio guardrails.

## Locked data and fold procedure

- Use only the existing RDF-232 five-fold subject-group OOF predictions, SH9 feature cache, geometric target cache, and registered scan cache. RDF-11 remains unopened; no external cohort is used.
- Freeze the W3 outer-fold choices: `(ridge, gamma, screened beta)` = `(.1,1,.05)`, `(.1,1,.05)`, `(.01,1,.05)`, `(.01,1,.05)`, `(.1,1,.05)` for folds 0–4. Do not select or retune on W98 outcomes.
- For each outer fold, fit the matched model only on the other four folds. For each of five null replicates, deterministically derange whole subject feature maps in both the training and held-out partitions; keep residual targets and scan targets attached to their original subjects. Reject any permutation with a fixed point.
- Apply the same screened graph operator, per-vertex 0.15 cm proposal bound, and topology guard to matched and null corrections. The reconstructor still consumes exactly five uncalibrated RGB views through the frozen OOF baseline; no calibration or camera identity enters the feature model.

## Outcomes and inference

Report candidate-minus-raw, candidate-minus-mean-null, and mean-null-minus-raw paired per-subject differences for whole-face RMSE, nose RMSE, exact prediction-to-5,023-triangle scan RMS, `refRatio` APE, and `baryRef` APE. Use 10,000 paired subject bootstrap resamples with seed 20261298. Average the five null metric replicates within subject before comparing to the matched candidate. Report per-fold choice provenance, null seeds, proposal and retained flips, and full per-subject scan deltas.

Signal support requires the candidate to beat raw and the mean subject-deranged null on scan RMS with paired 95% interval upper bounds below zero, retain zero flips, and avoid a clear whole/nose/ratio regression. Any failure means the previous SH9 gain cannot be attributed to correctly paired subject-level photometric information under this falsification test. No production promotion is allowed in W98.

## Execution and limits

Run on the Colab Pro NVIDIA L4 via `research/colab_bridge.py` with `agent2_` job ID. Only compact JSON is collected. The local/Drive feature cache is already present (W97 inventory); W98 does not stage new images or weights. This experiment does not validate transfer to external cohorts or claim illumination-invariant photometric stereo.
