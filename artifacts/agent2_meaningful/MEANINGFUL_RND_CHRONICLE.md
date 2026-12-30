# Agent 2 Meaningful R&D Chronicle

**Updated:** 2026-12-31 (workspace local time)  
**Repository:** `D:\chom\face-studio`, branch `research`, HEAD `63c2688b2a2e6e44702bb2e6b80b2f7bca95c230`  
**Disposition:** Wrapped at M1 pre-holdout decision. No milestone is complete or promoted.

## Scope and integrity

- New work is confined to `scripts/agent2_meaningful/` and `artifacts/agent2_meaningful/`; the only pre-existing file updated for reporting is `artifacts/MASTER_PROGRESS_LOG.md`.
- The GNM v4 asset used by the harness is `artifacts/agent2_meaningful/gnm_v4/v4_0/gnm_head.npz`, 53,838,789 bytes, SHA-256 `89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44`. GLR-663 mapping comes from the GLR Large metadata (SHA-256 `6e3426d4e9d84eeef0fc6fd29b00ed01ce7ea57d7da85e729a00c16bf41102b2)).
- No `sealed_blind_vault.npz` reads occurred. Both loaders deny that path and synthetic result artifacts record `vault_reads: 0`.
- No files under `src/*`, `public/*`, or Agent 1 `research/cgf_v13_*` / `artifacts/cgf_v13_*` were changed by this work. No push or commit was made.
- Current verification: `python -m py_compile scripts/agent2_meaningful/gnm_synth_lab.py scripts/agent2_meaningful/m1_rdf_oof_once.py` completed successfully. The one-shot RDF result file does not exist, which confirms the holdout evaluator has not run.

## M1 — five-view expression neutralization

The synthetic generator makes a new subject per cryptographic seed, samples one 22–85 mm lens per subject, renders five mildly perturbed views, adds detector noise, and applies lower-face GNM expression modes 200–203. Expression coefficients are centered across views, so the estimated neutral face is the burst mean. This does not identify an expression shared by every view. The candidate estimates camera parameters from rigid upper-face correspondences and variable-projects expression. No learned parameters are used.

### Fresh spatial-256 synthetic results

| Batch | N | Baseline RMS | Candidate RMS | Paired change | Subjects improved |
|---|---:|---:|---:|---:|---:|
| Asymmetric transient expression | 100 | 1.934709 mm | 1.219310 mm | -0.715400 mm; 36.9771% reduction | 96/100 |
| Neutral control | 100 | 0.891851 mm | 0.890371 mm | -0.001479 mm candidate improvement | 6/100 |

Paired subject bootstrap (10,000 resamples, seed 20261230): expression delta 95% CI [-0.816035, -0.616827] mm; neutral delta 95% CI [-0.005140, +0.001810] mm. These batches meet the M1 synthetic expression and neutral-harm thresholds on spatial-256 anchors. Artifacts: `m1_gnm_synth_20261231_010323_b65bd6f2b31cc1da.json`, `m1_gnm_synth_20261231_010730_f821fa581a52dfa0.json`.

### Transfer check and stop decision

On the exact 663-point GLR topology, the deployable camera-estimated path did not meet the >35% expression criterion in exploratory batches: 100 subjects gave 23.206% reduction in an earlier estimator; later 10-subject batches gave 33.660–33.820%. The exact-camera oracle gave 62.445% on 20 subjects, but it receives synthetic camera truth and is not a deployable candidate. Results are available in the corresponding `m1_gnm_synth_*.json` files, including `m1_gnm_synth_20261231_004533_763a8b7b0a02563f.json`, `m1_gnm_synth_20261231_005029_56843fbedef23061.json`, and `m1_gnm_synth_20261231_003644_9de6436d0de2ad9b.json`.

Because the applicable GLR-663 candidate did not clear the synthetic criterion, the prescribed single RDF-232 OOF query was not made. Therefore there is **no actual scan-accuracy comparison against MediaPipe**, no train–OOF gap, and no RDF topology, shuffle, or RGB-off gate result from this workstream. The prepared one-shot evaluator is `scripts/agent2_meaningful/m1_rdf_oof_once.py`; running it would consume the single holdout query and is not justified by this candidate’s current synthetic transfer failure. The spatial-256 result must not be described as a real-scan improvement.

### Timing and complexity

| Item | Expression batch | Neutral batch |
|---|---:|---:|
| Wall clock | 323.69 s | 247.00 s |
| GPU VRAM | 0 MB | 0 MB |
| Learned parameter count | 0 | 0 |
| Candidate FP16 size | 0 KB (analytic solver) | 0 KB |
| Browser TypeScript runtime | Not measured | Not measured |

The earlier oracle and failed affine/joint attempts are exploratory falsifications; none is promoted. M1 remains incomplete.

## M2–M6

Not started. Occlusion robustness, wide-angle self-calibration, single-pass architecture compression, GLR model compression, and scan-rescan repeatability were not evaluated in this workstream. No claims are made for them.

