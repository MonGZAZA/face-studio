# W144 protocol: distinct-view weighting with frozen ratio-anchor transfer

## Hypothesis

Combining W143's fixed cross-view-distinct input weights with W125's exact post-fusion transfer of the four raw ratio anchors may retain W143's scan gain while preventing a `baryRef` regression and beating the permuted-weight null.

## Frozen intervention

Recompute W143 weights exactly (`exp(+r / median(r))`, mean-one normalization, one [0.5, 2.0] clip; seed 2026143 for the within-subject null). Run the existing `fuseShape` path for weighted and permuted-weight inputs. Copy only raw-fusion vertices [129, 358, 133, 362] into each candidate mesh, then apply the frozen B0-relative topology guard. Also retain unanchored weighted and raw arms as controls. No target/scan data enters the intervention.

## Evaluation and gates

Use all 232 RDF-232 subjects, exact 5,023-triangle scan RMS, whole/nose error, `refRatio` and `baryRef` APE, and 10,000-resample paired subject bootstrap CIs. Compare anchored-weighted against raw, unanchored weighted, and anchored permuted-weight null. Require scan improvement over raw and null, noninferiority to W143 within 0.05 mm scan RMS, no significant whole/nose/ratio regression, and zero retained flips. Report every comparison regardless of pass/fail.

## Boundaries

Development-only. RDF-11 and all external cohorts remain closed. No production changes or promotion claim. Run on Colab Pro L4 through the bridge and collect result/progress JSON.

## Pre-wave literature and dataset scout

See [`LITERATURE_SCOUT_W144_2026-12-29.md`](LITERATURE_SCOUT_W144_2026-12-29.md). The scout found that recent face-specific MOCHI and FaceSnap depend on calibrated multi-camera capture, while MUSt3R matches uncalibrated inputs but is not face-specific metrology. Multi4D is 44 GB, research-only, and derived from already-used Multiface identities. None changes W144's frozen RDF-232 design or authorizes opening locked/external data.
