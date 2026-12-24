# Paper-readiness decision (research branch)

## Decision

The earlier RealDenseFace UV-origin results were withdrawn and partially
recomputed. Do not use old 16.823% / 7.663% comparisons or adaptation scores.
See `docs/REALDENSEFACE_ENDPOINT_MAPPING_AUDIT.md`.


The study can proceed without obtaining NoW, H3DS, FaceScape, or UEA. Those
datasets are useful future validation, but they are not required to finish a
bounded paper with the data already staged in this repository.

The paper should be framed as:

> **Scan-supervised nasal geometry and measurement correction for multi-view
> facial reconstruction, with explicit domain-shift analysis.**

This is a method-and-evaluation paper, not a claim of universal phone-photo
accuracy.

## Evidence that is already executable

| Question | Existing experiment | Result |
|---|---|---:|
| Does the original landmark pipeline have a measurable geometry error? | AST-Face subject-held-out landmark lift | 5.214 mm |
| Does scan-supervised shape correction improve geometry? | AST-Face learned correction | 1.616 mm (69.0% lower) |
| Does the correction improve ratios? | AST-Face five-photo ratio benchmark | 22.141% -> 5.015% MAPE |
| Is it competitive with an official multi-view model? | Frozen five-photo AST-Face | UVFaceFusion 6.565% MAPE; Face Studio 14.214% |
| Does a mesh-plus-tip correction improve multiple outcomes over UVFaceFusion? | Frozen composition on 96 AST registered meshes | Whole 4.376 mm, nose-12 3.659 mm, width/IOD MAPE 3.971%, length MAE 2.740 mm, height MAE 1.655 mm; paired 95% intervals favor candidate on all five |
| Does the composed correction transfer to registered scans? | RealDenseFace 11-subject validation intersection | Whole, nose-12, length and height improve over UVFaceFusion; ratio change unresolved; split heavily reused |
| Does calibration transfer automatically to real photos? | Pan Shot and Multiface cohorts | Mixed; domain transfer remains unreliable |
| Does the corrected RealDenseFace pilot support adaptation? | Corrected 13-subject LOSO and few-shot | No method beats raw UVFaceFusion with a clear interval; phone transfer remains poor |
| Is the improvement statistically supported? | Paired subject bootstrap intervals | AST improvement is supported; corrected RealDenseFace patch interval crosses zero |

## What to build next

1. Freeze the current five-photo manifest and subject splits; do not tune on the
   test subjects.
2. Use the reusable `src/research/fivePhotoEndpointCorrection.ts` model as the
   proposed method. Its input is the permutation-invariant cross-view residual
   summary; its output is four anatomical endpoint offsets.
3. Keep target adaptation in research. The corrected pilot does not show a
   consistent benefit over raw UVFaceFusion, so do not deploy the old
   intercept/full-head switch.
4. Report raw UVFaceFusion, AST-trained transfer, target-trained LOSO, and the
   local-patch ablation with paired intervals. Treat the corrected external
   pilot as exploratory and state that no candidate has a confirmed gain.
5. Add surface-distance and mesh-quality diagnostics to the final table, and
   keep the per-metric paired subject intervals. The current composed AST
   result has finite 468-vertex meshes, no degenerate triangles, and 15
   orientation reversals; report those with its accuracy gains.

## Claim boundary

Supported: the frozen local-shape plus tip-length composition improves all five
selected geometry/measurement outcomes over UVFaceFusion on the controlled AST
registered-mesh evaluation, with paired bootstrap intervals excluding zero.
Four outcomes improve on the reused RealDenseFace scan-validation split; its
ratio interval crosses zero and the candidate retains higher whole-mesh error
than Face Studio there. These are encouraging but not final independent-test
results.

Not supported: universal accuracy on arbitrary phone images, superiority to
every competitor on every nasal metric, or a leaderboard/state-of-the-art
claim. The earlier VGGTFace calibration failure is resolved: 232/232
scan-target-matched RealDenseFace training predictions are now available.
Training-only VGGTFace ratio calibration reached 6.675% MAPE on the reused
11-subject RealDenseFace validation split, where its mesh and nose geometry
remain worse than Face Studio. Frozen transfer of that calibrator to 96 AST
controlled-render subjects reached 14.633% ratio MAPE, versus 3.896% for the
scan-trained candidate. That is ratio-only cross-dataset evidence; VGGTFace
geometry was not scored on AST. NoW and other gated independent benchmarks
remain unrun under the same protocol.

## Minimal final experiment

The matched VGGTFace baseline is now complete for RealDenseFace ratio and
geometry, and its RealDenseFace-trained ratio calibration has been transferred
to AST. The remaining decisive experiment is still a new independent
real-photo/metric-scan cohort with paired surface and anatomical measurements.
Keep the reused 11-subject RealDenseFace validation and 96-subject AST
controlled-render transfer explicitly exploratory; do not infer phone-domain
superiority from either.

For the eventual surface-fidelity extension, the branch now includes a
NeRSemble SVFR preparation path. `prepare_nersemble_svfr_manifest.py` uses the
official toolkit image keys, while `prepare_nersemble_benchmark.py` validates
explicit image/point-cloud pairs and enforces subject-level splitting. This
makes the missing benchmark an access problem rather than an unspecified
implementation problem.

