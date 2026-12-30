# W125 protocol: post-fusion 3D ratio-anchor transfer

## Question and hypothesis

W124 restored ratio-defining x/y detector landmarks before fusion, but 3D `refRatio` error still regressed at every tested strength. W125 tests whether copying the four ratio-defining 3D vertices from the raw five-view fusion into the W77 local-consensus fused mesh can preserve baseline ratio geometry while retaining the local method's surface-RMS gain.

## Frozen intervention

Use the same RDF-232 synthetic fixed-photo trajectory and five selected RGB-derived views as W78/W124. Read the raw and W77 local fused mesh outputs from the frozen W124 cache. Copy raw fused 3D positions at vertex indices 129, 358, 133, and 362 into a copy of the local mesh. Do not move other vertices, fit a scale, read scan targets, or tune a blend strength. Run the exact B0-relative local-Jacobian topology guard after this edit.

## Evaluation and controls

Compare the candidate with raw, W77 local, W124 25/50/75% blends, W78 full pre-fusion anchor, and the subject-deranged residual null. Report whole/nose RMSE, exact registered 5,023-triangle scan RMS, `refRatio` APE, `baryRef` APE, `tgtRatio`, local support, guard retention, and flips. Use paired 10,000-resample subject bootstrap CIs over all 232 RDF subjects. RDF-11 and established external scan cohorts remain unopened.

## Gate

Require scan RMS improvement over raw (CI upper < 0), scan noninferiority to W77 local (CI upper <= +0.05 mm), whole/nose noninferiority to raw (CI upper <= +0.05 mm), no `refRatio` or `baryRef` APE regression versus raw (CI upper <= 0), scan improvement over shuffled residual null, at least 90% local-neighbor support, and zero retained triangle flips. This is a development-only fixed-photo result; it cannot support a handheld, external, or production claim.

## Compute and provenance

Run exact topology, surface scoring and bootstrap only on Colab Pro NVIDIA L4 through `research/colab_bridge.py`, reusing W124's frozen fused outputs, W78's audited support inventory, and the existing RDF-232 scan caches. No model training or new downloads.
