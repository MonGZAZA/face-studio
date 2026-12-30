# W124 protocol: soft preservation of ratio-defining landmarks

## Question and hypothesis

W77's 40-degree local landmark consensus improved exact scan RMS but regressed the face ratio endpoints. W78 fully restored the four 2D landmarks defining `refRatio`, improved scan RMS slightly over W77, and worsened `refRatio` and `baryRef` APE. W124 tests whether partial restoration of those four landmarks can retain the scan benefit while reducing ratio error.

## Frozen one-factor sweep

Reuse the W78 RDF-232 synthetic fixed-photo trajectory, selected five RGB-derived views, local-neighbor rule (radius 8, yaw gap 40 degrees, at most two distinct-source neighbors), alignment, median consensus, fusion, and subject-deranged null. At landmarks 129, 358, 133, and 362, preserve 25%, 50%, or 75% of the selected raw detector x/y displacement relative to W77 local consensus. W77 local is strength 0%; W78 full anchor restoration is strength 100%. Keep z unchanged. No other landmark or method changes.

## Evaluation

Use all 232 RDF-232 subjects and exactly five fused RGB-derived views per reconstruction. For raw, W77 local, all three new blend levels, W78 full anchor, nonlocal, and shuffled-residual control, report whole and nose RMSE, exact registered 5,023-triangle scan RMS, `refRatio` APE, `baryRef` APE, `tgtRatio`, neighbor support, and B0-relative topology retention. Use 10,000 paired subject-bootstrap resamples. Report each blend against raw, local, full anchor, and the shuffled null. RDF-11 and established external scan cohorts stay unopened.

## Development gate and interpretation

This is an exploratory RDF-232 Pareto sweep, not confirmatory validation. A promising blend must improve exact scan RMS against raw (CI upper bound < 0), remain within +0.05 mm of W77 local scan RMS (CI upper bound <= +0.05 mm), have no clear `refRatio` or `baryRef` APE regression versus raw (CI upper bounds <= 0), meet the existing whole/nose +0.05 mm noninferiority bounds, beat the subject-deranged scan null, and retain zero triangle flips. If no blend meets all criteria, reject partial anchoring. No external or production claim follows from a development result.

## Compute and provenance

Run all landmark inference, mesh fusion, exact surface scoring, topology checks, and bootstrap on Colab Pro NVIDIA L4 through `research/colab_bridge.py`. Use the existing authorized sweep and scan caches; no new downloads. Collect result and progress JSON.
