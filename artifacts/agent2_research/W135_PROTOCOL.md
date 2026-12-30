# W135 protocol: topology-guard displacement alignment audit

## Question

W134 found that W125 full-anchor transfer beats magnitude-matched random anchor directions, although all arms improve over local after the topology guard. W135 measures whether guard-induced vertex motion points toward the exact scan residual for full-anchor and random-null arms.

## Frozen diagnostic

Recreate the W134 fixed arms: local, W125 full-anchor, and ten magnitude-matched random-direction nulls with seeds `20261340` through `20261349`. Apply the same topology guard. For each pre-guard vertex, query its exact nearest point on the registered scan. For each arm and fixed category (anchors, one-ring, remaining), compute per-subject cosine between guard displacement and the pre-guard point-to-scan vector, signed displacement projection toward the scan, and guard displacement magnitude. Do not alter the arms or select a seed.

## Statistics and boundaries

Report per-arm and per-category subject means, 10,000-resample paired subject-bootstrap CIs, full-anchor-minus-mean-null comparisons, and zero-flip checks. Handle near-zero vectors with cosine zero and report their count. This is an explanation-only diagnostic; no candidate selection or promotion. RDF-11 and external cohorts remain unopened.

## Execution

Use the Colab Pro NVIDIA L4 bridge and existing RDF-232 caches. Collect result and progress files explicitly. No new downloads.
