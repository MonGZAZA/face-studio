# W132 protocol: topology-guard footprint and regional scan-error attribution

## Question

W131 found the raw-minus-local correction is not aligned with the exact scan residual at the four anchors, while W125's guarded full-anchor candidate improved whole-mesh scan RMS over local. W132 measures how much of the guarded candidate's exact nearest-surface error change occurs at anchors, their template one-ring, and all remaining vertices.

## Frozen diagnostic

For each RDF-232 subject, use the cached W77 local and raw five-view fused meshes. Construct the W125 full-anchor edit by copying raw positions only at `[129,358,133,362]` into local. Apply the same B0-relative local-Jacobian topology guard to local and edited meshes. Using exact nearest points on the registered 5,023-triangle scan, compute per-vertex squared distance before and after guard. Aggregate paired candidate-minus-local mean squared-distance change over three fixed disjoint categories: four anchors, their one-ring neighbors excluding anchors, and all other vertices. Also report guard-induced displacement from the preguard candidate by category, vertex counts, and flips. No region or subject is selected by outcomes.

## Statistics and boundaries

Use paired 10,000-resample subject-bootstrap CIs for category-level error changes and guard-induced displacement. Verify subject order/count, category partition, finite values, and zero flips. This is a decomposition diagnostic only: no new candidate, parameter, or promotion decision. RDF-11 and external cohorts stay unopened.

## Execution

Run only on Colab Pro NVIDIA L4 through `research/colab_bridge.py`, reusing existing fusion, geometry, and scan caches. No new downloads.
