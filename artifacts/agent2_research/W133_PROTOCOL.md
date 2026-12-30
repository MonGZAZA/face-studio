# W133 protocol: pre-guard versus post-guard scan-error audit

## Question

W132 found the W125 guard shifts many vertices outside the four-anchor neighborhood. W133 measures the change in exact scan error from the unguarded meshes to the corresponding guarded meshes for both W77 local and full-anchor candidate, and reports the candidate-minus-local difference before and after guard.

## Frozen diagnostic

Use cached local and raw five-view fusions for all RDF-232 subjects. Construct one unguarded full-anchor mesh by copying raw positions at `[129,358,133,362]` into local. Evaluate four fixed meshes: unguarded local, unguarded full-anchor, guarded local, and guarded full-anchor. Use the same B0-relative local-Jacobian guard for the guarded pair. For each mesh, compute exact nearest-surface distance on the registered scan; report full scan RMS and category mean squared distance for anchors, one-ring, and remaining vertices. Also count pre-guard triangle orientation reversals relative to B0 and report guard-induced per-vertex displacement. No candidate selection, threshold tuning, or model edit beyond the fixed W125 diagnostic.

## Statistics and boundaries

Report 10,000 paired subject-bootstrap CIs for pre/post guard scan metrics, candidate-minus-local contrasts, and guard effects. Verify finite values and subject order. Report any unguarded flips as diagnostic counts; guarded meshes must retain zero flips. RDF-11 and external cohorts remain unopened. This is a decomposition only and authorizes no promotion.

## Execution

Run on Colab Pro NVIDIA L4 through `research/colab_bridge.py`, reusing existing caches. No downloads.
