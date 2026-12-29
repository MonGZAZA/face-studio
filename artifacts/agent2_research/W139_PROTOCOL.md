# W139 protocol: staged fusion input-signal inventory

## Question

The anchor and guard studies did not clear the strict `baryRef` gate. Before designing an input-only subject gate or another fusion experiment, W139 inventories which per-subject, per-view, and quality fields are actually present in the already-staged W124 fusion and W78 support caches.

## Frozen audit

Read only JSON field names, types, array/list lengths, numeric shape, finite counts, and basic min/median/max for non-mesh numeric fields. Identify and explicitly exclude mesh-valued fields from summaries. Do not read scan caches, target meshes, target ratios, or external/locked cohorts. Do not fit models or choose features.

## Boundaries and execution

Development cache schema audit only. Run on Colab Pro NVIDIA L4 through the bridge because the caches reside in the remote workspace. No downloads, production changes, or cohort unlocks. The output will be used only to preregister a later experiment with real available fields.
