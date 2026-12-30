# W89 report: locked RDF-11 image-input feasibility

## Finding

The Colab worker has locked RDF-11 geometric/landmark and scan caches: `va_b_X_views` contains 11 subjects × 5 views × 468 landmarks, and `va_verts` contains 11 × 5,023 scan vertices. The staged RGB capture archive is `agent2_wave5_rdf232_data`, whose manifest has 232 subjects and is the development cohort. No RDF-11 RGB frame trajectories or raw candidate frame sets are present in the inspected workspace. Therefore W88's within-source image-quality selector cannot be run on locked RDF-11 from the available staged inputs.

The eye-openness ratio signal is not validated on locked RDF-11. The geometry cache alone cannot substitute for RGB candidate frames or recreate within-photo selection. No test-set results were computed and no external data was downloaded.

## Next step

Find an authorized, appropriately licensed source of independent multi-view RGB plus registered scan ground truth with distinct subjects, or obtain the missing RDF-11 RGB frame archive. Until then, keep W88 synthetic-only and do not treat its ratio signal as validated.

## Evidence

The Colab inventory result is [`../agent2_colab_explorer/agent2_w89_locked_validation_asset_inventory.json`](../agent2_colab_explorer/agent2_w89_locked_validation_asset_inventory.json). Job `20261228_200231_agent2_w89_locked_validation_asset_inventory` completed on the L4 with exit code 0.
