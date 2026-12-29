# W140 report: nested five-view fusion input schema

## Result

Completed on Colab Pro NVIDIA L4 in 11.315 seconds. The seven audited arms (`raw`, `local`, W70-W74) each contained 232 subjects × five views = 1,160 per-view records. All records in every arm contained the same four fields:

| Field | Present | Observed type |
|---|---:|---|
| `landmarks` | 1,160 / 1,160 | list |
| `width` | 1,160 / 1,160 | integer |
| `height` | 1,160 / 1,160 | integer |
| `weight` | 1,160 / 1,160 | integer |

The cache schema therefore has no explicit detector-confidence, blur, occlusion, or image-quality field. W124 constructs each input weight as 1.0; it is not a measured confidence. W140 did not inspect numeric values, score meshes, fit parameters, or access locked/external cohorts.

## Decision

The next development test will derive a fixed reliability weight from cross-view landmark consistency, since that is the only quality-related signal available in the staged per-view inputs. It will compare against uniform weighting and a deterministic weight-permutation null, without fitting or tuning on target metrics.

## Evidence

- Result: `artifacts/agent2_colab_explorer/agent2_w140_nested_fusion_input_schema_result.json`
- Progress: `artifacts/agent2_colab_explorer/agent2_w140_nested_fusion_input_schema_progress.json`
- Runner: `research/agent2_w140_nested_fusion_input_schema.py`
- Job: `20261229_035212_agent2_w140_nested_fusion_input_schema` (exit 0)
