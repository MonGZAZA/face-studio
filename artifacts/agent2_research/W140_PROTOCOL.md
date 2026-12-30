# W140 protocol: nested five-view fusion input schema

## Question

Which nested fields are present in the five per-view dictionaries consumed by the W124 RDF-232 fusion arms, and are they consistently available across all subjects and views?

## Frozen audit

Read only the nested key names, types, shapes, and missingness for `raw`, `local`, and W70-W74 input lists in the staged W124 fusion cache. Require five dictionaries per arm and 232 subjects. Do not emit or summarize numeric values. Exclude mesh, support, cached metric, ratio, target, scan, and subject identity values. Do not fit a model, select a feature, or score a candidate.

## Boundaries and execution

Metadata/schema audit on Colab Pro NVIDIA L4 through `research/colab_bridge.py`. RDF-232 only; RDF-11 and external cohorts stay closed. No downloads or production changes. Use the observed field schema to preregister the next development experiment before any metric evaluation.
