"""W140 schema-only inventory of nested five-view W124 fusion input dictionaries."""
from __future__ import annotations

import json
import time
from pathlib import Path

ROOT = Path('/content/workspace')
BASE = ROOT / 'artifacts/agent2_colab_explorer'
SOURCE = BASE / 'agent2_w124_soft_ratio_anchor_fuse_output.json'
RESULT = BASE / 'agent2_w140_nested_fusion_input_schema_result.json'
PROGRESS = BASE / 'agent2_w140_nested_fusion_input_schema_progress.json'
ARMS = ('raw', 'local', 'w70', 'w71', 'w72', 'w73', 'w74')
EXCLUDED = ('mesh', 'vertex', 'face', 'support', 'metric', 'ratio', 'target', 'scan', 'subject')


def main() -> None:
    start = time.time()
    rows = json.loads(SOURCE.read_text())
    if len(rows) != 232:
        raise RuntimeError(f'expected 232 rows, got {len(rows)}')
    inventory = {}
    for arm in ARMS:
        dicts = []
        for row in rows:
            views = row.get(arm)
            if not isinstance(views, list) or len(views) != 5:
                raise RuntimeError(f'{arm}: expected five view records per subject')
            if not all(isinstance(view, dict) for view in views):
                raise RuntimeError(f'{arm}: non-dictionary view record')
            dicts.extend(views)
        keys = sorted(set().union(*(set(view) for view in dicts)))
        fields = {}
        for key in keys:
            if any(term in key.lower() for term in EXCLUDED):
                continue
            values = [view[key] for view in dicts if key in view]
            fields[key] = {
                'presentViews': len(values),
                'totalViews': len(dicts),
                'types': sorted({type(value).__name__ for value in values}),
            }
        inventory[arm] = {'subjects': len(rows), 'views': len(dicts), 'fields': fields}
        PROGRESS.write_text(json.dumps({'status': 'IN_PROGRESS', 'armsProcessed': len(inventory)}) + '\n')
    result = {
        'campaign': 'agent2_face_studio_3d_accuracy',
        'experiment': 'agent2_w140_nested_fusion_input_schema',
        'status': 'diagnostic_complete',
        'runtimeSec': round(time.time() - start, 3),
        'inventory': inventory,
        'claimBoundary': 'schema only; no numeric values, support/metric/target/scan fields, fitting, scoring, locked or external cohort access',
    }
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    PROGRESS.write_text(json.dumps({'status': 'COMPLETE', 'armsProcessed': len(inventory)}) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
