"""Aggregate the frozen Multiface surface pilots with paired bootstrap intervals."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data' / 'dense-benchmark'


def main() -> None:
    files = ['multiface-surface-diagnostic.json', 'multiface-expansion-surface-diagnostic.json', 'multiface-fresh-v1-surface-diagnostic.json']
    reports = [json.loads((DATA / file).read_text()) for file in files]
    rows = [row for report in reports for row in report['rows']]
    uv = np.asarray([row['uvfacefusion']['chamfer_l1_mm'] for row in rows])
    vg = np.asarray([row['vggtface']['chamfer_l1_mm'] for row in rows])
    delta = vg - uv
    rng = np.random.default_rng(2719)
    draws = rng.integers(0, len(rows), size=(10000, len(rows)))
    bootstrap = delta[draws].mean(axis=1)
    output = {
        'datasets': files,
        'subjects': len(rows),
        'common_subject_rows': rows,
        'uvfacefusion_mean_chamfer_l1_mm': float(uv.mean()),
        'vggtface_mean_chamfer_l1_mm': float(vg.mean()),
        'paired_difference_vggt_minus_uv_mm': float(delta.mean()),
        'paired_bootstrap_ci95_mm': [float(np.quantile(bootstrap, .025)), float(np.quantile(bootstrap, .975))],
        'interpretation': 'Exploratory ICP-normalized pilot; not a formal scan-to-mesh benchmark.',
    }
    destination = DATA / 'multiface-surface-summary.json'
    destination.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({key: output[key] for key in ('subjects', 'uvfacefusion_mean_chamfer_l1_mm', 'vggtface_mean_chamfer_l1_mm', 'paired_difference_vggt_minus_uv_mm', 'paired_bootstrap_ci95_mm')}, indent=2))


if __name__ == '__main__':
    main()
