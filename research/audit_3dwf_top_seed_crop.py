"""Audit a simple per-scan head-top crop hypothesis on 3DWF Faro scans.

The rule is intentionally tested as a candidate only: top seed is the median
XZ position above the 99.5th y percentile; the candidate region extends 0.20 m
down from the 99.9th y percentile and 0.01 m above it, within 0.35 m in XZ.
Subject 1 has a pre-existing manual crop for a recall/precision check. Other
subjects have no independent face masks here, so their counts are descriptive.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pye57

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data'
OUTPUT = DATA / '3dwf-top-seed-crop-audit.json'


def main() -> None:
    rows = []
    with zipfile.ZipFile(DATA / '3dwf-scans-hd.zip') as archive:
        with tempfile.TemporaryDirectory(dir=ROOT / 'work', prefix='3dwf-top-seed-') as td:
            path = Path(td) / 'scan.e57'
            for sid in range(1, 6):
                with archive.open(f'3DWFScansHD/{sid}.e57') as source, path.open('wb') as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
                e57 = pye57.E57(str(path))
                try:
                    scan = e57.read_scan(0, ignore_missing_fields=True)
                finally:
                    e57.close()
                points = np.column_stack([scan['cartesianX'], scan['cartesianY'], scan['cartesianZ']]).astype(np.float64)
                points = points[np.isfinite(points).all(axis=1)]
                top = float(np.quantile(points[:, 1], .999))
                seed = points[points[:, 1] >= np.quantile(points[:, 1], .995)]
                center_xz = np.median(seed[:, [0, 2]], axis=0)
                mask = ((points[:, 1] >= top - .20) & (points[:, 1] <= top + .01) &
                        (np.linalg.norm(points[:, [0, 2]] - center_xz, axis=1) <= .35))
                row = {'subjectId': sid, 'pointCount': int(len(points)),
                       'topY99_9M': top, 'seedCenterXZMedianM': center_xz.tolist(),
                       'candidatePointCount': int(mask.sum()),
                       'rule': 'y in [p99.9-0.20m, p99.9+0.01m], XZ radius <=0.35m around median XZ of y>=p99.5'}
                if sid == 1:
                    reference = ((points[:, 0] > -.25) & (points[:, 0] < .05) &
                                 (points[:, 1] > .78) & (points[:, 1] < 1.02) &
                                 (points[:, 2] > -.05) & (points[:, 2] < .25))
                    overlap = int(np.count_nonzero(mask & reference))
                    row['manualCropPoints'] = int(reference.sum())
                    row['manualCropRecall'] = overlap / max(int(reference.sum()), 1)
                    row['candidatePrecisionAgainstManualCrop'] = overlap / max(int(mask.sum()), 1)
                rows.append(row)
                path.unlink()
    result = {'dataset': '3DWF Faro scans 1-5', 'n': len(rows),
              'status': 'exploratory crop-rule audit; not used to score models',
              'rows': rows}
    OUTPUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
