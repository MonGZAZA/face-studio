"""Inventory public 3DWF Faro E57 files without persisting extracted scans."""
from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pye57

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'research-data' / '3dwf-scans-hd.zip'
OUTPUT = ROOT / 'research-data' / '3dwf-faro-inventory.json'
EXPECTED_MISSING = {20, 21, 62, 84}


def main() -> None:
    rows = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        members = []
        for info in archive.infolist():
            name = Path(info.filename)
            if name.parent.as_posix() == '3DWFScansHD' and name.suffix.lower() == '.e57':
                members.append((int(name.stem), info))
        members.sort(key=lambda pair: pair[0])
        ids = {sid for sid, _ in members}
        if len(members) != 88 or sorted(set(range(1, 93)) - ids) != sorted(EXPECTED_MISSING):
            raise ValueError(f'Unexpected scan inventory: count={len(members)}, missing={sorted(set(range(1, 93))-ids)}')
        with tempfile.TemporaryDirectory(dir=ROOT / 'work', prefix='3dwf-e57-inventory-') as temp_dir:
            path = Path(temp_dir) / 'current.e57'
            for sid, info in members:
                with archive.open(info) as source, path.open('wb') as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
                e57 = pye57.E57(str(path))
                try:
                    scans = []
                    for index in range(e57.scan_count):
                        header = e57.get_header(index)
                        scans.append({'pointCount': int(header.point_count),
                                      'bounds': {'x': [float(header.xMinimum), float(header.xMaximum)],
                                                 'y': [float(header.yMinimum), float(header.yMaximum)],
                                                 'z': [float(header.zMinimum), float(header.zMaximum)]}})
                    if len(scans) != 1:
                        raise ValueError(f'Subject {sid}: expected one E57 scan, got {len(scans)}')
                    rows.append({'subjectId': sid, 'archiveMember': info.filename,
                                 'archiveBytes': info.file_size, 'scan': scans[0]})
                finally:
                    e57.close()
                path.unlink()
                if len(rows) % 10 == 0:
                    print(f'inventoried {len(rows)}/88', flush=True)

    counts = np.asarray([row['scan']['pointCount'] for row in rows], dtype=np.int64)
    bounds = np.asarray([[row['scan']['bounds'][axis][edge] for axis in ('x', 'y', 'z') for edge in (0, 1)]
                         for row in rows], dtype=np.float64)
    report = {
        'dataset': '3DWF public high-resolution Faro E57 archive',
        'archive': 'research-data/3dwf-scans-hd.zip',
        'scanCount': len(rows),
        'subjectIdsPresent': [row['subjectId'] for row in rows],
        'missingSubjectIds': sorted(EXPECTED_MISSING),
        'pointCount': {'min': int(counts.min()), 'median': float(np.median(counts)),
                       'max': int(counts.max())},
        'coordinateBoundsAcrossScans': {
            'axisMin': {axis: {'min': float(bounds[:, i * 2].min()), 'max': float(bounds[:, i * 2].max())}
                        for i, axis in enumerate(('x', 'y', 'z'))},
            'axisMax': {axis: {'min': float(bounds[:, i * 2 + 1].min()), 'max': float(bounds[:, i * 2 + 1].max())}
                        for i, axis in enumerate(('x', 'y', 'z'))},
        },
        'privacy': 'Embedded participant name strings are deliberately not copied to this inventory.',
        'records': rows,
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'records'}, indent=2))


if __name__ == '__main__':
    main()
