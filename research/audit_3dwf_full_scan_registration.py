"""Check whether whole-scan RGB-D/Faro ICP can replace a manual face crop.

This is a negative-control audit on 3DWF subject 1. Whole-body ICP is allowed
to fit the complete Faro scan; transformed Kinect eye landmarks are then used
to test whether it actually found a face-scale registration. A low residual
alone is not sufficient because unrelated body surfaces can match.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pye57

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data'
OUTPUT = DATA / '3dwf-full-scan-registration-audit.json'

import sys
sys.path.insert(0, str(ROOT / 'research'))
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402
from score_3dwf_faro_scan1_pilot import register_cloud_to_scan, scan_crop, transform  # noqa: E402


def main() -> None:
    with zipfile.ZipFile(DATA / '3dwf-2k.zip') as archive:
        cloud = parse_cloud(archive, 1)
        marks = parse_landmarks(archive, 1)
    scan_file = DATA / '3dwf-scan1.e57'
    e57 = pye57.E57(str(scan_file))
    try:
        scan = e57.read_scan(0, ignore_missing_fields=True)
    finally:
        e57.close()
    full = np.column_stack([scan['cartesianX'], scan['cartesianY'], scan['cartesianZ']]).astype(np.float64)
    full = full[np.isfinite(full).all(axis=1)]
    transform_to_scan, registration = register_cloud_to_scan(cloud, full)
    mapped_marks = transform(marks, transform_to_scan)
    eye_distance = float(np.linalg.norm(mapped_marks[0] - mapped_marks[1]))
    report = {
        'dataset': '3DWF subject 1; whole RGB-D and whole Faro scan registration negative control',
        'sourceCloudPoints': int(len(cloud)),
        'fullFaroPoints': int(len(full)),
        'registration': registration,
        'mappedKinectEyeDistanceMm': eye_distance * 1000,
        'expectedEyeDistanceSanityRangeMm': [40, 90],
        'faceScaleSanityPassed': bool(40 <= eye_distance * 1000 <= 90),
        'interpretation': 'Reject as a face registration if the transformed inter-eye distance is outside the stated plausible range, even if whole-cloud residual is low.',
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
