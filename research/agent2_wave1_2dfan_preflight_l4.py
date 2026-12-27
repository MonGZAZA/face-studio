"""Open 2D-FAN extraction preflight for RDF-232 train and RDF-11 locked images."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path('/content/workspace')
ART = ROOT / 'artifacts/agent2_colab_explorer'
COHORTS = ('rdf232', 'rdf11')


def ensure_package() -> None:
    if importlib.util.find_spec('face_alignment') is None:
        print('Bootstrapping open face-alignment package inside Colab', flush=True)
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'face-alignment'])


def main() -> int:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('2D-FAN extraction must use the Colab NVIDIA L4 worker')
    gpu = {'name': torch.cuda.get_device_name(0),
           'vramGiB': torch.cuda.get_device_properties(0).total_memory / 1024**3}
    ensure_package()
    import face_alignment

    started = time.monotonic()
    try:
        model = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D,
                                             device='cuda', flip_input=False,
                                             face_detector='sfd', verbose=True)
    except Exception as exc:
        reason = str(exc)
        status = 'SKIPPED_GATED' if any(code in reason for code in ('401', '403', '404', 'gated')) else 'FAILED_MODEL_LOAD'
        result = {'status': status, 'model': '2D-FAN via face-alignment/SFD',
                  'reason': reason[-3000:], 'gpu': gpu, 'subjects': 0}
        ART.mkdir(parents=True, exist_ok=True)
        (ART / 'agent2_wave1_2dfan_preflight_result.json').write_text(
            json.dumps(result, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(result, indent=2), flush=True)
        return 0 if status == 'SKIPPED_GATED' else 1

    all_points = []
    all_meta = []
    by_cohort = {}
    for cohort in COHORTS:
        data_root = ROOT / 'data/external_bench' / f'agent2_{cohort}'
        manifest = json.loads((data_root / 'input_manifest.json').read_text(encoding='utf-8'))
        cohort_rows = []
        for subject_row in manifest['rows']:
            for view in subject_row['views']:
                path = data_root / view['rgb']
                with Image.open(path) as image:
                    rgb = np.asarray(image.convert('RGB'))
                detections = model.get_landmarks(rgb)
                if not detections:
                    points = np.full((68, 2), np.nan, dtype=np.float32)
                    score = None
                else:
                    candidate = np.asarray(detections[0], dtype=np.float32)
                    if candidate.shape != (68, 2) or not np.isfinite(candidate).all():
                        raise ValueError(f'Invalid 2D-FAN result: {subject_row["identity"]}/{view["viewIndex"]}')
                    points = candidate
                    score = float(np.mean((points[:, 0] >= 0) & (points[:, 0] < rgb.shape[1]) &
                                          (points[:, 1] >= 0) & (points[:, 1] < rgb.shape[0])))
                cohort_rows.append({'identity': subject_row['identity'], 'subject': int(subject_row['subject']),
                                    'viewIndex': int(view['viewIndex']), 'width': int(rgb.shape[1]),
                                    'height': int(rgb.shape[0]), 'valid': bool(np.isfinite(points).all()),
                                    'inFrameFraction': score})
                all_points.append(points)
                all_meta.append({'cohort': cohort, 'identity': subject_row['identity'],
                                 'subject': int(subject_row['subject']), 'viewIndex': int(view['viewIndex']),
                                 'width': int(rgb.shape[1]), 'height': int(rgb.shape[0])})
                if len(cohort_rows) % 100 == 0:
                    print(f'2D-FAN {cohort} views {len(cohort_rows)}', flush=True)
        by_cohort[cohort] = {'subjects': len(manifest['rows']),
                             'views': len(cohort_rows),
                             'validViews': sum(row['valid'] for row in cohort_rows),
                             'completeFiveViewSubjects': sum(all(row['valid'] for row in cohort_rows[start:start + 5])
                                                             for start in range(0, len(cohort_rows), 5))}
    payload = ART / 'agent2_wave1_2dfan_landmarks.npz'
    with payload.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, landmarks_xy=np.asarray(all_points, dtype=np.float32),
                            cohort=np.asarray([row['cohort'] for row in all_meta], dtype=str),
                            identity=np.asarray([row['identity'] for row in all_meta], dtype=str),
                            subject=np.asarray([row['subject'] for row in all_meta], dtype=np.int32),
                            viewIndex=np.asarray([row['viewIndex'] for row in all_meta], dtype=np.int32),
                            width=np.asarray([row['width'] for row in all_meta], dtype=np.int32),
                            height=np.asarray([row['height'] for row in all_meta], dtype=np.int32))
    payload.with_suffix('.partial').replace(payload)
    result = {'status': 'COMPLETE', 'model': '2D-FAN (face-alignment) with SFD face detection',
              'packageVersion': getattr(face_alignment, '__version__', 'unknown'), 'gpu': gpu,
              'cohorts': by_cohort, 'rows': all_meta, 'elapsedSeconds': time.monotonic() - started,
              'claimBoundary': 'Detector extraction preflight only; FAN-to-468 mapping must be trained only inside RDF-232 GroupKFold folds. RDF-11 is inference/evaluation only.'}
    (ART / 'agent2_wave1_2dfan_preflight_result.json').write_text(
        json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'model', 'cohorts', 'elapsedSeconds')}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
