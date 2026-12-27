"""Fit a fold-local SPIGA 98-to-MediaPipe-468 coordinate map on RDF-232."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
ART = ROOT / 'artifacts/agent2_colab_explorer'
SPIGA = ART / 'agent2_wave1_spiga_detector_landmarks.npz'
BASE = ART / 'agent2_wave1_flip_tta_rdf232_landmarks.npz'
FOLD = ART / 'agent2_wave1_rdf232_tta_cgf_oof_predictions.npz'
OUT = ART / 'agent2_wave1_rdf232_spiga_mapping_result.json'
PRED = ART / 'agent2_wave1_rdf232_spiga_landmarks.npz'


def fit_map(source_xy, target_xy, width, height, train_mask, ridge=1e-3):
    scale = np.stack((width, height), axis=-1).astype(np.float64)
    x = (source_xy / scale[:, :, None, :]).reshape(-1, source_xy.shape[2] * 2)
    y = (target_xy / scale[:, :, None, :]).reshape(-1, 936)
    x = np.column_stack((x, np.ones(len(x))))
    use = np.repeat(train_mask, 5)
    xt, yt = x[use], y[use]
    penalty = np.eye(x.shape[1], dtype=np.float64) * ridge
    penalty[-1, -1] = 0.0
    coef = np.linalg.solve(xt.T @ xt + penalty, xt.T @ yt)
    mapped = (x @ coef).reshape(len(source_xy), source_xy.shape[1], 468, 2)
    return (mapped * scale[:, :, None, :]).astype(np.float32), coef


def main() -> int:
    started = time.monotonic()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('SPIGA mapping experiment must run on Colab NVIDIA L4')
    gpu = {'name': torch.cuda.get_device_name(0),
           'vramGiB': torch.cuda.get_device_properties(0).total_memory / 1024**3}
    with np.load(SPIGA, allow_pickle=False) as data:
        spiga_ids = data['identity'].astype(str)
        cohort = data['cohort'].astype(str)
        points = data['landmarks_xy'].astype(np.float32)
        source_width = data['width'].astype(np.float32)
        source_height = data['height'].astype(np.float32)
        source_view = data['viewIndex'].astype(int)
    with np.load(BASE, allow_pickle=False) as data:
        ids = data['identity'].astype(str).tolist()
        raw = data['raw_l4'].astype(np.float32)
        sizes = data['view_sizes'].astype(np.int32)
    with np.load(FOLD, allow_pickle=False) as data:
        fold = data['fold'].astype(np.int32)
    if raw.shape != (232, 5, 478, 3) or fold.shape != (232,) or np.any(fold < 0):
        raise ValueError('RDF-232 MediaPipe landmarks or folds are malformed')
    lookup = {(identity, view): i for i, (identity, c, view) in
              enumerate(zip(spiga_ids, cohort, source_view)) if c == 'rdf232'}
    expected = {(identity, view) for identity in ids for view in range(5)}
    if set(lookup) != expected:
        raise ValueError('SPIGA detections do not cover aligned RDF-232 five-view inputs')
    source = np.stack([points[lookup[(identity, view)]] for identity in ids for view in range(5)])
    source = source.reshape(232, 5, 98, 2)
    widths, heights = sizes[:, :, 0].astype(np.float32), sizes[:, :, 1].astype(np.float32)
    if not np.allclose(widths.reshape(-1), [source_width[lookup[(identity, view)]]
                                            for identity in ids for view in range(5)]):
        raise ValueError('SPIGA and MediaPipe image widths differ')
    target = raw[:, :, :468, :2].copy()
    mapped = np.full_like(target, np.nan)
    folds = []
    scale = np.stack((widths, heights), axis=-1)[:, :, None, :]
    for fold_id in range(5):
        train = fold != fold_id
        test = fold == fold_id
        prediction, coef = fit_map(source, target, widths, heights, train)
        mapped[test] = prediction[test]
        mae_norm = float(np.mean(np.abs(prediction[test] - target[test])))
        mae_px = float(np.mean(np.abs(prediction[test] - target[test]) * scale[test]))
        folds.append({'fold': fold_id, 'trainSubjects': int(train.sum()),
                      'heldoutSubjects': int(test.sum()), 'ridge': 1e-3,
                      'mappingCoefficientFrobenius': float(np.linalg.norm(coef)),
                      'heldout2dMapMaeNormalizedVsMediaPipe': mae_norm,
                      'heldout2dMapMaePxVsMediaPipe': mae_px})
        print(f'SPIGA to 468 map fold {fold_id + 1}/5: train={train.sum()}, test={test.sum()}', flush=True)
    if not np.isfinite(mapped).all():
        raise RuntimeError('Cross-fitted SPIGA mapping left missing coordinates')
    candidate = raw.copy()
    candidate[:, :, :468, :2] = mapped
    result = {'status': 'COMPLETE', 'experiment': 'agent2_wave1_rdf232_spiga_mapping',
              'dataset': 'RDF-232 subject-disjoint GroupKFold; RDF-11 excluded from mapping fit',
              'subjects': 232, 'viewsPerSubject': 5, 'sourceDetector': 'SPIGA WFLW pretrained 98-point',
              'targetIndices': 'MediaPipe 468; raw L4 detections are mapping targets for train subjects only',
              'mapping': 'fold-local ridge-linear map from normalized 98x2 coordinates plus intercept to normalized 468x2 coordinates; lambda=1e-3',
              'heldoutMappingErrorIsDetectorAgreementOnly': True,
              'inferenceUsesCameraCalibrationOrCameraIds': False, 'folds': folds,
              'meanHeldout2dMapMaePxVsMediaPipe': float(np.mean([row['heldout2dMapMaePxVsMediaPipe'] for row in folds])),
              'gpu': gpu, 'elapsedSeconds': time.monotonic() - started,
              'claimBoundary': 'Mapping agreement only; accuracy requires exact production fuseShape plus fold-local registered-scan CGF scoring.'}
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with PRED.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, identity=np.asarray(ids), fold=fold, raw_l4=raw,
                            spiga_mapped_xy=mapped, spiga_l4=candidate, view_sizes=sizes)
    PRED.with_suffix('.partial').replace(PRED)
    print(json.dumps({'status': result['status'], 'subjects': len(ids),
                      'meanHeldout2dMapMaePxVsMediaPipe': result['meanHeldout2dMapMaePxVsMediaPipe'],
                      'elapsedSeconds': result['elapsedSeconds']}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
