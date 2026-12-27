"""Map open 2D-FAN 68-point detections to Face Studio's 468 indices, fold-isolated."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
ART = ROOT / 'artifacts/agent2_colab_explorer'
FAN = ART / 'agent2_wave1_2dfan_landmarks.npz'
BASE = ART / 'agent2_wave1_flip_tta_rdf232_landmarks.npz'
FOLD = ART / 'agent2_wave1_rdf232_tta_cgf_oof_predictions.npz'
OUT = ART / 'agent2_wave1_rdf232_2dfan_mapping_result.json'
PRED = ART / 'agent2_wave1_rdf232_2dfan_landmarks.npz'


def require_l4():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('2D-FAN mapping experiment must run on the Colab NVIDIA L4')
    prop = torch.cuda.get_device_properties(0)
    return {'name': torch.cuda.get_device_name(0), 'vramGiB': prop.total_memory / 1024**3}


def fit_map(fan_xy, mp_xy, width, height, train_mask, ridge=1e-3):
    scale = np.stack((width, height), axis=-1).astype(np.float64)
    x = (fan_xy / scale[:, :, None, :]).reshape(-1, 136)
    y = (mp_xy / scale[:, :, None, :]).reshape(-1, 936)
    x = np.column_stack((x, np.ones(len(x))))
    use = np.repeat(train_mask, 5)
    xt = x[use]
    yt = y[use]
    penalty = np.eye(x.shape[1], dtype=np.float64) * ridge
    penalty[-1, -1] = 0.0
    coef = np.linalg.solve(xt.T @ xt + penalty, xt.T @ yt)
    pred = (x @ coef).reshape(len(fan_xy), fan_xy.shape[1], 468, 2) * scale[:, :, None, :]
    return pred.astype(np.float32), coef


def main() -> int:
    started = time.monotonic()
    gpu = require_l4()
    with np.load(FAN, allow_pickle=False) as fan:
        fan_ids = fan['identity'].astype(str)
        fan_cohort = fan['cohort'].astype(str)
        fan_xy_all = fan['landmarks_xy'].astype(np.float32)
        fan_width_all = fan['width'].astype(np.float32)
        fan_height_all = fan['height'].astype(np.float32)
        fan_view = fan['viewIndex'].astype(int)
    with np.load(BASE, allow_pickle=False) as base:
        ids = base['identity'].astype(str).tolist()
        raw_lm = base['raw_l4'].astype(np.float32)
        sizes = base['view_sizes'].astype(np.int32)
    with np.load(FOLD, allow_pickle=False) as fold_data:
        fold_ids = fold_data['fold'].astype(np.int32)
    if raw_lm.shape != (232, 5, 478, 3) or fold_ids.shape != (232,) or np.any(fold_ids < 0):
        raise ValueError('RDF-232 raw detections or fold assignment are malformed')
    fan_lookup = {(identity, view): index for index, (identity, cohort, view) in
                  enumerate(zip(fan_ids, fan_cohort, fan_view)) if cohort == 'rdf232'}
    if len(fan_lookup) != 232 * 5 or set(fan_lookup) != {(identity, view) for identity in ids for view in range(5)}:
        raise ValueError('2D-FAN RDF-232 detections do not align to all raw five-view subjects')
    fan_xy = np.stack([fan_xy_all[fan_lookup[(identity, view)]] for identity in ids for view in range(5)]).reshape(232, 5, 68, 2)
    widths = sizes[:, :, 0].astype(np.float32)
    heights = sizes[:, :, 1].astype(np.float32)
    if not np.allclose(widths.reshape(-1), [fan_width_all[fan_lookup[(identity, view)]] for identity in ids for view in range(5)]):
        raise ValueError('2D-FAN and MediaPipe image widths differ')
    mp_xy = raw_lm[:, :, :468, :2].copy()
    mapped = np.full_like(mp_xy, np.nan)
    folds = []
    for index in range(5):
        train_mask = fold_ids != index
        test_mask = fold_ids == index
        flat_fan = fan_xy.reshape(232 * 5, 68, 2)
        flat_mp = mp_xy.reshape(232 * 5, 468, 2)
        flat_w = widths.reshape(-1)
        flat_h = heights.reshape(-1)
        # fit_map accepts subject stacks; shape 232 keeps the group mask explicit.
        prediction, coef = fit_map(fan_xy, mp_xy, widths, heights, train_mask)
        mapped[test_mask] = prediction[test_mask]
        pixel_scale = np.stack((widths, heights), axis=-1)[:, :, None, :]
        map_mae_norm = float(np.mean(np.abs(prediction[test_mask] - mp_xy[test_mask])))
        map_mae_px = float(np.mean(np.abs(prediction[test_mask] - mp_xy[test_mask]) *
                                    pixel_scale[test_mask]))
        folds.append({'fold': index, 'trainSubjects': int(train_mask.sum()),
                      'heldoutSubjects': int(test_mask.sum()), 'ridge': 1e-3,
                      'mappingCoefficientFrobenius': float(np.linalg.norm(coef)),
                      'heldout2dMapMaeNormalizedVsMediaPipe': map_mae_norm,
                      'heldout2dMapMaePxVsMediaPipe': map_mae_px,
                      'status': 'COMPLETE'})
        print(f'2D-FAN to 468 mapping fold {index + 1}/5: train={train_mask.sum()}, test={test_mask.sum()}', flush=True)
    if not np.isfinite(mapped).all():
        raise RuntimeError('Cross-fitted 2D-FAN mapping left incomplete predictions')
    candidate_lm = raw_lm.copy()
    candidate_lm[:, :, :468, :2] = mapped
    result = {'status': 'COMPLETE', 'experiment': 'agent2_wave1_rdf232_2dfan_mapping',
              'dataset': 'RDF-232 subject-disjoint GroupKFold; RDF-11 excluded from mapping fit',
              'subjects': 232, 'viewsPerSubject': 5, 'sourceDetector': '2D-FAN (face-alignment 1.5.0, SFD)',
              'targetIndices': 'Face Studio MediaPipe 468 indices; raw L4 detections are mapping targets for training only',
              'mapping': 'fold-local ridge-linear map from flattened normalized 68×2 coordinates plus intercept to normalized 468×2 coordinates; lambda=1e-3; trained on all five views from fold-training identities',
              'heldoutMappingErrorIsDetectorAgreementOnly': True,
              'inferenceUsesCameraCalibrationOrCameraIds': False,
              'folds': folds,
              'meanHeldout2dMapMaeNormalizedVsMediaPipe': float(np.mean([f['heldout2dMapMaeNormalizedVsMediaPipe'] for f in folds])),
              'meanHeldout2dMapMaePxVsMediaPipe': float(np.mean([f['heldout2dMapMaePxVsMediaPipe'] for f in folds])),
              'gpu': gpu, 'elapsedSeconds': time.monotonic() - started,
              'claimBoundary': 'Detector-to-detector cross-fit only; accuracy is measured by exact fuseShape and fold-local CGF/registered scan scoring.'}
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with PRED.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, identity=np.asarray(ids), fold=fold_ids,
                            raw_l4=raw_lm, fan_mapped_xy=mapped, fan_l4=candidate_lm, view_sizes=sizes)
    PRED.with_suffix('.partial').replace(PRED)
    print(json.dumps({k: result[k] for k in ('status', 'subjects', 'meanHeldout2dMapMaePxVsMediaPipe', 'elapsedSeconds')}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
