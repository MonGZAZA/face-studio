"""Subject-split conformal calibration of per-vertex error from five-view LOO spread."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
ART = ROOT / 'artifacts/agent2_colab_explorer'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
RIDGE = 10.0
CALIBRATION_FRACTION = 0.20
TARGET_COVERAGE = 0.90


def vertex_features(raw_b0, raw_loo):
    loo_delta = (raw_loo - raw_b0[:, None]) * 10.0
    spread_std = np.std(loo_delta, axis=1)
    spread_mad = np.median(np.abs(loo_delta - np.median(loo_delta, axis=1, keepdims=True)), axis=1)
    spread_max = np.max(np.linalg.norm(loo_delta, axis=-1), axis=1)[..., None]
    return np.concatenate((spread_std, spread_mad, spread_max, raw_b0 * 10.0), axis=-1).astype(np.float32)


def fit_model(features, error):
    x = torch.as_tensor(features, dtype=torch.float32, device=DEVICE).reshape(-1, features.shape[-1])
    y = torch.log1p(torch.as_tensor(error, dtype=torch.float32, device=DEVICE).reshape(-1, 1))
    mean = x.mean(dim=0)
    scale = x.std(dim=0, unbiased=False).clamp_min(1e-5)
    xn = (x - mean) / scale
    design = torch.cat((xn, torch.ones((len(xn), 1), dtype=xn.dtype, device=DEVICE)), dim=1)
    eye = torch.eye(design.shape[1], dtype=x.dtype, device=DEVICE)
    eye[-1, -1] = 0.0
    coef = torch.linalg.solve(design.T @ design + RIDGE * eye, design.T @ y)
    return mean, scale, coef


def predict_error(model, features):
    mean, scale, coef = model
    x = torch.as_tensor(features, dtype=torch.float32, device=DEVICE)
    xn = (x - mean) / scale
    design = torch.cat((xn, torch.ones((*xn.shape[:-1], 1), dtype=xn.dtype, device=DEVICE)), dim=-1)
    prediction = torch.expm1((design @ coef).squeeze(-1)).clamp_min(0.0)
    return prediction.cpu().numpy()


def conformal_offset(cal_error, cal_prediction):
    subject_scores = np.max(cal_error - cal_prediction, axis=1)
    rank = min(len(subject_scores), int(np.ceil((len(subject_scores) + 1) * TARGET_COVERAGE)))
    simultaneous = max(0.0, float(np.sort(subject_scores)[max(rank - 1, 0)]))
    marginal_scores = np.quantile(cal_error - cal_prediction, TARGET_COVERAGE, axis=1)
    marginal = max(0.0, float(np.sort(marginal_scores)[max(rank - 1, 0)]))
    return simultaneous, marginal, subject_scores, marginal_scores


def bootstrap_mean(values, seed):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(len(values), size=(10_000, len(values)))].mean(axis=1)
    ci = np.quantile(means, (0.025, 0.975))
    return {'mean': float(values.mean()), 'ci95': [float(ci[0]), float(ci[1])],
            'subjects': len(values), 'bootstrapResamples': 10_000}


def simultaneous_coverage(errors, bounds):
    return np.all(errors <= bounds, axis=1)


def count_flips(mesh, reference, faces):
    original = np.cross(reference[:, faces[:, 1]] - reference[:, faces[:, 0]],
                        reference[:, faces[:, 2]] - reference[:, faces[:, 0]])
    current = np.cross(mesh[:, faces[:, 1]] - mesh[:, faces[:, 0]],
                       mesh[:, faces[:, 2]] - mesh[:, faces[:, 0]])
    return int(np.count_nonzero(np.einsum('nfi,nfi->nf', original, current) <= 0))


def main():
    started = time.monotonic()
    if DEVICE.type != 'cuda' or 'L4' not in torch.cuda.get_device_name(DEVICE):
        raise RuntimeError('Conformal uncertainty study must run on Colab NVIDIA L4')
    geom = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)
    art = ART
    with np.load(art / 'agent2_wave1_flip_tta_rdf232_fuseshape.npz', allow_pickle=False) as z:
        b0_tr, loo_tr = z['raw_b0'].astype(np.float32), z['raw_loo'].astype(np.float32)
        tri = z['triangles'].astype(np.int64)
        ids_loo_tr = np.asarray([int(x.rsplit('_', 1)[1]) for x in z['identity'].astype(str)])
    with np.load(art / 'agent2_wave1_flip_tta_rdf11_fuseshape.npz', allow_pickle=False) as z:
        b0_va, loo_va = z['raw_b0'].astype(np.float32), z['raw_loo'].astype(np.float32)
        faces_va = z['triangles'].astype(np.int64)
        ids_loo_va = np.asarray([int(x.rsplit('_', 1)[1]) for x in z['identity'].astype(str)])
    with np.load(art / 'agent2_wave1_rdf232_tta_cgf_oof_predictions.npz', allow_pickle=False) as z:
        ids_tr, fold, mesh_tr = z['subject'].astype(int), z['fold'].astype(int), z['raw'].astype(np.float32)
    with np.load(art / 'agent2_wave1_flip_tta_rdf11_surface_predictions.npz', allow_pickle=False) as z:
        ids_va, mesh_va = z['subject'].astype(int), z['CGF_v9_raw'].astype(np.float32)
    if (not np.array_equal(ids_tr, ids_loo_tr) or not np.array_equal(ids_va, ids_loo_va)
            or not np.array_equal(ids_tr, geom['tr_b_subject'].astype(int))
            or not np.array_equal(ids_va, geom['va_b_subject'].astype(int))):
        raise ValueError('LOO cues, CGF predictions and geometric targets do not align')
    x_tr, x_va = vertex_features(b0_tr, loo_tr), vertex_features(b0_va, loo_va)
    e_tr = np.linalg.norm((mesh_tr - geom['tr_b_target'].astype(np.float32)) * 10.0, axis=-1)
    e_va = np.linalg.norm((mesh_va - geom['va_b_target'].astype(np.float32)) * 10.0, axis=-1)

    oof_bounds = np.full_like(e_tr, np.nan, dtype=np.float32)
    oof_marginal_bounds = np.full_like(e_tr, np.nan, dtype=np.float32)
    oof_predictions = np.full_like(e_tr, np.nan, dtype=np.float32)
    fold_records = []
    for outer in range(5):
        train = np.flatnonzero(fold != outer)
        test = np.flatnonzero(fold == outer)
        rng = np.random.default_rng(261340 + outer)
        shuffled = rng.permutation(train)
        n_cal = max(1, int(round(len(train) * CALIBRATION_FRACTION)))
        calibration, proper = shuffled[:n_cal], shuffled[n_cal:]
        model = fit_model(x_tr[proper], e_tr[proper])
        pred_cal = predict_error(model, x_tr[calibration])
        offset, marginal_offset, scores, marginal_scores = conformal_offset(e_tr[calibration], pred_cal)
        pred_test = predict_error(model, x_tr[test])
        bounds = pred_test + offset
        marginal_bounds = pred_test + marginal_offset
        oof_bounds[test] = bounds
        oof_marginal_bounds[test] = marginal_bounds
        oof_predictions[test] = pred_test
        cov = simultaneous_coverage(e_tr[test], bounds)
        vertex_cov = np.mean(e_tr[test] <= marginal_bounds, axis=1)
        fold_records.append({'fold': outer, 'properTrainSubjects': len(proper),
                             'calibrationSubjects': len(calibration), 'heldoutSubjects': len(test),
                             'offsetMm': offset, 'calibrationMaxResidualMedianMm': float(np.median(scores)),
                             'marginalOffsetMm': marginal_offset,
                             'calibrationNinetyPercentVertexResidualMedianMm': float(np.median(marginal_scores)),
                             'heldoutSimultaneousCoverage': float(cov.mean()),
                             'heldoutMeanVertexCoverage': float(vertex_cov.mean()),
                             'heldoutSubjectsAtNinetyPercentVertexCoverage': float(np.mean(vertex_cov >= 0.90)),
                             'heldoutMeanSimultaneousBoundMm': float(bounds.mean()),
                             'heldoutMeanMarginalBoundMm': float(marginal_bounds.mean())})
        print(f'conformal fold {outer + 1}/5 q={offset:.3f} mm; simultaneous coverage={cov.mean():.3f}; '
              f'marginal q={marginal_offset:.3f} mm; vertex coverage={vertex_cov.mean():.3f}', flush=True)
    if not np.isfinite(oof_bounds).all() or not np.isfinite(oof_marginal_bounds).all():
        raise RuntimeError('OOF uncertainty bounds are incomplete')

    rng = np.random.default_rng(261349)
    shuffle = rng.permutation(len(ids_tr))
    n_cal = max(1, int(round(len(ids_tr) * CALIBRATION_FRACTION)))
    calibration, proper = shuffle[:n_cal], shuffle[n_cal:]
    final_model = fit_model(x_tr[proper], e_tr[proper])
    pred_cal = predict_error(final_model, x_tr[calibration])
    locked_offset, locked_marginal_offset, locked_scores, locked_marginal_scores = conformal_offset(
        e_tr[calibration], pred_cal)
    pred_va = predict_error(final_model, x_va)
    bounds_va = pred_va + locked_offset
    marginal_bounds_va = pred_va + locked_marginal_offset
    va_cov = simultaneous_coverage(e_va, bounds_va)
    va_vertex_coverage = np.mean(e_va <= marginal_bounds_va, axis=1)
    tr_cov = simultaneous_coverage(e_tr, oof_bounds)
    vertex_cov_tr = np.mean(e_tr <= oof_marginal_bounds, axis=1)
    subjects_at_target_tr = (vertex_cov_tr >= 0.90).astype(float)
    subjects_at_target_va = (va_vertex_coverage >= 0.90).astype(float)
    flips_tr = count_flips(mesh_tr, b0_tr, tri)
    flips_va = count_flips(mesh_va, b0_va, faces_va)
    if flips_tr or flips_va:
        raise RuntimeError(f'Uncertainty-only study found baseline mesh flips: RDF232={flips_tr}, RDF11={flips_va}')
    result = {'status': 'COMPLETE', 'experiment': 'agent2_wave7_conformal_surface_uncertainty',
              'signal': 'Per-vertex spread of five leave-one-view-out B0 meshes plus B0 coordinates',
              'model': 'Ridge on log1p per-vertex CGF-v9 absolute error; subject-level one-sided split conformal offset from max residual across 468 vertices',
              'targetCoverage': TARGET_COVERAGE, 'ridge': RIDGE,
              'rdf232Subjects': len(ids_tr), 'rdf11LockedSubjects': len(ids_va),
              'rdf11TargetsUsedForTrainingOrCalibration': False,
              'outerFoldRecords': fold_records,
              'rdf232OofSimultaneousCoverage': bootstrap_mean(tr_cov.astype(float), 261340),
              'rdf232OofMeanVertexCoverage': bootstrap_mean(vertex_cov_tr, 261341),
              'rdf232OofSubjectsAtNinetyPercentVertexCoverage': bootstrap_mean(subjects_at_target_tr, 261342),
              'rdf232OofMeanSimultaneousBoundMm': bootstrap_mean(oof_bounds.mean(axis=1), 261343),
              'rdf232OofMeanMarginalBoundMm': bootstrap_mean(oof_marginal_bounds.mean(axis=1), 261344),
              'rdf232OofMeanAbsoluteErrorMm': bootstrap_mean(e_tr.mean(axis=1), 261343),
              'rdf11LockedSimultaneousCoverage': bootstrap_mean(va_cov.astype(float), 261349),
              'rdf11LockedMeanVertexCoverage': bootstrap_mean(va_vertex_coverage, 261350),
              'rdf11LockedSubjectsAtNinetyPercentVertexCoverage': bootstrap_mean(subjects_at_target_va, 261351),
              'rdf11LockedMeanSimultaneousBoundMm': bootstrap_mean(bounds_va.mean(axis=1), 261352),
              'rdf11LockedMeanMarginalBoundMm': bootstrap_mean(marginal_bounds_va.mean(axis=1), 261353),
              'rdf11LockedMeanAbsoluteErrorMm': bootstrap_mean(e_va.mean(axis=1), 261352),
              'lockedCalibrationSubjects': len(calibration), 'lockedCalibrationOffsetMm': locked_offset,
              'lockedCalibrationMarginalOffsetMm': locked_marginal_offset,
              'lockedCalibrationMedianNinetyPercentVertexResidualMm': float(np.median(locked_marginal_scores)),
              'retainedTriangleFlipsRdf232': flips_tr, 'retainedTriangleFlipsRdf11': flips_va,
              'gpu': {'name': torch.cuda.get_device_name(DEVICE),
                      'vramGiB': torch.cuda.get_device_properties(DEVICE).total_memory / 1024**3},
              'elapsedSeconds': time.monotonic() - started,
              'claimBoundary': 'Produces uncertainty bounds for the existing mesh; does not modify or improve it. The simultaneous subject-level bound and 90%-of-vertices bound use disjoint subject calibration and assume exchangeability; both are evaluated on RDF-232 outer folds and locked RDF-11.'}
    out = ART / 'agent2_wave7_conformal_surface_uncertainty_result.json'
    pred = ART / 'agent2_wave7_conformal_surface_uncertainty_predictions.npz'
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with pred.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, train_subject=ids_tr, fold=fold, train_error_mm=e_tr,
                            train_predicted_error_mm=oof_predictions,
                            train_simultaneous_bound_mm=oof_bounds,
                            train_marginal_bound_mm=oof_marginal_bounds, locked_subject=ids_va,
                            locked_error_mm=e_va, locked_predicted_error_mm=pred_va,
                            locked_simultaneous_bound_mm=bounds_va,
                            locked_marginal_bound_mm=marginal_bounds_va)
    pred.with_suffix('.partial').replace(pred)
    print(json.dumps({'status': result['status'],
                      'rdf232OofSimultaneousCoverage': result['rdf232OofSimultaneousCoverage'],
                      'rdf11LockedSimultaneousCoverage': result['rdf11LockedSimultaneousCoverage'],
                      'rdf11LockedMeanSimultaneousBoundMm': result['rdf11LockedMeanSimultaneousBoundMm'],
                      'rdf11LockedMeanMarginalBoundMm': result['rdf11LockedMeanMarginalBoundMm'],
                      'rdf11LockedMeanVertexCoverage': result['rdf11LockedMeanVertexCoverage'],
                      'retainedTriangleFlipsRdf232': flips_tr,
                      'retainedTriangleFlipsRdf11': flips_va,
                      'elapsedSeconds': result['elapsedSeconds']}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
