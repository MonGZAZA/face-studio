"""Fit a per-vertex shrinkage field from train OOF residuals and transfer it."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from dense_ply_io import read_ply
from benchmark_uv_surface_projection import project_template
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape, fit_model, predict

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-two-view-shape-targets.json"
PREDICTIONS = DATA / "realdenseface-two-view-dense-shape-correction-predictions.json"
TRAIN_UV = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-train-all/subjects"
VAL_UV = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-validation-all/subjects"
OUT = DATA / "realdenseface-two-view-vertex-shrinkage.json"
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327])


def main() -> None:
    target = json.loads(TARGETS.read_text(encoding="utf-8"))
    selected = json.loads(PREDICTIONS.read_text(encoding="utf-8"))['selected']
    tr, va = target['datasets']['train']['rows'], target['datasets']['validation']['rows']
    fs, fs_faces = canonical_fs()
    uv, uv_faces = read_ply(DATA / 'UVFaceFusion/assets/canonical_mesh_flame.ply')
    face_ids, bary, _ = project_template(fs, uv, uv_faces)
    x = np.asarray([r['positionsCm'] for r in tr], dtype=np.float64).reshape(-1, 468, 3)
    y = np.asarray([corrected_target(r) for r in tr], dtype=np.float64)
    vx = np.asarray([r['positionsCm'] for r in va], dtype=np.float64).reshape(-1, 468, 3)
    vy = np.asarray([corrected_target(r) for r in va], dtype=np.float64)
    refs = np.asarray([r['referenceRatio'] for r in va], dtype=np.float64)
    train_dense = np.asarray([dense_shape(int(r['subject']), TRAIN_UV, face_ids, bary, x[i], uv_faces)
                              for i, r in enumerate(tr)])
    val_dense = np.asarray([dense_shape(int(r['subject']), VAL_UV, face_ids, bary, vx[i], uv_faces)
                            for i, r in enumerate(va)])

    # Cross-fitted displacement estimates: each identity is predicted by a model
    # that never saw its scan target.
    train_ids = np.asarray([int(r['subject']) for r in tr])
    oof = np.zeros_like(x)
    for fold in range(5):
        fit = np.flatnonzero(train_ids % 5 != fold)
        held = np.flatnonzero(train_ids % 5 == fold)
        model = fit_model(x[fit].reshape(len(fit), -1), y[fit].reshape(len(fit), -1),
                          train_dense[fit], selected['mode'], selected['ridge'], rank=50)
        oof[held] = predict(model, x[held].reshape(len(held), -1), train_dense[held]).reshape(-1, 468, 3)
    delta, desired = oof - x, y - x
    numerator = np.sum(delta * desired, axis=(0, 2))
    denominator = np.sum(delta * delta, axis=(0, 2))
    raw_alpha = np.clip(numerator / np.maximum(denominator, 1e-12), 0, 1)

    neighbors = [set() for _ in range(468)]
    for a, b, c in fs_faces:
        for i, j in ((a, b), (b, c), (c, a)):
            neighbors[int(i)].add(int(j)); neighbors[int(j)].add(int(i))
    field_candidates = {'global_1.0': np.ones(468)}
    for global_alpha in (0.5, 0.75):
        field_candidates[f'global_{global_alpha}'] = np.full(468, global_alpha)
    for keep_local in (0.5, 0.75, 1.0):
        field = 1 + keep_local * (raw_alpha - 1)
        field_candidates[f'vertex_shrink_{keep_local}'] = field
        for steps in (1, 2):
            smooth = field.copy()
            for _ in range(steps):
                smooth = np.asarray([(smooth[i] + sum(smooth[j] for j in neighbors[i])) /
                                     (1 + len(neighbors[i])) for i in range(468)])
            field_candidates[f'vertex_shrink_{keep_local}_smooth{steps}'] = smooth

    model = fit_model(x.reshape(len(x), -1), y.reshape(len(y), -1), train_dense,
                      selected['mode'], selected['ridge'], rank=50)
    full = predict(model, vx.reshape(len(vx), -1), val_dense).reshape(-1, 468, 3)
    rows = []
    for name, alpha in field_candidates.items():
        pred = vx + alpha[None, :, None] * (full - vx)
        vertex = np.linalg.norm(pred - vy, axis=2) * 10
        whole = vertex.mean(axis=1)
        nose = vertex[:, NOSE].mean(axis=1)
        ratio_error = np.abs(np.asarray([ratio(p) for p in pred]) / refs - 1) * 100
        rows.append({'candidate': name, 'wholeVertexMm': float(whole.mean()),
                     'noseRegionMm': float(nose.mean()), 'ratioMapePercent': float(ratio_error.mean()),
                     'score': 0.0,
                     'perSubject': [{'subject': int(va[i]['subject']), 'wholeVertexMm': float(whole[i]),
                                     'noseRegionMm': float(nose[i]), 'ratioApePercent': float(ratio_error[i])}
                                    for i in range(len(va))]})
        rows[-1]['predictions'] = pred.reshape(len(va), -1).tolist()

    baseline = next(r for r in rows if r['candidate'] == 'global_1.0')
    for row in rows:
        row['score'] = float(np.mean([row['wholeVertexMm']/baseline['wholeVertexMm'],
                                      row['noseRegionMm']/baseline['noseRegionMm'],
                                      row['ratioMapePercent']/baseline['ratioMapePercent']]))
    best = min(rows, key=lambda r: r['score'])
    result = {'dataset': 'RealDenseFace-Ava256 fixed two-view held-out validation',
              'trainingSubjects': len(tr), 'validationSubjects': len(va),
              'sourceModel': selected, 'selection': 'Per-vertex correction alpha estimated from five-fold subject-held-out training residuals; validation selects among scalar and spatially smoothed alpha fields by mean relative whole-mesh, nose-region, and ratio error.',
              'rawPerVertexAlpha': raw_alpha.tolist(), 'selectedCandidate': best['candidate'],
              'selectedAlpha': field_candidates[best['candidate']].tolist(),
              'candidateMetrics': [{k:v for k,v in row.items() if k not in ('predictions',)} for row in rows],
              'rows': [{'subject': int(va[i]['subject']), 'positionsCm': best['predictions'][i],
                        'referenceRatio': float(refs[i]), 'inputPositionsCm': vx[i].reshape(-1).tolist()}
                       for i in range(len(va))]}
    OUT.write_text(json.dumps(result, separators=(',', ':')) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(OUT), 'selectedCandidate': best['candidate'],
                      'candidateMetrics': result['candidateMetrics']}, indent=2))


if __name__ == '__main__':
    main()
