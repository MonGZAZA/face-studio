"""Compare full-head and scalar-intercept target adaptation on RealDenseFace."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_learned_multiview_correction import ast_cases, ridge_fit, ridge_predict
from hierarchical_endpoint_adaptation import HierarchicalEndpointAdapter


def main(root: Path = Path("research-data")) -> None:
    data = Path(root)
    transfer = json.loads((data / "realdenseface-av256-endpoint-transfer.json").read_text())
    ext = transfer['rows']
    detector = FaceLandmarks(data / 'rtmpose-wflw.onnx')
    assets = data / 'UVFaceFusion' / 'assets'
    template, faces = read_ply(assets / 'canonical_mesh_flame.ply')
    uvs = np.load(assets / 'canonical_mesh_flame_uvs.npy', allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    ast = ast_cases(data, detector, template, faces, uvs, anchors)
    ast_x = np.asarray([r['feature'] for r in ast])
    ast_y = np.asarray([np.log(r['truth'] / r['raw']) for r in ast])
    ext_x = np.asarray([r['feature'] for r in ext])
    ext_y = np.asarray([np.log(r['reference'] / r['raw_uvfacefusion']) for r in ext])
    raw = np.asarray([r['raw_uvfacefusion'] for r in ext])
    truth = np.asarray([r['reference'] for r in ext])
    base = ridge_fit(ast_x, ast_y, 10.0)
    base_ext_pred = ridge_predict(base, ext_x)
    rng = np.random.default_rng(2719)
    results = []
    for k in (0, 1, 2, 4, 8):
        trials = 1 if k == 0 else 20
        values = {'full_mixed': [], 'intercept_only': [], 'hierarchical': []}
        for _ in range(trials):
            chosen = np.sort(rng.choice(len(ext), size=k, replace=False)) if k else np.array([], dtype=int)
            held = np.asarray([i for i in range(len(ext)) if i not in set(chosen)], dtype=int)
            adapter = HierarchicalEndpointAdapter(lambda_=10.0, full_head_min_subjects=4)
            adapter.fit(ast_x, ast_y, ext_x[chosen], ext_y[chosen])
            hierarchical_log = adapter.predict_log_correction(ext_x[held])
            if k:
                mixed = ridge_fit(np.vstack([ast_x, ext_x[chosen]]),
                                  np.concatenate([ast_y, ext_y[chosen]]), 10.0)
                full_log = ridge_predict(mixed, ext_x[held])
            else:
                full_log = base_ext_pred[held]
            # Keep the scalar-intercept comparator explicit: it uses the AST
            # slopes and the same target labels, independent of the switch.
            offset = float(np.mean(ext_y[chosen] - ridge_predict(base, ext_x[chosen]))) if k else 0.0
            full_pred = raw[held] * np.exp(full_log)
            int_pred = raw[held] * np.exp(base_ext_pred[held] + offset)
            hierarchical_pred = raw[held] * np.exp(hierarchical_log)
            values['full_mixed'].append(float(np.mean(np.abs(full_pred / truth[held] - 1) * 100)))
            values['intercept_only'].append(float(np.mean(np.abs(int_pred / truth[held] - 1) * 100)))
            values['hierarchical'].append(float(np.mean(np.abs(hierarchical_pred / truth[held] - 1) * 100)))
        results.append({'adaptation_subjects': k, 'trials': trials,
                        **{name: {'mean_mape_percent': float(np.mean(vals)),
                                  'sd_percent': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                  'trial_mape_percent': vals}
                           for name, vals in values.items()}})
    output = {'dataset': 'RealDenseFace-Ava256',
              'reference_protocol': "UVFaceFusion-to-RealDenseFace UV vertical-origin conversion v'=1-v; projection-order check passed all 65 selected views",
              'base_training': 'AST-Face',
              'lambda': 10.0, 'protocol': 'same fixed-seed subsets for full mixed head and AST-slope-plus-target-intercept adaptation',
              'raw_external_mape_percent': float(np.mean(np.abs(raw / truth - 1) * 100)),
              'results': results}
    path = data / 'realdenseface-av256-adaptation-models.json'
    path.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
