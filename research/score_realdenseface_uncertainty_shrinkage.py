"""Evaluate AST-selected shrinkage of the scan-supervised endpoint correction.

The shrinkage weight is chosen only by nested subject-held-out AST-Face error;
RealDenseFace labels are used exclusively for the final external evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_learned_multiview_correction import ast_cases, ridge_fit, ridge_predict


def main(root: Path = Path("research-data")) -> None:
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion" / "assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    ast = ast_cases(data, detector, template, faces, uvs, anchors)
    folds = json.loads((data / "ratio-comparison-exact/results.json").read_text())['folds']
    alphas = np.linspace(0.0, 1.0, 21)
    ast_errors = {float(a): [] for a in alphas}
    for fold in folds:
        held = {int(x) for x in fold}
        train = [r for r in ast if r['subject'] not in held]
        test = [r for r in ast if r['subject'] in held]
        model = ridge_fit(np.asarray([r['feature'] for r in train]),
                          np.asarray([np.log(r['truth'] / r['raw']) for r in train]), 10.0)
        x = np.asarray([r['feature'] for r in test])
        raw = np.asarray([r['raw'] for r in test])
        truth = np.asarray([r['truth'] for r in test])
        correction = ridge_predict(model, x)
        for alpha in alphas:
            pred = raw * np.exp(alpha * correction)
            ast_errors[float(alpha)].extend((np.abs(pred / truth - 1.0) * 100.0).tolist())
    ast_cv = {str(a): float(np.mean(v)) for a, v in ast_errors.items()}
    chosen = min(alphas, key=lambda a: ast_cv[ str(float(a)) ])

    transfer = json.loads((data / "realdenseface-av256-endpoint-transfer.json").read_text())
    rows = transfer['rows']
    ext_x = np.asarray([r['feature'] for r in rows], dtype=float)
    raw = np.asarray([r['raw_uvfacefusion'] for r in rows], dtype=float)
    truth = np.asarray([r['reference'] for r in rows], dtype=float)
    model = ridge_fit(np.asarray([r['feature'] for r in ast]),
                      np.asarray([np.log(r['truth'] / r['raw']) for r in ast]), 10.0)
    correction = ridge_predict(model, ext_x)
    raw_error = np.abs(raw / truth - 1.0) * 100.0
    corrected = raw * np.exp(float(chosen) * correction)
    corrected_error = np.abs(corrected / truth - 1.0) * 100.0
    output = {
        'dataset': 'RealDenseFace-Ava256', 'training_dataset': 'AST-Face',
        'reference_protocol': "UVFaceFusion-to-RealDenseFace UV vertical-origin conversion v'=1-v; projection-order check passed all 65 selected views",
        'lambda': 10.0, 'alpha_grid': alphas.tolist(), 'chosen_alpha': float(chosen),
        'ast_cv_mape_percent': ast_cv,
        'raw_mape_percent': float(raw_error.mean()),
        'shrunken_transfer_mape_percent': float(corrected_error.mean()),
        'change_vs_raw_pp': float((corrected_error - raw_error).mean()),
        'rows': [{'subject': int(r['subject']), 'raw_error_percent': float(raw_error[i]),
                  'shrunken_error_percent': float(corrected_error[i])}
                 for i, r in enumerate(rows)]
    }
    path = data / 'realdenseface-av256-uncertainty-shrinkage.json'
    path.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
