"""Evaluate AST-only selective application of the endpoint correction.

The threshold is selected from AST-Face subject-held-out correction magnitudes
and errors.  RealDenseFace labels are used only for final reporting.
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
    oof = []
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
        corrected = raw * np.exp(correction)
        oof.extend(zip(raw, corrected, truth, np.abs(correction), strict=True))

    # Threshold candidates are fixed from AST OOF only, including no-correction.
    thresholds = np.unique(np.r_[0.0, np.quantile([r[3] for r in oof], np.linspace(0.05, 1.0, 20))])
    ast_candidates = {}
    for threshold in thresholds:
        pred = np.asarray([r[1] if r[3] <= threshold else r[0] for r in oof])
        truth = np.asarray([r[2] for r in oof])
        ast_candidates[str(float(threshold))] = float(np.mean(np.abs(pred / truth - 1.0) * 100.0))
    chosen = float(min(thresholds, key=lambda t: ast_candidates[str(float(t))]))

    transfer = json.loads((data / "realdenseface-av256-endpoint-transfer.json").read_text())
    rows = transfer['rows']
    x = np.asarray([r['feature'] for r in rows], dtype=float)
    raw = np.asarray([r['raw_uvfacefusion'] for r in rows], dtype=float)
    truth = np.asarray([r['reference'] for r in rows], dtype=float)
    model = ridge_fit(np.asarray([r['feature'] for r in ast]),
                      np.asarray([np.log(r['truth'] / r['raw']) for r in ast]), 10.0)
    correction = ridge_predict(model, x)
    direct = raw * np.exp(correction)
    selected = np.where(np.abs(correction) <= chosen, direct, raw)
    raw_error = np.abs(raw / truth - 1.0) * 100.0
    selected_error = np.abs(selected / truth - 1.0) * 100.0
    output = {
        'dataset': 'RealDenseFace-Ava256', 'training_dataset': 'AST-Face',
        'reference_protocol': "UVFaceFusion-to-RealDenseFace UV vertical-origin conversion v'=1-v; projection-order check passed all 65 selected views",
        'lambda': 10.0, 'chosen_abs_log_correction_threshold': chosen,
        'ast_oof_mape_percent': ast_candidates[str(float(chosen))],
        'ast_threshold_candidates': ast_candidates,
        'raw_mape_percent': float(raw_error.mean()),
        'selective_transfer_mape_percent': float(selected_error.mean()),
        'change_vs_raw_pp': float((selected_error - raw_error).mean()),
        'subjects_using_correction': int(np.sum(np.abs(correction) <= chosen)),
        'rows': [{'subject': int(r['subject']), 'abs_log_correction': float(abs(correction[i])),
                  'raw_error_percent': float(raw_error[i]),
                  'selected_error_percent': float(selected_error[i])}
                 for i, r in enumerate(rows)]
    }
    path = data / 'realdenseface-av256-selective-correction.json'
    path.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
