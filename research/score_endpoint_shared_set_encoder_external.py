"""Fit the Multiface-selected view set encoder and score untouched Pan Shot."""
import json
from pathlib import Path

import numpy as np

import score_endpoint_offset_head as endpoint
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_endpoint_set_invariant import set_invariant_base
from score_endpoint_shared_set_encoder import apply, fit_predict_set


def main(root=Path("research-data")):
    data = Path(root); detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"; template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda *args: set_invariant_base(*args)
    train = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    test = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    x = np.asarray([r["view_features"] for r in train]); raw = np.asarray([r["raw"] for r in train])
    y = np.asarray([r["target_delta"] for r in train])
    tx = np.asarray([r["view_features"] for r in test]); traw = np.asarray([r["raw"] for r in test])
    # Width 4 / decay 1 is the most frequent setting selected by inner folds.
    pred = apply(test, fit_predict_set(x, raw, y, tx, traw, 4, 1.0, 20261224))
    ridge = endpoint.ridge_fit(np.asarray([r["feature"] for r in train]), y, .1)
    ridge_pred = endpoint.corrected_ratios(ridge, test)
    truth = np.asarray([r["truth_ratio"] for r in test]); raw_pred = np.asarray([r["raw"] for r in test])
    ratio_table = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    original = np.asarray([ratio_table[r["subject"]]["predictions"]["Original Face Studio"] for r in test])
    preds = {"shared_set_encoder": pred, "ridge_endpoint": ridge_pred,
             "original_face_studio": original, "raw_uvfacefusion": raw_pred}
    errs = {k: np.abs(v / truth - 1) * 100 for k, v in preds.items()}
    rng = np.random.default_rng(20261225); ix = rng.integers(len(test), size=(20000, len(test)))
    comparison = {}
    for name in ("ridge_endpoint", "original_face_studio", "raw_uvfacefusion"):
        d = errs["shared_set_encoder"] - errs[name]; boot = d[ix].mean(1)
        comparison[name] = {"mean_delta_pp": float(d.mean()),
                            "bootstrap_ci95_pp": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]}
    result = {"dataset": "Pan Shot untouched external cohort", "training_subjects": len(train),
              "test_subjects": len(test), "setting": {"width": 4, "weight_decay": 1.0,
              "epochs": 160, "seed": 20261224},
              "mape_percent": {k: float(v.mean()) for k, v in errs.items()},
              "median_percent": {k: float(np.median(v)) for k, v in errs.items()},
              "p90_percent": {k: float(np.quantile(v, .9)) for k, v in errs.items()},
              "paired_differences": comparison, "predictions": {k: v.tolist() for k, v in preds.items()},
              "truth": truth.tolist(), "caveat": "Nine external subjects; broad accuracy remains unproven."}
    (data / "endpoint-shared-set-encoder-pan-shot.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
