"""Score the Multiface-selected shallow MLP on the untouched Pan Shot cohort."""
import json
from pathlib import Path

import numpy as np

import score_endpoint_offset_head as endpoint
from score_endpoint_mlp_loso import fit_predict, fit_predict_krr
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_endpoint_set_invariant import set_invariant_base


def ratios(rows, deltas):
    values = []
    for row, delta in zip(rows, deltas, strict=True):
        scale = np.linalg.norm(row["points"][2] - row["points"][3])
        pts = row["points"] + delta.reshape(4, 3) * scale
        values.append(np.linalg.norm(pts[0] - pts[1]) / np.linalg.norm(pts[2] - pts[3]))
    return np.asarray(values)


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda *args: set_invariant_base(*args)
    train_rows = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    test_rows = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    x_train = np.asarray([r["feature"] for r in train_rows])
    y_train = np.asarray([r["target_delta"] for r in train_rows])
    x_test = np.asarray([r["feature"] for r in test_rows])
    # Width/decay chosen solely from Multiface LOSO scores; Pan Shot was untouched.
    width, decay = 8, 1.0
    mlp_delta = fit_predict(x_train, y_train, x_test, width, decay, 20261222)
    mlp = ratios(test_rows, mlp_delta)
    ridge = endpoint.ridge_fit(x_train, y_train, 0.1)
    ridge_pred = endpoint.corrected_ratios(ridge, test_rows)
    training_cv = json.loads((data / "endpoint-mlp-loso.json").read_text())
    alpha = float(training_cv["ridge_mlp_blend_selected_alpha"])
    blend_pred = (1.0 - alpha) * ridge_pred + alpha * mlp
    krr_choice = training_cv["krr_best_non_nested_cv"]
    krr_delta = fit_predict_krr(x_train, y_train, x_test,
                                float(krr_choice["alpha"]), float(krr_choice["gamma"]))
    krr_pred = ratios(test_rows, krr_delta)
    truth = np.asarray([r["truth_ratio"] for r in test_rows])
    raw = np.asarray([r["raw"] for r in test_rows])
    original_table = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    original = np.asarray([original_table[r["subject"]]["predictions"]["Original Face Studio"] for r in test_rows])
    predictions = {"UVFaceFusion raw": raw, "Ridge endpoint (Multiface-trained)": ridge_pred,
                   "MLP endpoint (Multiface-trained)": mlp,
                   "RBF kernel endpoint (Multiface-trained)": krr_pred,
                   "Ridge/MLP blend (Multiface-LOSO-selected)": blend_pred,
                   "Original Face Studio": original}
    errors = {name: np.abs(pred / truth - 1) * 100 for name, pred in predictions.items()}
    rng = np.random.default_rng(20261223)
    idx = rng.integers(0, len(test_rows), size=(20000, len(test_rows)))
    pairs = {}
    for candidate in ("Ridge endpoint (Multiface-trained)", "RBF kernel endpoint (Multiface-trained)", "Ridge/MLP blend (Multiface-LOSO-selected)", "Original Face Studio", "UVFaceFusion raw"):
        delta = errors["MLP endpoint (Multiface-trained)"] - errors[candidate]
        boots = delta[idx].mean(axis=1)
        pairs[candidate] = {"mean_delta_pp": float(delta.mean()),
                            "bootstrap_ci95_pp": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))]}
    result = {
        "dataset": "Pan Shot five-photo real cohort; held out from all model fitting and setting selection",
        "training_cohort": "nine Multiface scan-defined subjects",
        "subjects": [r["subject"] for r in test_rows], "n": len(test_rows),
        "mlp_setting": {"width": width, "weight_decay": decay, "epochs": 160, "seed": 20261222},
        "blend_weight_on_mlp": alpha,
        "krr_setting": krr_choice,
        "mape_percent": {name: float(err.mean()) for name, err in errors.items()},
        "median_percent": {name: float(np.median(err)) for name, err in errors.items()},
        "p90_percent": {name: float(np.quantile(err, .9)) for name, err in errors.items()},
        "mlp_paired_delta": pairs,
        "predictions": {name: arr.tolist() for name, arr in predictions.items()},
        "truth": truth.tolist(),
        "caveat": "One small external cohort; results are not a definitive accuracy claim.",
    }
    output = data / "endpoint-mlp-pan-shot.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
