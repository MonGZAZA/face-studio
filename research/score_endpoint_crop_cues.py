"""Test whether local image gradients improve five-view endpoint correction.

The baseline and crop-augmented model use identical subjects, scans, and
five-view geometry features. Each crop is centered on the frozen 2-D landmark
detector output and normalized by face-box span. A compact spatial orientation
histogram is pooled across views, then a ridge head predicts the same 12
scan-supervised 3-D endpoint offsets as the geometry-only control.
"""
import json
from pathlib import Path

import cv2
import numpy as np

import score_endpoint_set_invariant as base
from score_endpoint_offset_head import ridge_fit, ridge_predict


def crop_descriptor(image, center, span):
    """Return a 2x2-cell, 8-bin gradient histogram from a normalized crop."""
    half = max(4, int(round(span * 0.09)))
    x, y = (int(round(float(v))) for v in center)
    h, w = image.shape[:2]
    x0, x1 = max(0, x - half), min(w, x + half)
    y0, y1 = max(0, y - half), min(h, y + half)
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        raise ValueError("empty endpoint crop")
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=False)
    features = []
    bins = np.mod(np.floor(angle / (2 * np.pi) * 8).astype(np.int32), 8)
    for yy in range(2):
        for xx in range(2):
            ys, xs = slice(yy * 16, (yy + 1) * 16), slice(xx * 16, (xx + 1) * 16)
            hist = np.bincount(bins[ys, xs].ravel(), weights=magnitude[ys, xs].ravel(), minlength=8)
            hist = hist / max(float(np.linalg.norm(hist)), 1e-8)
            features.extend(hist.tolist())
    return np.asarray(features, dtype=np.float64)


def appearance_features(data, rows):
    output = []
    for row in rows:
        root = data / row["dataset"] / "captures" / str(row["subject"])
        per_endpoint = []
        for landmark in range(4):
            desc = []
            for view in range(5):
                image = cv2.imread(str(root / f"{view}.png"))
                if image is None:
                    raise FileNotFoundError(root / f"{view}.png")
                desc.append(crop_descriptor(image, row["view_detected"][view, landmark], row["view_spans"][view]))
            desc = np.asarray(desc)
            per_endpoint.extend(desc.mean(axis=0))
            per_endpoint.extend(desc.std(axis=0))
        output.append(np.asarray(per_endpoint, dtype=np.float64))
    return np.asarray(output)


def corrected_values(model, rows, features):
    offsets = ridge_predict(model, features)
    values = []
    for row, offset in zip(rows, offsets, strict=True):
        eye = np.linalg.norm(row["points"][2] - row["points"][3])
        points = row["points"] + offset.reshape(4, 3) * eye
        values.append(np.linalg.norm(points[0] - points[1]) / np.linalg.norm(points[2] - points[3]))
    return np.asarray(values)


def evaluate_nested(x, y, rows, lambdas):
    truth = np.asarray([row["truth_ratio"] for row in rows])
    predictions = np.zeros(len(rows))
    chosen = []
    for held in range(len(rows)):
        train_ids = [i for i in range(len(rows)) if i != held]
        inner_scores = {}
        for lam in lambdas:
            errors = []
            for validation in train_ids:
                fit_ids = [i for i in train_ids if i != validation]
                model = ridge_fit(x[fit_ids], y[fit_ids], lam)
                value = corrected_values(model, [rows[validation]], x[[validation]])[0]
                errors.append(abs(value / truth[validation] - 1) * 100)
            inner_scores[lam] = float(np.mean(errors))
        lam = min(lambdas, key=lambda key: inner_scores[key])
        model = ridge_fit(x[train_ids], y[train_ids], lam)
        predictions[held] = corrected_values(model, [rows[held]], x[[held]])[0]
        chosen.append({"held_out": rows[held]["subject"], "lambda": lam, "inner_mape_percent": inner_scores[lam]})
    errors = np.abs(predictions / truth - 1) * 100
    return {"mape_percent": float(errors.mean()), "median_percent": float(np.median(errors)),
            "p90_percent": float(np.quantile(errors, .9)), "predictions": predictions.tolist(),
            "truth": truth.tolist(), "per_subject_error_percent": errors.tolist(), "selected": chosen}


def main(root=Path("research-data")):
    data = Path(root)
    detector = base.FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = base.read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = base.reference_anchors(template, faces, uvs)
    base.endpoint.base_case = lambda *args: base.set_invariant_base(*args)
    real = base.endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    pan = base.endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    real_appearance = appearance_features(data, real)
    pan_appearance = appearance_features(data, pan)
    geometry_real = np.asarray([row["feature"] for row in real])
    geometry_pan = np.asarray([row["feature"] for row in pan])
    target = np.asarray([row["target_delta"] for row in real])
    xsets = {
        "geometry_only": (geometry_real, geometry_pan),
        "geometry_plus_local_gradient_crops": (np.c_[geometry_real, real_appearance], np.c_[geometry_pan, pan_appearance]),
    }
    lambdas = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    results = {}
    for name, (x_real, x_pan) in xsets.items():
        nested = evaluate_nested(x_real, target, real, lambdas)
        inner = []
        truth_real = np.asarray([row["truth_ratio"] for row in real])
        for lam in lambdas:
            fold_errors = []
            for held in range(len(real)):
                train_ids = [i for i in range(len(real)) if i != held]
                model = ridge_fit(x_real[train_ids], target[train_ids], lam)
                pred = corrected_values(model, [real[held]], x_real[[held]])[0]
                fold_errors.append(abs(pred / truth_real[held] - 1) * 100)
            inner.append(float(np.mean(fold_errors)))
        chosen = lambdas[int(np.argmin(inner))]
        model = ridge_fit(x_real, target, chosen)
        pan_pred = corrected_values(model, pan, x_pan)
        pan_truth = np.asarray([row["truth_ratio"] for row in pan])
        pan_err = np.abs(pan_pred / pan_truth - 1) * 100
        results[name] = {
            "feature_dimension": int(x_real.shape[1]),
            "nested_multiface_loso": nested,
            "full_multiface_selected_lambda": chosen,
            "multiface_loso_lambda_scores": {str(lam): score for lam, score in zip(lambdas, inner, strict=True)},
            "pan_shot": {"mape_percent": float(pan_err.mean()), "median_percent": float(np.median(pan_err)),
                         "p90_percent": float(np.quantile(pan_err, .9)), "predictions": pan_pred.tolist(),
                         "truth": pan_truth.tolist(), "per_subject_error_percent": pan_err.tolist()},
        }
    a = np.asarray(results["geometry_only"]["pan_shot"]["per_subject_error_percent"])
    b = np.asarray(results["geometry_plus_local_gradient_crops"]["pan_shot"]["per_subject_error_percent"])
    rng = np.random.default_rng(20261229)
    boot = (b - a)[rng.integers(len(a), size=(20000, len(a)))].mean(axis=1)
    results["paired_pan_crop_minus_geometry_ci95_pp"] = [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]
    results["paired_pan_crop_minus_geometry_mean_pp"] = float((b - a).mean())
    results["protocol"] = "five photos per subject; nested LOSO on Multiface; Pan Shot held out; only training-fold scan labels fit endpoint offsets"
    out = data / "endpoint-local-crop-cues.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
