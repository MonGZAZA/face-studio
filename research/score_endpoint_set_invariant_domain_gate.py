"""Evaluate a frozen feature-domain gate for the set-invariant endpoint head."""
import json
from pathlib import Path

import numpy as np

import score_endpoint_offset_head as endpoint
from score_endpoint_set_invariant import set_invariant_base
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors


def fit_model(rows):
    return endpoint.ridge_fit(np.asarray([r["feature"] for r in rows]),
                              np.asarray([r["target_delta"] for r in rows]), 100.0)


def distance(feature, train):
    x = np.asarray([r["feature"] for r in train])
    scale = x.std(axis=0); scale[scale < 1e-8] = 1.0
    return float(np.sqrt(np.mean(((feature - x.mean(axis=0)) / scale) ** 2)))


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda data_, dataset, subject, detector_, template_, faces_, uvs_, anchors_: set_invariant_base(
        data_, dataset, subject, detector_, template_, faces_, uvs_, anchors_)
    real = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    ratio_results = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    first = next(iter(ratio_results.values()))
    calibration = float(first["predictions"]["UVFaceFusion + AST-Face calibration"] / first["predictions"]["UVFaceFusion"])
    cv_rows = []
    for index, target in enumerate(real):
        train = [row for i, row in enumerate(real) if i != index]
        model = fit_model(train)
        ep = float(endpoint.corrected_ratios(model, [target])[0])
        uv = float(target["raw"] * calibration)
        cv_rows.append({"distance": distance(target["feature"], train), "endpoint": ep, "uv": uv,
                        "truth": float(target["truth_ratio"])})
    candidates = sorted({0.0, *[row["distance"] for row in cv_rows], float("inf")})
    cv = {}
    for threshold in candidates:
        values = [row["endpoint"] if row["distance"] <= threshold else row["uv"] for row in cv_rows]
        errors = [abs(value / row["truth"] - 1) * 100 for value, row in zip(values, cv_rows, strict=True)]
        cv[str(threshold)] = {"mean_mape_percent": float(np.mean(errors)), "subject_errors_percent": errors}
    chosen = min(candidates, key=lambda threshold: cv[str(threshold)]["mean_mape_percent"])
    model = fit_model(real)

    def predict(row):
        ep = float(endpoint.corrected_ratios(model, [row])[0])
        uv = float(row["raw"] * calibration)
        dist = distance(row["feature"], real)
        return ep if dist <= chosen else uv, ep, uv, dist

    output = {"training_real_subjects": len(real), "calibration_scalar": calibration,
              "chosen_distance_threshold": float(chosen), "cv": cv, "cohorts": {}}

    pan = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    rows = []
    for row in pan:
        pred, ep, uv, dist = predict(row)
        truth = float(ratio_results[row["subject"]]["reference"]["ratio"])
        rows.append({"subject": row["subject"], "prediction": pred, "endpoint": ep, "uv": uv, "distance": dist,
                     "error_percent": abs(pred / truth - 1) * 100, "truth_ratio": truth})
    output["cohorts"]["pan-shot-final"] = {"subjects": len(rows), "mape_percent": float(np.mean([r["error_percent"] for r in rows])), "rows": rows}

    ref4 = json.loads((data / "4dmaja-real/ratio-results.json").read_text())["subjects"]["0"]
    row4 = endpoint.base_case(data, "4dmaja-real", "0", detector, template, faces, uvs, anchors)
    pred, ep, uv, dist = predict(row4); truth = float(ref4["reference"]["ratio"])
    output["cohorts"]["4dmaja-real"] = {"prediction": pred, "endpoint": ep, "uv": uv, "distance": dist,
        "truth_ratio": truth, "error_percent": abs(pred / truth - 1) * 100}

    cross = json.loads((data / "cross-dataset-ratios.json").read_text())
    for dataset, key in (("stirling-public", "stirling_public"), ("cafca-sample", "cafca_synthetic")):
        rows = []
        for subject, entry in cross[key].items():
            try:
                row = endpoint.base_case(data, dataset, subject, detector, template, faces, uvs, anchors)
            except (ValueError, FileNotFoundError):
                continue
            pred, ep, uv, dist = predict(row); truth = float(entry["reference"]["measurements"][2])
            rows.append({"subject": subject, "prediction": pred, "endpoint": ep, "uv": uv, "distance": dist,
                         "truth_ratio": truth, "error_percent": abs(pred / truth - 1) * 100})
        output["cohorts"][dataset] = {"subjects": len(rows), "mape_percent": float(np.mean([r["error_percent"] for r in rows])) if rows else None, "rows": rows}
    path = data / "endpoint-set-invariant-domain-gate.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
