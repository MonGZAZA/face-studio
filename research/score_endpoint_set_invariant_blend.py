"""Select a leakage-safe blend of the endpoint head and calibrated UVFaceFusion."""
import json
from pathlib import Path

import numpy as np

import score_endpoint_offset_head as endpoint
from score_endpoint_set_invariant import set_invariant_base
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors


def fit_model(rows, lam=100.0):
    return endpoint.ridge_fit(np.asarray([r["feature"] for r in rows]),
                              np.asarray([r["target_delta"] for r in rows]), lam)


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
    # Frozen AST-Face scalar used by the existing UVFaceFusion external benchmark.
    ratio_results = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    first_ratio = next(iter(ratio_results.values()))
    calibration = float(first_ratio["predictions"]["UVFaceFusion + AST-Face calibration"] /
                        first_ratio["predictions"]["UVFaceFusion"])
    # Leave-one-real-subject-out selection; no external labels are consulted.
    weights = np.linspace(0.0, 1.0, 21)
    cv = {}
    for weight in weights:
        errors = []
        for index, target in enumerate(real):
            train = [row for i, row in enumerate(real) if i != index]
            model = fit_model(train)
            predicted = endpoint.corrected_ratios(model, [target])[0]
            uv = target["raw"] * calibration
            blend = weight * predicted + (1.0 - weight) * uv
            errors.append(abs(blend / target["truth_ratio"] - 1) * 100)
        cv[f"{weight:.2f}"] = {"mean_mape_percent": float(np.mean(errors)), "subject_errors_percent": [float(x) for x in errors]}
    chosen = float(weights[np.argmin([cv[f"{w:.2f}"]["mean_mape_percent"] for w in weights])])
    model = fit_model(real)

    def score_pair(endpoint_ratio, uv_ratio, truth):
        blend = chosen * endpoint_ratio + (1.0 - chosen) * uv_ratio
        return {"truth_ratio": float(truth), "endpoint_ratio": float(endpoint_ratio), "calibrated_uv_ratio": float(uv_ratio),
                "blend_ratio": float(blend), "endpoint_error_percent": float(abs(endpoint_ratio / truth - 1) * 100),
                "calibrated_uv_error_percent": float(abs(uv_ratio / truth - 1) * 100),
                "blend_error_percent": float(abs(blend / truth - 1) * 100)}

    output = {"training_real_subjects": len(real), "calibration_scalar": calibration,
              "chosen_endpoint_weight": chosen, "cv": cv, "cohorts": {}}
    pan = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    pan_pred = endpoint.corrected_ratios(model, pan)
    pan_rows = []
    for row, pred in zip(pan, pan_pred, strict=True):
        entry = ratio_results[row["subject"]]
        pan_rows.append({"subject": row["subject"], **score_pair(pred, entry["predictions"]["UVFaceFusion + AST-Face calibration"], entry["reference"]["ratio"])})
    output["cohorts"]["pan-shot-final"] = {"subjects": len(pan_rows), "rows": pan_rows,
        "endpoint_mape_percent": float(np.mean([r["endpoint_error_percent"] for r in pan_rows])),
        "calibrated_uvfacefusion_mape_percent": float(np.mean([r["calibrated_uv_error_percent"] for r in pan_rows])),
        "blend_mape_percent": float(np.mean([r["blend_error_percent"] for r in pan_rows]))}

    ref4 = json.loads((data / "4dmaja-real/ratio-results.json").read_text())["subjects"]["0"]
    row4 = endpoint.base_case(data, "4dmaja-real", "0", detector, template, faces, uvs, anchors)
    pred4 = endpoint.corrected_ratios(model, [row4])[0]
    output["cohorts"]["4dmaja-real"] = score_pair(pred4, ref4["predictions"]["UVFaceFusion + AST-Face calibration"], ref4["reference"]["ratio"])

    cross = json.loads((data / "cross-dataset-ratios.json").read_text())
    for dataset, key in (("stirling-public", "stirling_public"), ("cafca-sample", "cafca_synthetic")):
        rows = []
        for subject, entry in cross[key].items():
            try:
                row = endpoint.base_case(data, dataset, subject, detector, template, faces, uvs, anchors)
            except (ValueError, FileNotFoundError):
                continue
            pred = endpoint.corrected_ratios(model, [row])[0]
            uv = entry["ratio_results"].get("UVFaceFusion + AST-Face calibration")
            if uv is None:
                continue
            rows.append({"subject": subject, **score_pair(pred, uv["ratio"], entry["reference"]["measurements"][2])})
        output["cohorts"][dataset] = {"subjects": len(rows), "rows": rows,
            "endpoint_mape_percent": float(np.mean([r["endpoint_error_percent"] for r in rows])) if rows else None,
            "calibrated_uvfacefusion_mape_percent": float(np.mean([r["calibrated_uv_error_percent"] for r in rows])) if rows else None,
            "blend_mape_percent": float(np.mean([r["blend_error_percent"] for r in rows])) if rows else None}
    path = data / "endpoint-set-invariant-blend.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
