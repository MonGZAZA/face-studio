"""Train a two-output width correction head with real-photo adaptation.

The head predicts separate log corrections for nasal width and inner-eye
distance.  A subject-level CV selects the real-photo weight.  The final model
is frozen before Pan Shot scoring, so no Pan Shot labels influence selection.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_contour_fresh_v2 import triangulate
from score_dense_benchmark import measure, reference_anchors
from score_learned_multiview_correction import extract_case
from score_mixed_domain_correction import weighted_ridge, pred
from score_component_head import component_rows


def add_target(row, widths):
    target = np.asarray(widths, dtype=float)
    target = target / target.sum()
    return {**row, "target": np.log(target / np.asarray([row["raw"], 1.0]))}


def fit(rows, weight):
    x = np.asarray([r["feature"] for r in rows])
    y = np.asarray([r["target"] for r in rows])
    w = np.r_[np.ones(sum(r["domain"] == "ast" for r in rows)), np.full(sum(r["domain"] == "real" for r in rows), weight)]
    return weighted_ridge(x, y, w, lam=10.)


def ratio_scores(model, rows):
    delta = pred(model, np.asarray([r["feature"] for r in rows]))
    values = np.asarray([r["raw"] for r in rows]) * np.exp(delta[:, 0] - delta[:, 1])
    truth = np.asarray([r["truth_ratio"] for r in rows])
    return values, truth, np.abs(values / truth - 1.) * 100.


def reference_widths(points):
    pts = np.asarray(points, dtype=float)
    return [float(np.linalg.norm(pts[0] - pts[1])), float(np.linalg.norm(pts[2] - pts[3]))]


def real_rows(data, detector, template, faces, uvs, anchors):
    cross = json.loads((data / "cross-dataset-ratios.json").read_text())
    groups = []
    for dataset, entries in (("multiface-holdout", cross["multiface_heldout_cameras"]), ("multiface-expansion", cross["multiface_expansion_cameras"])):
        root = data / dataset
        manifest = json.loads((root / "input-manifest.json").read_text())
        run = data / "dense-benchmark/uvfacefusion" / f"{dataset}-all"
        for item in manifest["rows"]:
            subject = str(item["subject"])
            if subject not in entries:
                continue
            frames = [cv2.imread(str(root / "captures" / subject / f"{i}.png")) for i in range(5)]
            raw, feature = extract_case(frames, run / "subjects" / subject, template, faces, uvs, anchors, detector)
            ref = entries[subject]["reference"]
            row = {"subject": subject, "raw": raw, "feature": feature, "truth_ratio": float(ref["measurements"][2]), "domain": "real"}
            groups.append(add_target(row, ref["measurements"][:2]))

    # Fresh-v2 references expose physical component widths directly.
    root = data / "multiface-fresh-v2"
    fresh = json.loads((root / "contour-holdout-results-canny.json").read_text())["results"]
    run = data / "dense-benchmark/uvfacefusion/multiface-fresh-v2-all"
    for refrow in fresh:
        subject = str(refrow["subject"])
        frames = [cv2.imread(str(root / "captures" / subject / f"{i}.png")) for i in range(5)]
        raw, feature = extract_case(frames, run / "subjects" / subject, template, faces, uvs, anchors, detector)
        ref = refrow["reference"]
        row = {"subject": subject, "raw": raw, "feature": feature, "truth_ratio": float(ref["ratio"]), "domain": "real"}
        groups.append(add_target(row, [ref["nasal_width_mm"], ref["inner_eye_distance_mm"]]))

    # Fresh-v1 references are triangulated from the three marked cameras.
    root = data / "multiface-fresh-v1"
    manifest = json.loads((root / "input-manifest.json").read_text())
    marks = json.loads((root / "reference-marks.json").read_text())
    run = data / "dense-benchmark/uvfacefusion/multiface-fresh-v1-all"
    for item in manifest["rows"]:
        subject = str(item["subject"])
        marked = [marks[item["identity"]][r["camera"]] for r in item["annotation_photos"]]
        pts = triangulate(item["annotation_photos"], marked)
        widths = reference_widths(pts)
        truth_ratio = widths[0] / widths[1]
        frames = [cv2.imread(str(root / "captures" / subject / f"{i}.png")) for i in range(5)]
        try:
            raw, feature = extract_case(frames, run / "subjects" / subject, template, faces, uvs, anchors, detector)
        except ValueError:
            continue
        row = {"subject": subject, "raw": raw, "feature": feature, "truth_ratio": truth_ratio, "domain": "real"}
        groups.append(add_target(row, widths))
    return groups


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    ast = component_rows(data, detector, template, faces, uvs, anchors)
    for row in ast:
        row["domain"] = "ast"

    real = real_rows(data, detector, template, faces, uvs, anchors)
    weights = (0.0, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0)
    cv = {}
    for weight in weights:
        errors = []
        for index, target in enumerate(real):
            model = fit(ast + [row for i, row in enumerate(real) if i != index], weight)
            _, _, error = ratio_scores(model, [target])
            errors.append(float(error[0]))
        cv[str(weight)] = {"mean_mape_percent": float(np.mean(errors)), "subject_errors_percent": errors}
    chosen = min(weights, key=lambda w: cv[str(w)]["mean_mape_percent"])
    model = fit(ast + real, chosen)

    pan_root = data / "pan-shot-final"
    manifest = json.loads((pan_root / "input-manifest.json").read_text())
    refs = {str(r["subject"]): r for r in json.loads((pan_root / "contour-results.json").read_text())["rows"]}
    ratio_results = json.loads((pan_root / "ratio-results.json").read_text())
    run = data / "dense-benchmark/uvfacefusion/pan-shot-final-all"
    pan = []
    for item in manifest["rows"]:
        subject = str(item["subject"])
        if subject not in refs:
            continue
        frames = [cv2.imread(str(pan_root / "captures" / subject / f"{i}.png")) for i in range(5)]
        raw, feature = extract_case(frames, run / "subjects" / subject, template, faces, uvs, anchors, detector)
        reference = ratio_results["subjects"][subject]["reference"]
        widths = reference.get("approximate_widths_mm")
        row = {"subject": subject, "raw": raw, "feature": feature, "truth_ratio": float(refs[subject]["truth_ratio"]), "domain": "real"}
        if widths:
            row = add_target(row, widths)
        pan.append(row)
    predicted, truth, errors = ratio_scores(model, pan)
    uv_scale = json.loads((data / "cross-dataset-ratios.json").read_text())["ast_face"]["frozen_calibration_for_external"]["UVFaceFusion"]
    uv = np.asarray([r["raw"] for r in pan]) * uv_scale
    uv_errors = np.abs(uv / truth - 1.) * 100.
    original = np.asarray([ratio_results["subjects"][r["subject"]]["predictions"]["Original Face Studio"] for r in pan])
    original_errors = np.abs(original / truth - 1.) * 100.
    output = {
        "real_subjects": len(real), "chosen_real_weight": float(chosen), "subject_cv": cv,
        "pan_subjects": len(pan), "pan_component_head_mape_percent": float(np.mean(errors)),
        "pan_calibrated_uvfacefusion_mape_percent": float(np.mean(uv_errors)),
        "pan_original_face_studio_mape_percent": float(np.mean(original_errors)),
        "pan_component_minus_calibrated_uv_pp": float(np.mean(errors) - np.mean(uv_errors)),
        "pan_subjects_detail": [
            {"subject": r["subject"], "truth": float(truth[i]), "predicted": float(predicted[i]),
             "component_error_percent": float(errors[i]), "calibrated_uv_error_percent": float(uv_errors[i]),
             "original_error_percent": float(original_errors[i])}
            for i, r in enumerate(pan)
        ],
    }
    (data / "multitask-component-adaptation.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
