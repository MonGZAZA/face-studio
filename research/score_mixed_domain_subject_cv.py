"""Subject-level CV for the mixed-domain ratio correction.

This is a stricter companion to score_mixed_domain_correction.py.  It selects
the real-photo training weight by leaving out one real subject at a time,
then freezes the selected model before scoring the independent Pan Shot set.
No Pan Shot references are used for selection.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_contour_fresh_v2 import triangulate
from score_cross_dataset_ratios import UV_BASE
from score_dense_benchmark import reference_anchors
from score_learned_multiview_correction import ast_cases, extract_case
from score_mixed_domain_correction import load_real, pred, weighted_ridge


def fresh_v1_truth(data: Path):
    root = data / "multiface-fresh-v1"
    manifest = json.loads((root / "input-manifest.json").read_text())
    marks = json.loads((root / "reference-marks.json").read_text())
    out = {}
    for item in manifest["rows"]:
        marked = [marks[item["identity"]][r["camera"]] for r in item["annotation_photos"]]
        pts = triangulate(item["annotation_photos"], marked)
        out[str(item["subject"])] = float(np.linalg.norm(pts[0] - pts[1]) / np.linalg.norm(pts[2] - pts[3]))
    return out


def load_groups(data: Path, detector, template, faces, uvs, anchors):
    cross = json.loads((data / "cross-dataset-ratios.json").read_text())
    held = {s: float(e["reference"]["measurements"][2]) for s, e in cross["multiface_heldout_cameras"].items()}
    expansion = {s: float(e["reference"]["measurements"][2]) for s, e in cross["multiface_expansion_cameras"].items()}
    fresh = {
        str(r["subject"]): float(r["reference"]["ratio"])
        for r in json.loads((data / "multiface-fresh-v2/contour-holdout-results-canny.json").read_text())["results"]
    }
    fresh1 = fresh_v1_truth(data)
    groups = {
        "heldout": load_real(data, "multiface-holdout", held, detector, template, faces, uvs, anchors),
        "expansion": load_real(data, "multiface-expansion", expansion, detector, template, faces, uvs, anchors),
        "fresh-v1": load_real(data, "multiface-fresh-v1", fresh1, detector, template, faces, uvs, anchors),
        "fresh-v2": load_real(data, "multiface-fresh-v2", fresh, detector, template, faces, uvs, anchors),
    }
    return {k: v for k, v in groups.items() if v}


def fit(ast, real, weight):
    rows = ast + real
    x = np.asarray([r["feature"] for r in rows])
    y = np.asarray([np.log(r["truth"] / r["raw"]) for r in rows])
    w = np.r_[np.ones(len(ast)), np.full(len(real), weight)]
    return weighted_ridge(x, y, w)


def score(model, rows):
    predicted = np.asarray([r["raw"] for r in rows]) * np.exp(pred(model, np.asarray([r["feature"] for r in rows])))
    truth = np.asarray([r["truth"] for r in rows])
    errors = np.abs(predicted / truth - 1.0) * 100.0
    return predicted, truth, errors


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    ast = ast_cases(data, detector, template, faces, uvs, anchors)
    groups = load_groups(data, detector, template, faces, uvs, anchors)
    real = [row for rows in groups.values() for row in rows]
    weights = (0.0, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0)

    subject_cv = {}
    for weight in weights:
        errors = []
        by_cohort = {name: [] for name in groups}
        for target in real:
            train = [row for row in real if row is not target]
            model = fit(ast, train, weight)
            _, _, target_error = score(model, [target])
            error = float(target_error[0])
            errors.append(error)
            by_cohort[next(name for name, rows in groups.items() if target in rows)].append(error)
        subject_cv[str(weight)] = {
            "mean_mape_percent": float(np.mean(errors)),
            "median_mape_percent": float(np.median(errors)),
            "subject_errors_percent": errors,
            "cohort_means_percent": {name: float(np.mean(vals)) for name, vals in by_cohort.items()},
        }
    chosen = min(weights, key=lambda w: subject_cv[str(w)]["mean_mape_percent"])
    model = fit(ast, real, chosen)

    pan_root = data / "pan-shot-final"
    manifest = json.loads((pan_root / "input-manifest.json").read_text())
    refs = {str(r["subject"]): float(r["truth_ratio"]) for r in json.loads((pan_root / "contour-results.json").read_text())["rows"]}
    run = data / "dense-benchmark/uvfacefusion/pan-shot-final-all"
    pan = []
    for item in manifest["rows"]:
        subject = str(item["subject"])
        if subject not in refs:
            continue
        frames = [cv2.imread(str(pan_root / "captures" / subject / f"{i}.png")) for i in range(5)]
        raw, feature = extract_case(frames, run / "subjects" / subject, template, faces, uvs, anchors, detector)
        pan.append({"subject": subject, "raw": raw, "feature": feature, "truth": refs[subject]})
    predicted, truth, errors = score(model, pan)
    uv_scale = json.loads((data / "cross-dataset-ratios.json").read_text())["ast_face"]["frozen_calibration_for_external"][UV_BASE]
    calibrated = np.asarray([row["raw"] for row in pan]) * uv_scale
    calibrated_errors = np.abs(calibrated / truth - 1.0) * 100.0
    rng = np.random.default_rng(20261221)
    deltas = errors - calibrated_errors
    boot = []
    for _ in range(20000):
        boot.append(float(np.mean(rng.choice(deltas, len(deltas), replace=True))))
    result = {
        "weights": list(weights),
        "chosen_real_weight": float(chosen),
        "training_real_subjects": len(real),
        "subject_cv": subject_cv,
        "pan_subjects": len(pan),
        "pan_mape_percent": float(np.mean(errors)),
        "pan_calibrated_uvfacefusion_mape_percent": float(np.mean(calibrated_errors)),
        "pan_delta_vs_calibrated_uv_pp": float(np.mean(errors) - np.mean(calibrated_errors)),
        "pan_delta_bootstrap_ci95_pp": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "pan_subjects_detail": [
            {"subject": row["subject"], "truth": float(row["truth"]), "raw": float(row["raw"]),
             "calibrated_uv": float(calibrated[i]), "adapted": float(predicted[i]),
             "calibrated_uv_error_percent": float(calibrated_errors[i]), "adapted_error_percent": float(errors[i]),
             "adapted_minus_calibrated_error_pp": float(deltas[i])}
            for i, row in enumerate(pan)
        ],
    }
    out = data / "mixed-domain-subject-cv.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
