"""Learn landmark-specific 3D endpoint offsets from real multiview references.

Unlike ratio calibration, this model predicts four 3D endpoint displacements in
the reconstructed mesh coordinate system.  Training targets come from the
independent Multiface reference points after undoing the mesh-to-camera
similarity registration.  Pan Shot is used only for the final transfer score.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from dense_ply_io import read_ply
from ratio_geometry import project
from ratio_multiview_refinement import photo_correspondences, register_to_cameras
from ratio_rtmpose import FaceLandmarks
from score_contour_fresh_v2 import triangulate
from score_dense_benchmark import measure, reference_anchors
from score_learned_multiview_correction import extract_case


def similarity(source, target):
    """Return scale, row-vector rotation and translation for source -> target."""
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    a = source - source_mean
    b = target - target_mean
    u, _, vh = np.linalg.svd(a.T @ b)
    hand = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vh))])
    rotation = (u @ hand @ vh).T
    scale = float(np.sum((a @ rotation.T) * b) / np.sum(a * a))
    offset = target_mean - scale * source_mean @ rotation.T
    return scale, rotation, offset


def inverse_points(points, scale, rotation, offset):
    return (np.asarray(points) - offset) @ rotation / scale


def ridge_fit(x, y, lam):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    z = (x - mean) / scale
    a = np.c_[np.ones(len(z)), z]
    penalty = np.diag([0.0] + [lam] * z.shape[1])
    beta = np.linalg.solve(a.T @ a + penalty, a.T @ y)
    return mean, scale, beta


def ridge_predict(model, x):
    mean, scale, beta = model
    return np.c_[np.ones(len(x)), (x - mean) / scale] @ beta


def base_case(data, dataset, subject, detector, template, faces, uvs, anchors):
    root = data / dataset
    frames = [cv2.imread(str(root / "captures" / str(subject) / f"{i}.png")) for i in range(5)]
    run = data / "dense-benchmark/uvfacefusion" / f"{dataset}-all"
    folder = run / "subjects" / str(subject)
    raw, feature = extract_case(frames, folder, template, faces, uvs, anchors, detector)
    vertices, returned = read_ply(folder / "result.ply")
    if not np.array_equal(returned, faces):
        raise ValueError("unexpected UVFaceFusion topology")
    _, points = measure(vertices, anchors)
    return {"dataset": dataset, "subject": str(subject), "raw": raw, "feature": feature, "vertices": vertices, "points": points}


def registered_reference(data, row, base, reference_points, template):
    """Map an independent world-space reference into the UV mesh frame."""
    root = data / row["dataset"]
    frames = [cv2.imread(str(root / "captures" / str(row["subject"]) / f"{i}.png")) for i in range(5)]
    folder = data / "dense-benchmark/uvfacefusion" / f"{row['dataset']}-all" / "subjects" / str(row["subject"])
    ids, pixels = photo_correspondences(folder, template, row["uvs"], frames)
    projections = np.asarray([np.asarray(photo["intrinsics"]) @ np.asarray(photo["extrinsics"]) for photo in row["photos"]])
    aligned, _ = register_to_cameras(base["vertices"], projections, ids, pixels)
    scale, rotation, offset = similarity(base["vertices"], aligned)
    return inverse_points(reference_points, scale, rotation, offset)


def make_real_rows(data, detector, template, faces, uvs, anchors):
    rows = []
    cross = json.loads((data / "cross-dataset-ratios.json").read_text())
    for dataset, table in (("multiface-holdout", cross["multiface_heldout_cameras"]), ("multiface-expansion", cross["multiface_expansion_cameras"])):
        manifest = json.loads((data / dataset / "input-manifest.json").read_text())
        manifest_rows = {str(r["subject"]): r for r in manifest["rows"]}
        for subject, entry in table.items():
            item = manifest_rows[str(subject)]
            item = {**item, "dataset": dataset, "subject": str(subject), "uvs": uvs}
            try:
                base = base_case(data, dataset, subject, detector, template, faces, uvs, anchors)
            except ValueError:
                continue
            target = registered_reference(data, item, base, entry["reference"]["reference_points_mm"], template)
            delta = (target - base["points"]) / np.linalg.norm(base["points"][2] - base["points"][3])
            rows.append({**base, "target_delta": delta.ravel(), "truth_ratio": float(entry["reference"]["measurements"][2])})

    # The fresh cohorts have independently marked reference cameras.
    for dataset in ("multiface-fresh-v1", "multiface-fresh-v2"):
        root = data / dataset
        manifest = json.loads((root / "input-manifest.json").read_text())
        marks = json.loads((root / "reference-marks.json").read_text())
        for item in manifest["rows"]:
            subject = str(item["subject"])
            marked = [marks[item["identity"]][r["camera"]] for r in item["annotation_photos"]]
            reference_points = triangulate(item["annotation_photos"], marked)
            item2 = {**item, "dataset": dataset, "subject": subject, "uvs": uvs}
            try:
                base = base_case(data, dataset, subject, detector, template, faces, uvs, anchors)
            except ValueError:
                continue
            target = registered_reference(data, item2, base, reference_points, template)
            delta = (target - base["points"]) / np.linalg.norm(base["points"][2] - base["points"][3])
            ratio = float(np.linalg.norm(reference_points[0] - reference_points[1]) / np.linalg.norm(reference_points[2] - reference_points[3]))
            rows.append({**base, "target_delta": delta.ravel(), "truth_ratio": ratio})
    return rows


def make_pan_rows(data, detector, template, faces, uvs, anchors):
    dataset = "pan-shot-final"
    root = data / dataset
    manifest = json.loads((root / "input-manifest.json").read_text())
    refs = {str(r["subject"]): float(r["truth_ratio"]) for r in json.loads((root / "contour-results.json").read_text())["rows"]}
    rows = []
    for item in manifest["rows"]:
        subject = str(item["subject"])
        if subject not in refs:
            continue
        try:
            base = base_case(data, dataset, subject, detector, template, faces, uvs, anchors)
        except ValueError:
            continue
        rows.append({**base, "truth_ratio": refs[subject]})
    return rows


def corrected_ratios(model, rows):
    offsets = ridge_predict(model, np.asarray([row["feature"] for row in rows]))
    values = []
    for row, offset in zip(rows, offsets, strict=True):
        scale = np.linalg.norm(row["points"][2] - row["points"][3])
        points = row["points"] + offset.reshape(4, 3) * scale
        values.append(np.linalg.norm(points[0] - points[1]) / np.linalg.norm(points[2] - points[3]))
    return np.asarray(values)


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    real = make_real_rows(data, detector, template, faces, uvs, anchors)
    pan = make_pan_rows(data, detector, template, faces, uvs, anchors)
    lambdas = (0.01, 0.1, 1.0, 10.0, 100.0)
    cv = {}
    x_all = np.asarray([row["feature"] for row in real])
    y_all = np.asarray([row["target_delta"] for row in real])
    truth_all = np.asarray([row["truth_ratio"] for row in real])
    for lam in lambdas:
        errors = []
        for index, target in enumerate(real):
            train = [row for i, row in enumerate(real) if i != index]
            model = ridge_fit(np.asarray([r["feature"] for r in train]), np.asarray([r["target_delta"] for r in train]), lam)
            prediction = corrected_ratios(model, [target])[0]
            errors.append(float(abs(prediction / target["truth_ratio"] - 1) * 100))
        cv[str(lam)] = {"mean_mape_percent": float(np.mean(errors)), "subject_errors_percent": errors}
    chosen = min(lambdas, key=lambda lam: cv[str(lam)]["mean_mape_percent"])
    model = ridge_fit(x_all, y_all, chosen)
    pan_pred = corrected_ratios(model, pan)
    truth = np.asarray([row["truth_ratio"] for row in pan])
    raw = np.asarray([row["raw"] for row in pan])
    ratio_results = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    original = np.asarray([ratio_results[row["subject"]]["predictions"]["Original Face Studio"] for row in pan])
    uv = np.asarray([ratio_results[row["subject"]]["predictions"]["UVFaceFusion + AST-Face calibration"] for row in pan])
    intervals = np.asarray([ratio_results[row["subject"]]["reference"]["ratio_interval"] for row in pan])
    rng = np.random.default_rng(20261221)
    sampled = rng.uniform(intervals[:, 0], intervals[:, 1], size=(20000, len(pan)))
    endpoint_errors = np.abs(pan_pred[None, :] / sampled - 1.0) * 100.0
    original_errors = np.abs(original[None, :] / sampled - 1.0) * 100.0
    uv_errors = np.abs(uv[None, :] / sampled - 1.0) * 100.0
    endpoint_minus_original = endpoint_errors.mean(axis=1) - original_errors.mean(axis=1)
    endpoint_minus_uv = endpoint_errors.mean(axis=1) - uv_errors.mean(axis=1)
    output = {
        "real_subjects": len(real), "chosen_lambda": float(chosen), "cv": cv,
        "pan_subjects": len(pan),
        "raw_uvfacefusion_mape_percent": float(np.mean(np.abs(raw / truth - 1) * 100)),
        "calibrated_uvfacefusion_mape_percent": float(np.mean(np.abs(uv / truth - 1) * 100)),
        "original_face_studio_mape_percent": float(np.mean(np.abs(original / truth - 1) * 100)),
        "endpoint_offset_head_mape_percent": float(np.mean(np.abs(pan_pred / truth - 1) * 100)),
        "endpoint_minus_original_pp": float(np.mean(np.abs(pan_pred / truth - 1) * 100) - np.mean(np.abs(original / truth - 1) * 100)),
        "endpoint_minus_calibrated_uv_pp": float(np.mean(np.abs(pan_pred / truth - 1) * 100) - np.mean(np.abs(uv / truth - 1) * 100)),
        "reference_interval_endpoint_minus_original_mean_pp": float(endpoint_minus_original.mean()),
        "reference_interval_endpoint_minus_original_ci95_pp": [float(np.quantile(endpoint_minus_original, .025)), float(np.quantile(endpoint_minus_original, .975))],
        "reference_interval_endpoint_minus_calibrated_uv_mean_pp": float(endpoint_minus_uv.mean()),
        "reference_interval_endpoint_minus_calibrated_uv_ci95_pp": [float(np.quantile(endpoint_minus_uv, .025)), float(np.quantile(endpoint_minus_uv, .975))],
        "subjects": [{"subject": row["subject"], "raw": float(raw[i]), "predicted": float(pan_pred[i]), "truth": float(truth[i])} for i, row in enumerate(pan)],
    }
    (data / "endpoint-offset-head.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
