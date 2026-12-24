"""Scan-score all two-view mesh methods with common alignment and samples."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from dense_ply_io import read_ply
from score_dense_benchmark import reference_anchors
from score_realdenseface_shape_correction_surface import (
    DATA, FLAME_ASSETS, REGISTRATIONS, bootstrap, ratio,
    sample_surface, similarity_transform, surface_metrics,
)
from score_realdenseface_dense_uv_correction import measurements as measure_mesh

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = DATA / "realdenseface-two-view-dense-shape-correction-predictions.json"
HYBRID = DATA / "two-view-uvbase-component-ratio-hybrid.json"
UV_ROOT = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-validation-all/subjects"
OUT = DATA / "realdenseface-two-view-scan-comparison.json"
ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)


def align(points: np.ndarray, source_anchors: np.ndarray, target_anchors: np.ndarray) -> np.ndarray:
    rotation, scale, translation = similarity_transform(source_anchors, target_anchors)
    return scale * points @ rotation + translation


def ratio_from_anchors(points: np.ndarray) -> float:
    return float(np.linalg.norm(points[0] - points[1]) / np.linalg.norm(points[2] - points[3]))


def local_surface_metrics(pred: np.ndarray, truth: np.ndarray, center: np.ndarray, iwd: float) -> dict[str, float]:
    radius = 2.0 * iwd
    p = pred[np.linalg.norm(pred - center, axis=1) <= radius]
    t = truth[np.linalg.norm(truth - center, axis=1) <= radius]
    if min(len(p), len(t)) < 100:
        raise ValueError("Nose-region surface mask is too sparse")
    d = np.r_[cKDTree(t).query(p, workers=-1)[0], cKDTree(p).query(t, workers=-1)[0]]
    return {"symmetricChamferMeanPercentIwd": float(d.mean() / iwd * 100),
            "symmetricChamferP90PercentIwd": float(np.quantile(d, .9) / iwd * 100),
            "predictionSamples": int(len(p)), "referenceSamples": int(len(t))}


def metric_row(mesh: np.ndarray, mesh_faces: np.ndarray, model_anchors: np.ndarray,
               scan_points: np.ndarray, scan_faces: np.ndarray, scan_anchor: np.ndarray,
               iwd: float, seed: int) -> dict:
    aligned = align(mesh, model_anchors, scan_anchor)
    predicted_sample = sample_surface(aligned, mesh_faces, seed)
    scan_sample = sample_surface(scan_points, scan_faces, seed + 1)
    center = scan_anchor[:2].mean(axis=0)
    return {"ratio": ratio_from_anchors(model_anchors),
            "surfaceMeanMm": surface_metrics(predicted_sample, scan_sample)["mean_mm"],
            "noseSurface": local_surface_metrics(predicted_sample, scan_sample, center, iwd)}


def summarize(rows: list[dict], method: str, metric: str) -> dict:
    by_subject = []
    for subject in sorted({int(r["subject"]) for r in rows}):
        cases = [r for r in rows if int(r["subject"]) == subject]
        by_subject.append(float(np.mean([r["methods"][method][metric] for r in cases])))
    return {"independentSubjects": len(by_subject), "mean": float(np.mean(by_subject)),
            "median": float(np.median(by_subject)), "subjectBootstrapCi95": bootstrap(np.asarray(by_subject), 82161)}


def main() -> None:
    prediction = json.loads(PREDICTIONS.read_text(encoding="utf-8"))
    hybrid_data = json.loads(HYBRID.read_text(encoding="utf-8"))
    hybrid_by_subject = {int(r["subject"]): r for r in hybrid_data["validationRows"]}
    refs = json.loads((DATA / "realdenseface-av256-validation/reference-ratios.json").read_text(encoding="utf-8"))["subjects"]
    scan_faces = np.load(FLAME_ASSETS, allow_pickle=False)["faces"].astype(np.int64)
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    uv = np.load(DATA / "UVFaceFusion/assets/canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(uv_template, uv_faces, uv)
    uv_anchor_points = np.stack([np.asarray(a["weights"]) @ uv_template[np.asarray(a["face"], dtype=np.int64)] for a in uv_anchors])
    rows = []
    for item in prediction["rows"]:
        subject = int(item["subject"])
        registration = np.load(REGISTRATIONS / f"{item['sourceSubject']}.npz", allow_pickle=False)
        frame = np.flatnonzero(registration["frame_ids"].astype(str) == str(item["sourceFrame"]))
        if len(frame) != 1:
            raise ValueError(f"Missing registered scan for {subject}")
        scan = registration["vertices_world"][int(frame[0])].astype(np.float64)
        scan_anchor = np.asarray(item["referencePointsWorld"], dtype=np.float64)
        iwd = float(np.linalg.norm(scan_anchor[2] - scan_anchor[3]))
        scan_sample = sample_surface(scan, scan_faces, 4221 + subject)
        fs_faces = np.asarray(item["triangles"], dtype=np.int64)
        methods = {}
        for name, key in (("Face Studio", "positionsCm"),
                          ("Coordinate correction", "coordinateCorrectedPositionsCm"),
                          ("Dense-shape correction", "denseShapeCuePositionsCm")):
            points = np.asarray(item[key], dtype=np.float64).reshape(468, 3) * 10.
            model_anchors = points[ANCHORS]
            aligned = align(points, model_anchors, scan_anchor)
            predicted_sample = sample_surface(aligned, fs_faces, 5211 + subject)
            methods[name] = {"ratio": float(ratio(points)),
                             "surfaceMeanMm": surface_metrics(predicted_sample, scan_sample)["mean_mm"],
                             "noseSurface": local_surface_metrics(predicted_sample, scan_sample,
                                                                   scan_anchor[:2].mean(axis=0), iwd)}
            methods[name]["noseSurfaceMeanPercentIwd"] = methods[name]["noseSurface"]["symmetricChamferMeanPercentIwd"]
        uv_mesh, uv_topology = read_ply(UV_ROOT / str(subject) / "result.ply")
        if not np.array_equal(uv_topology, uv_faces):
            raise ValueError(f"UVFaceFusion topology mismatch for {subject}")
        uv_scan_anchors = np.stack([np.asarray(a["weights"]) @ uv_mesh[np.asarray(a["face"], dtype=np.int64)] for a in uv_anchors])
        aligned_uv = align(uv_mesh, uv_scan_anchors, scan_anchor)
        uv_sample = sample_surface(aligned_uv, uv_faces.astype(np.int64), 5211 + subject)
        methods["UVFaceFusion"] = {"ratio": ratio_from_anchors(uv_scan_anchors),
                                    "surfaceMeanMm": surface_metrics(uv_sample, scan_sample)["mean_mm"],
                                    "noseSurface": local_surface_metrics(uv_sample, scan_sample,
                                                                          scan_anchor[:2].mean(axis=0), iwd)}
        methods["UVFaceFusion"]["noseSurfaceMeanPercentIwd"] = methods["UVFaceFusion"]["noseSurface"]["symmetricChamferMeanPercentIwd"]
        hybrid_row = hybrid_by_subject[subject]
        hybrid_mesh = np.asarray(hybrid_row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
        hybrid_anchors = hybrid_mesh[ANCHORS]
        hybrid_aligned = align(hybrid_mesh, hybrid_anchors, scan_anchor)
        hybrid_sample = sample_surface(hybrid_aligned, fs_faces, 6211 + subject)
        methods["UV surface blend + component ratio warp"] = {
            "ratio": ratio(hybrid_mesh / 10.),
            "surfaceMeanMm": surface_metrics(hybrid_sample, scan_sample)["mean_mm"],
            "noseSurface": local_surface_metrics(hybrid_sample, scan_sample, scan_anchor[:2].mean(axis=0), iwd)}
        methods["UV surface blend + component ratio warp"]["noseSurfaceMeanPercentIwd"] = methods["UV surface blend + component ratio warp"]["noseSurface"]["symmetricChamferMeanPercentIwd"]
        reference_ratio = float(refs[str(subject)]["ratio"])
        for values in methods.values():
            values["ratioApePercent"] = abs(values["ratio"] / reference_ratio - 1) * 100
        rows.append({"subject": subject, "referenceRatio": reference_ratio,
                     "captureViews": item.get("originalViews", [0, 4]), "methods": methods,
                     "meshMeasurementTargetMaeMm": {
                         name: {key: abs(measurements[key] - item["meshMeasurements"]["registeredTargetWithDirectScanAnchors"][key]) * 10.
                                for key in ("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm")}
                         for name, measurements in (("Face Studio", measure_mesh(item["positionsCm"])),
                                                    ("coordinateOnly", item["meshMeasurements"]["coordinateOnlyDirectAnchorControl"]),
                                                    ("denseShape", item["meshMeasurements"]["denseShapeCueSelected"]))}})

    names = ("Face Studio", "Coordinate correction", "Dense-shape correction", "UVFaceFusion", "UV surface blend + component ratio warp")
    target_mesh_key = {"Face Studio": "Face Studio", "Coordinate correction": "coordinateOnly",
                       "Dense-shape correction": "denseShape"}
    summary = {name: {
        "ratioMapePercent": summarize(rows, name, "ratioApePercent"),
        "surfaceMeanMm": summarize(rows, name, "surfaceMeanMm"),
        "noseSurfaceMeanPercentIwd": summarize(rows, name, "noseSurfaceMeanPercentIwd")["mean"],
        "noseSurfaceSubjectBootstrapCi95": summarize(rows, name, "noseSurfaceMeanPercentIwd")["subjectBootstrapCi95"],
        "measurementMaeMm": ({metric: float(np.mean([r["meshMeasurementTargetMaeMm"][target_mesh_key[name]][metric]
            for r in rows])) for metric in ("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm")}
            if name in target_mesh_key else None),
    } for name in names}
    deltas = {}
    for candidate in ("Coordinate correction", "Dense-shape correction", "UVFaceFusion", "UV surface blend + component ratio warp"):
        for baseline in ("Face Studio", "Coordinate correction", "UVFaceFusion"):
            if candidate == baseline:
                continue
            for metric in ("ratioApePercent", "surfaceMeanMm", "noseSurfaceMeanPercentIwd"):
                subject_deltas = []
                for subject in sorted({r["subject"] for r in rows}):
                    subject_rows = [r for r in rows if r["subject"] == subject]
                    subject_deltas.append(float(np.mean([r["methods"][candidate][metric] - r["methods"][baseline][metric] for r in subject_rows])))
                suffix = "pp" if metric == "ratioApePercent" else "mm" if metric == "surfaceMeanMm" else "%IWD"
                deltas[f"{candidate} minus {baseline} {metric}"] = {"meanDelta": float(np.mean(subject_deltas)),
                    "unit": suffix, "subjectDeltas": subject_deltas,
                    "subjectBootstrapCi95": bootstrap(np.asarray(subject_deltas), 82611 + len(deltas))}
    output = {"dataset": "RealDenseFace-Ava256 validation, fixed two-view input protocol", "subjects": len({r["subject"] for r in rows}),
              "viewProtocol": "The same original images 0 and 4 drive Face Studio and UVFaceFusion for all 232 train and 11 validation identities.",
              "alignment": "All mesh methods aligned to the same four scan-derived alar and inner-canthal anchors; no ICP.",
              "surfaceMetric": "Symmetric 20k area-weighted point-to-point Chamfer; nose-region metric clips both samples to a 2-IWD sphere around the scan alar midpoint.",
              "officialMetric": False, "results": summary, "pairedRatioDeltas": deltas, "rows": rows}
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "results": summary}, indent=2))


if __name__ == "__main__":
    main()
