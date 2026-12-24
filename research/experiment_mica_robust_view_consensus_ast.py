"""Nested subject-held-out test of robust per-view MICA mesh consensus."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import TriangleMesh, read_ply, write_ply
from score_dense_benchmark import barycentric
from score_mica_nose_geometry_ast import score_nose_excluded
from score_realdenseface_dense_surface_shape_cues import canonical_fs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "dense-benchmark/mica-robust-view-consensus-ast.json"
MESH_DIR = DATA / "dense-benchmark/mica-robust-view-consensus-ast-meshes"
METRICS = ("whole468MeanErrorMm", "nose12MeanErrorMm", "noseLengthMaeMm",
           "noseHeightMaeMm", "widthIwdRatioApePercent")
STRATEGIES = ("mean", "componentMedian", "medoid", "trimmedMean")
FOLDS = 5


def map_mica_to_fs(vertices: np.ndarray, faces: np.ndarray,
                   target_faces: np.ndarray, target_weights: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ijk->ik", target_weights, vertices[faces[target_faces]])


def consensus(meshes: np.ndarray, strategy: str) -> tuple[np.ndarray, int | None]:
    if strategy == "mean":
        return meshes.mean(axis=0), None
    median = np.median(meshes, axis=0)
    if strategy == "componentMedian":
        return median, None
    distances = np.sqrt(np.mean(np.sum((meshes - meshes.mean(axis=0)) ** 2, axis=2), axis=1))
    if strategy == "medoid":
        index = int(np.argmin(distances))
        return meshes[index], index
    if strategy == "trimmedMean":
        outlier = int(np.argmax(np.sqrt(np.mean(np.sum((meshes - median) ** 2, axis=2), axis=1))))
        keep = np.delete(np.arange(len(meshes)), outlier)
        return meshes[keep].mean(axis=0), outlier
    raise ValueError(strategy)


def mesh_quality(base: np.ndarray, candidate: np.ndarray, faces: np.ndarray) -> dict:
    b, c = base[faces], candidate[faces]
    bn = np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0])
    cn = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    base_area = np.linalg.norm(bn, axis=1)
    new_area = np.linalg.norm(cn, axis=1)
    ratios = new_area / np.maximum(base_area, 1e-12)
    return {"triangleFlips": int(((bn * cn).sum(axis=1) < 0).sum()),
            "degenerateTriangles": int((new_area <= 1e-10).sum()),
            "areaRatioMin": float(ratios.min()), "areaRatioMax": float(ratios.max())}


def main() -> None:
    fs, fs_faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    uv = np.load(DATA / "UVFaceFusion/assets/canonical_mesh_flame_uvs.npy", allow_pickle=False)
    fs_face_ids, fs_weights, _ = project_template(fs, uv_template, uv_faces)
    target_uv = np.einsum("ij,ijk->ik", fs_weights, uv[uv_faces[fs_face_ids]])
    obj_lines = (DATA / "pixel3dmm/assets/head_template.obj").read_text().splitlines()
    mica_uv = np.asarray([line.split()[1:3] for line in obj_lines if line.startswith("vt ")], dtype=np.float64)
    mica_uv[:, 1] = 1 - mica_uv[:, 1]
    corners = np.asarray([[p.split("/")[:2] for p in line.split()[1:]]
                          for line in obj_lines if line.startswith("f ")], dtype=np.int64) - 1
    mica_faces = corners[:, :, 0]
    target_faces, target_weights = [], []
    for point in target_uv:
        hits, weights = barycentric(point, mica_uv[corners[:, :, 1]])
        if len(hits) != 1:
            raise ValueError(f"Expected one MICA UV triangle, found {len(hits)}")
        target_faces.append(hits[0]); target_weights.append(weights[0])
    target_faces = np.asarray(target_faces, dtype=np.int64)
    target_weights = np.asarray(target_weights, dtype=np.float64)

    base = json.loads((DATA / "dense-benchmark/mica-componentwise-fusion-ast.json").read_text())
    baseline_rows = {int(r["subject"]): r for r in base["rows"]}
    truth_all = np.fromfile(DATA / "ast-face/registered.f32", dtype="<f4").reshape(-1, 468, 3)
    source_manifest = json.loads((DATA / "mica-ast/input-manifest.json").read_text())
    expected_hashes = {int(r["subject"]): [p["sha256"] for p in r["photos"]]
                       for r in source_manifest["rows"]}
    predictions, per_strategy_mesh = {}, {}
    for sid in sorted(baseline_rows):
        meta = json.loads((DATA / f"mica-ast/mica-predictions-{sid}.json").read_text())
        if meta["photo_sha256"] != expected_hashes[sid] or meta.get("view_count") != 5:
            raise ValueError(f"MICA input provenance mismatch for subject {sid}")
        native = []
        for view in range(5):
            path = DATA / f"dense-benchmark/mica-ast-per-photo-meshes/subject-{sid:03d}-view-{view}.ply"
            vertices, faces = read_ply(path)
            if not np.array_equal(faces, mica_faces):
                raise ValueError(f"Unexpected MICA topology for subject {sid}, view {view}")
            native.append(map_mica_to_fs(vertices / 10.0, faces, target_faces, target_weights))
        native = np.stack(native)
        predictions[sid] = {}
        per_strategy_mesh[sid] = {}
        for name in STRATEGIES:
            mesh, choice = consensus(native, name)
            predictions[sid][name] = score_nose_excluded(mesh, truth_all[sid])
            per_strategy_mesh[sid][name] = (mesh, choice)

    subjects = sorted(set(predictions) & set(baseline_rows))
    if len(subjects) != 96:
        raise ValueError(f"Expected the locked 96-subject AST intersection, found {len(subjects)}")
    baseline_names = ("FaceStudio", "UVFaceFusion", "StackedRatioFaceStudio")
    fold_rows, selections = [], []
    for outer in range(FOLDS):
        train = [sid for sid in subjects if sid % FOLDS != outer]
        test = [sid for sid in subjects if sid % FOLDS == outer]
        denominators = {metric: max(1e-8, min(np.mean([baseline_rows[sid][name][metric] for sid in train])
                                             for name in baseline_names)) for metric in METRICS}
        weights = {metric: (2.0 if metric in ("whole468MeanErrorMm", "nose12MeanErrorMm") else 1.0)
                   for metric in METRICS}
        losses = {}
        for strategy in STRATEGIES:
            subject_losses = [sum(weights[m] * predictions[sid][strategy][m] / denominators[m]
                                  for m in METRICS) / sum(weights.values()) for sid in train]
            losses[strategy] = float(np.mean(subject_losses))
        selected = min(STRATEGIES, key=lambda name: (losses[name], STRATEGIES.index(name)))
        selections.append({"fold": outer, "trainSubjects": len(train), "testSubjects": len(test),
                           "selectedStrategy": selected, "trainingObjective": losses})
        for sid in test:
            selected_mesh, view_index = per_strategy_mesh[sid][selected]
            quality = mesh_quality(per_strategy_mesh[sid]["mean"][0], selected_mesh, fs_faces)
            fold_rows.append({"subject": sid, "fold": outer, "selectedStrategy": selected,
                              "selectedMetrics": predictions[sid][selected],
                              "allMicaStrategies": predictions[sid],
                              "baselines": {name: baseline_rows[sid][name] for name in baseline_names},
                              "medoidOrTrimmedOutlierView": view_index,
                              "meshQualityAgainstMeanMica": quality})

    summary, paired = {}, {}
    methods = ["nestedConsensus", *STRATEGIES, *baseline_names]
    for method in methods:
        # Build a metric-specific summary below to preserve clear paired units.
        summary[method] = {}
    rng = np.random.default_rng(20261227)
    for metric in METRICS:
        values = {method: np.asarray([
            r["selectedMetrics"][metric] if method == "nestedConsensus"
            else r["allMicaStrategies"][method][metric] if method in STRATEGIES
            else r["baselines"][method][metric] for r in fold_rows]) for method in methods}
        for method in methods:
            boot = rng.choice(values[method], size=(30_000, len(fold_rows)), replace=True).mean(axis=1)
            summary[method][metric] = {"mean": float(values[method].mean()),
                                       "subjectBootstrap95CI": [float(x) for x in np.quantile(boot, [.025, .975])]}
        paired[metric] = {}
        for baseline_name in ("mean", "FaceStudio", "UVFaceFusion", "StackedRatioFaceStudio"):
            delta = values["nestedConsensus"] - values[baseline_name]
            boot = rng.choice(delta, size=(30_000, len(delta)), replace=True).mean(axis=1)
            paired[metric][baseline_name] = {"meanDelta": float(delta.mean()),
                                             "subjectBootstrap95CI": [float(x) for x in np.quantile(boot, [.025, .975])],
                                             "subjectsImproved": int(np.sum(delta < 0)),
                                             "subjectsWorsened": int(np.sum(delta > 0))}
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for row in fold_rows:
        selected_mesh = per_strategy_mesh[row["subject"]][row["selectedStrategy"]][0]
        write_ply(MESH_DIR / f"subject-{row['subject']:03d}.ply", TriangleMesh(selected_mesh, fs_faces))
    result = {
        "dataset": "AST-Face controlled renders, 96 subjects with registered 468-point targets",
        "method": "Released MICA neutral mesh predicted independently from five frozen views; compare coordinate mean, coordinate median, view medoid (minimum RMS to mean), and one-view trimmed mean (drop the view furthest from component median). A five-fold outer subject split selects one aggregation strategy by a geometry-prioritized composite normalized against Face Studio, UVFaceFusion, and the existing stacked-ratio correction; all mesh/measurement scoring occurs on the held-out subject.",
        "subjectCount": len(fold_rows), "outerFolds": selections,
        "strategies": list(STRATEGIES), "summary": summary, "pairedNestedConsensus": paired,
        "selectedMeshQuality": {
            "subjectsWithTriangleFlips": int(sum(r["meshQualityAgainstMeanMica"]["triangleFlips"] > 0 for r in fold_rows)),
            "totalTriangleFlips": int(sum(r["meshQualityAgainstMeanMica"]["triangleFlips"] for r in fold_rows)),
            "subjectsWithDegenerates": int(sum(r["meshQualityAgainstMeanMica"]["degenerateTriangles"] > 0 for r in fold_rows)),
            "totalDegenerateTriangles": int(sum(r["meshQualityAgainstMeanMica"]["degenerateTriangles"] for r in fold_rows)),
            "minimumAreaRatio": float(min(r["meshQualityAgainstMeanMica"]["areaRatioMin"] for r in fold_rows)),
            "maximumAreaRatio": float(max(r["meshQualityAgainstMeanMica"]["areaRatioMax"] for r in fold_rows)),
        },
        "limitations": [
            "AST-Face inputs are controlled renders from registered shape, not ordinary phone photos.",
            "This cohort has already been used in development; the outer folds test subject generalization within AST, not a fresh external dataset.",
            "MICA predictions are still per-image FLAME meshes; consensus does not add new image evidence or high-frequency geometry.",
        ],
        "rows": fold_rows,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "summary": summary, "paired": paired,
                      "selectedStrategies": [r["selectedStrategy"] for r in selections]}, indent=2))


if __name__ == "__main__":
    main()
