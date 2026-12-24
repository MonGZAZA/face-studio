"""Nested subject-held-out, per-vertex confidence weighting of MICA views."""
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
OUT = DATA / "dense-benchmark/mica-local-view-confidence-ast.json"
MESH_DIR = DATA / "dense-benchmark/mica-local-view-confidence-ast-meshes"
METRICS = ("whole468MeanErrorMm", "nose12MeanErrorMm", "noseLengthMaeMm",
           "noseHeightMaeMm", "widthIwdRatioApePercent")
SIGMA_IOD = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16)
FRACTIONS = (0.25, 0.5, 1.0)
FOLDS = 5


def local_weighted_mean(meshes: np.ndarray, iod: float, sigma_iod: float,
                        fraction: float) -> np.ndarray:
    """Downweight individual views at vertices where they disagree locally."""
    center = np.median(meshes, axis=0)
    deviations = np.linalg.norm(meshes - center[None], axis=2)
    logits = -0.5 * np.square(deviations / max(iod * sigma_iod, 1e-8))
    logits -= logits.max(axis=0, keepdims=True)
    weights = np.exp(logits)
    weights /= np.maximum(weights.sum(axis=0, keepdims=True), 1e-12)
    weighted = np.sum(meshes * weights[:, :, None], axis=0)
    mean = meshes.mean(axis=0)
    return mean + fraction * (weighted - mean)


def mesh_quality(base: np.ndarray, candidate: np.ndarray, faces: np.ndarray) -> dict:
    b, c = base[faces], candidate[faces]
    bn = np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0])
    cn = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    ba, ca = np.linalg.norm(bn, axis=1), np.linalg.norm(cn, axis=1)
    ratio = ca / np.maximum(ba, 1e-12)
    return {"flips": int(((bn * cn).sum(axis=1) < 0).sum()),
            "degenerate": int((ca <= 1e-10).sum()),
            "areaRatioMin": float(ratio.min()), "areaRatioMax": float(ratio.max())}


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
    target_faces, target_weights = np.asarray(target_faces), np.asarray(target_weights)

    base = json.loads((DATA / "dense-benchmark/mica-componentwise-fusion-ast.json").read_text())
    baseline = {int(r["subject"]): r for r in base["rows"]}
    truth = np.fromfile(DATA / "ast-face/registered.f32", dtype="<f4").reshape(-1, 468, 3)
    candidates: dict[int, dict[str, np.ndarray]] = {}
    scores: dict[int, dict[str, dict]] = {}
    mean_meshes = {}
    config_names = ["mean"] + [f"localSigma={s:g}_alpha={a:g}" for s in SIGMA_IOD for a in FRACTIONS]
    source_manifest = json.loads((DATA / "mica-ast/input-manifest.json").read_text())
    hashes = {int(r["subject"]): [p["sha256"] for p in r["photos"]] for r in source_manifest["rows"]}
    for sid in sorted(baseline):
        metadata = json.loads((DATA / f"mica-ast/mica-predictions-{sid}.json").read_text())
        if metadata.get("photo_sha256") != hashes[sid] or metadata.get("view_count") != 5:
            raise ValueError(f"MICA source images do not match for subject {sid}")
        native = []
        for view in range(5):
            path = DATA / f"dense-benchmark/mica-ast-per-photo-meshes/subject-{sid:03d}-view-{view}.ply"
            vertices, faces = read_ply(path)
            if not np.array_equal(faces, mica_faces):
                raise ValueError(f"MICA topology mismatch for subject {sid}/view {view}")
            native.append(np.einsum("ij,ijk->ik", target_weights, vertices[mica_faces[target_faces]]) / 10.)
        native = np.stack(native)
        iod = float(np.linalg.norm(np.asarray(metadata["landmarks_mm"][2]) -
                                   np.asarray(metadata["landmarks_mm"][3])) / 10.)
        mean_meshes[sid] = native.mean(axis=0)
        candidates[sid] = {"mean": mean_meshes[sid]}
        for sigma in SIGMA_IOD:
            for fraction in FRACTIONS:
                name = f"localSigma={sigma:g}_alpha={fraction:g}"
                candidates[sid][name] = local_weighted_mean(native, iod, sigma, fraction)
        scores[sid] = {name: score_nose_excluded(mesh, truth[sid]) for name, mesh in candidates[sid].items()}

    subjects = sorted(candidates)
    if len(subjects) != 96:
        raise ValueError(f"Expected locked AST intersection of 96 subjects, got {len(subjects)}")
    fold_rows, fold_report = [], []
    for fold in range(FOLDS):
        train = [sid for sid in subjects if sid % FOLDS != fold]
        test = [sid for sid in subjects if sid % FOLDS == fold]
        denom = {metric: max(1e-8, min(np.mean([baseline[sid][m][metric] for sid in train])
                                       for m in ("FaceStudio", "UVFaceFusion", "StackedRatioFaceStudio")))
                 for metric in METRICS}
        metric_weight = {m: (2. if m in ("whole468MeanErrorMm", "nose12MeanErrorMm") else 1.) for m in METRICS}
        objectives = {}
        for config in config_names:
            objective = [sum(metric_weight[m] * scores[sid][config][m] / denom[m] for m in METRICS) /
                         sum(metric_weight.values()) for sid in train]
            objectives[config] = float(np.mean(objective))
        selected = min(config_names, key=lambda name: (objectives[name], config_names.index(name)))
        fold_report.append({"fold": fold, "trainingSubjects": len(train), "testSubjects": len(test),
                            "selectedConfig": selected, "trainingObjectives": objectives})
        for sid in test:
            mesh = candidates[sid][selected]
            fold_rows.append({"subject": sid, "fold": fold, "selectedConfig": selected,
                              "selectedMetrics": scores[sid][selected], "meanMetrics": scores[sid]["mean"],
                              "baselines": {m: baseline[sid][m] for m in
                                            ("FaceStudio", "UVFaceFusion", "StackedRatioFaceStudio")},
                              "meshQuality": mesh_quality(mean_meshes[sid], mesh, fs_faces),
                              "positionsCm": mesh.tolist()})

    rng = np.random.default_rng(20261228)
    summary, paired = {}, {}
    for metric in METRICS:
        summary[metric] = {}
        def values_for(method: str) -> np.ndarray:
            if method == "nestedLocalConfidence":
                return np.asarray([r["selectedMetrics"][metric] for r in fold_rows])
            if method == "mean":
                return np.asarray([r["meanMetrics"][metric] for r in fold_rows])
            return np.asarray([r["baselines"][method][metric] for r in fold_rows])
        for method in ("nestedLocalConfidence", "mean", "FaceStudio", "UVFaceFusion", "StackedRatioFaceStudio"):
            val = values_for(method)
            boot = rng.choice(val, size=(30_000, len(val)), replace=True).mean(axis=1)
            summary[metric][method] = {"mean": float(val.mean()),
                                       "subjectBootstrap95CI": [float(x) for x in np.quantile(boot, [.025, .975])]}
        paired[metric] = {}
        for other in ("mean", "FaceStudio", "UVFaceFusion", "StackedRatioFaceStudio"):
            delta = values_for("nestedLocalConfidence") - values_for(other)
            boot = rng.choice(delta, size=(30_000, len(delta)), replace=True).mean(axis=1)
            paired[metric][other] = {"meanDelta": float(delta.mean()),
                                     "subjectBootstrap95CI": [float(x) for x in np.quantile(boot, [.025, .975])],
                                     "subjectsImproved": int(np.sum(delta < 0)),
                                     "subjectsWorsened": int(np.sum(delta > 0))}
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for row in fold_rows:
        write_ply(MESH_DIR / f"subject-{row['subject']:03d}.ply", TriangleMesh(np.asarray(row["positionsCm"]), fs_faces))
        del row["positionsCm"]
    qualities = [r["meshQuality"] for r in fold_rows]
    result = {
        "dataset": "AST-Face 96-subject five-view controlled-render intersection",
        "method": "Per-vertex MICA view weights are a softmax of each view's distance from the per-vertex median; temperature and residual blend fraction are selected within subject-held-out folds. The input-only weights are computed separately for each held-out subject.",
        "configs": config_names, "foldSelection": fold_report, "summary": summary, "pairedNested": paired,
        "meshQuality": {"subjectsWithFlips": int(sum(q["flips"] > 0 for q in qualities)),
                        "totalFlips": int(sum(q["flips"] for q in qualities)),
                        "subjectsWithDegenerates": int(sum(q["degenerate"] > 0 for q in qualities)),
                        "totalDegenerates": int(sum(q["degenerate"] for q in qualities)),
                        "minAreaRatio": min(q["areaRatioMin"] for q in qualities),
                        "maxAreaRatio": max(q["areaRatioMax"] for q in qualities)},
        "limitations": ["AST-Face uses controlled renders from registered meshes, not ordinary phone photos or physical scans.",
                        "The dataset was used in prior development; this is nested subject-held-out evidence within AST only.",
                        "A small measurement ratio change does not establish better surface geometry."],
        "rows": fold_rows,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selectedConfigs": [r["selectedConfig"] for r in fold_report],
                      "summary": summary, "paired": paired, "meshQuality": result["meshQuality"]}, indent=2))


if __name__ == "__main__":
    main()
