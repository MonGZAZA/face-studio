"""Compare AST-Face mesh candidates to VGGTFace on shared UV-mapped controls."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from evaluate_realdenseface_corrector_on_ast import paired_delta, summarize
from score_dense_benchmark import barycentric, subdivide
from score_realdenseface_dense_surface_shape_cues import canonical_fs
from score_realdenseface_dense_uv_correction import measurements, write_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "dense-benchmark" / "ast-mesh-candidates-vggtface-comparison.json"
ALIGN = np.asarray([33, 133, 263, 362, 2, 61, 291])
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327])


def read_ascii_468(path: Path) -> np.ndarray:
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if line.strip() == "end_header":
                break
        else:
            raise ValueError(f"No PLY end_header in {path}")
        return np.loadtxt([next(stream) for _ in range(468)], dtype=np.float64)


def similarity_align(prediction: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, float]:
    anchor_ids = np.asarray([i for i in ALIGN if valid[i]])
    a, b = prediction[anchor_ids], truth[anchor_ids]
    ac, bc = a.mean(axis=0), b.mean(axis=0)
    u, singular, vt = np.linalg.svd((a - ac).T @ (b - bc))
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    scale = float(singular.sum() / max(np.sum((a - ac) ** 2), 1e-12))
    return scale * (prediction - ac) @ r + bc, scale


def score(prediction: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    aligned, scale = similarity_align(prediction, truth, valid)
    err = np.linalg.norm(aligned[valid] - truth[valid], axis=1)
    nose_valid = NOSE[valid[NOSE]]
    m, tm = measurements(aligned.reshape(-1)), measurements(truth.reshape(-1))
    pr = m["noseWidthOverInnerCanthal"]
    tr = tm["noseWidthOverInnerCanthal"]
    return {
        "wholeValid468MeanErrorMm": float(err.mean() * 10),
        "nose12MeanErrorMm": float(np.mean(np.linalg.norm(aligned[nose_valid] - truth[nose_valid], axis=1)) * 10),
        "widthIwdRatio": float(pr), "widthIwdRatioApePercent": float(abs(pr / tr - 1) * 100),
        "noseLengthMaeMm": float(abs(m["noseLengthCm"] - tm["noseLengthCm"]) * 10),
        "noseLengthIwdRatio": float(m["noseLengthCm"] / max(m["innerCanthalDistanceCm"], 1e-10)),
        "noseHeightMaeMm": float(abs(m["nasalHeightCm"] - tm["nasalHeightCm"]) * 10),
        "noseHeightIwdRatio": float(m["nasalHeightCm"] / max(m["innerCanthalDistanceCm"], 1e-10)),
        "similarityScaleToAST": scale,
    }


def fs_to_vgg_mapping() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fs_template, _ = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    uv_coords = np.load(DATA / "UVFaceFusion/assets/canonical_mesh_flame_uvs.npy", allow_pickle=False)
    face_ids, weights, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    fs_uv = np.einsum("ij,ijk->ik", weights, uv_coords[uv_faces[face_ids]])

    root = DATA / "vggtface/assets"
    vgg_template, vgg_faces = read_ply(root / "flame_template.ply")
    vgg_uv = np.load(root / "flame_template_uvs.npy", allow_pickle=False)
    vgg_template, vgg_faces, vgg_uv = subdivide(vgg_template, vgg_faces, vgg_uv)
    with (root / "boundary_indices.pkl").open("rb") as stream:
        removed = pickle.load(stream)["mouth_indices_refine"]
    retain = np.ones(len(vgg_template), dtype=bool)
    retain[removed] = False
    keep_faces = retain[vgg_faces].all(axis=1)
    remap = np.cumsum(retain) - 1
    vgg_faces = remap[vgg_faces[keep_faces]]
    vgg_uv = vgg_uv[retain]

    mapped_faces = np.full(468, -1, dtype=np.int32)
    mapped_weights = np.zeros((468, 3), dtype=np.float64)
    for index, query in enumerate(fs_uv):
        found, weights = barycentric(query, vgg_uv[vgg_faces])
        if not len(found):
            continue
        points = np.einsum("ij,ijk->ik", weights, vgg_template[vgg_faces[found]])
        if len(points) > 1 and np.max(np.linalg.norm(points - points[0], axis=1)) > 1e-5:
            raise ValueError(f"Ambiguous UV surface mapping for Face Studio vertex {index}")
        mapped_faces[index] = int(found[0])
        mapped_weights[index] = weights[0]
    valid = mapped_faces >= 0
    return vgg_template, vgg_faces, mapped_faces, mapped_weights, valid, mapping_distance


def main() -> None:
    vgg_template, vgg_faces, mapped_faces, mapped_weights, valid, mapping_distance = fs_to_vgg_mapping()
    fs_template, fs_faces = canonical_fs()
    if int(valid.sum()) != 466:
        raise ValueError(f"Expected 466 shared controls, received {int(valid.sum())}")
    required = np.asarray([33, 133, 263, 362, 2, 61, 291, 129, 358, 168, 4])
    if not valid[required].all():
        raise ValueError("VGG UV mapping excludes an alignment/nose measurement control")

    replay = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text())
    vgg_manifest = json.loads((DATA / "dense-benchmark/vggtface/all/inputs.json").read_text())
    vgg_hashes = {(int(s), int(v)): h for s, v, h in vgg_manifest["input_images"]}
    vgg_root = DATA / "dense-benchmark/vggtface/all/subjects"
    truth_all = np.fromfile(DATA / "ast-face/registered.f32", "<f4").reshape(-1, 468, 3)
    candidate_dirs = {
        "FaceStudio": None,
        "ASTCrossValidatedShapeCorrector": None,
        "ASTRatioCalibratedMeshCorrector": None,
        "ASTStackedRatioMeshCorrector": None,
        "UVFaceFusion": None,
        "VGGTFace": None,
        "RealDenseFaceCorrector": DATA / "dense-benchmark/realdenseface-corrector-ast-meshes",
        "NasalPatchCorrector": DATA / "dense-benchmark/two-view-nasal-patch-ast-meshes",
        "NasalWeightedCorrector": DATA / "dense-benchmark/nasal-weighted-corrector-ast-meshes",
    }
    prior = json.loads((DATA / "dense-benchmark/two-view-nasal-patch-ast-transfer.json").read_text())
    prior_rows = {int(r["subject"]): r for r in prior["rows"]}
    fs = json.loads((DATA / "five-view-mesh-predictions.json").read_text())
    fs_rows = {int(r["subject"]): r for r in fs["rows"]}
    cv_mesh_dir = DATA / "dense-benchmark" / "ast-stacked-ratio-cv-meshes"
    cv_mesh_dir.mkdir(parents=True, exist_ok=True)
    uv_root = DATA / "dense-benchmark/uvfacefusion/all/subjects"
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    uv_coords = np.load(DATA / "UVFaceFusion/assets/canonical_mesh_flame_uvs.npy", allow_pickle=False)
    fs_template, _ = canonical_fs()
    uv_face_ids, uv_bary, _ = project_template(fs_template, uv_template, uv_faces)
    rows = []
    for item in replay["rows"]:
        sid = int(item["subject"])
        if sid not in fs_rows or sid not in prior_rows:
            continue
        if any(vgg_hashes.get((sid, view)) != digest for view, digest in enumerate(item["sha256"])):
            raise ValueError(f"AST/{sid}: VGGTFace inputs differ from the Face Studio replay")
        truth = np.asarray(truth_all[sid], dtype=np.float64)
        predictions: dict[str, np.ndarray] = {}
        predictions["FaceStudio"] = np.asarray(fs_rows[sid]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        predictions["ASTCrossValidatedShapeCorrector"] = np.asarray(
            fs_rows[sid]["heldOutShapeCorrection"], dtype=np.float64).reshape(468, 3)
        predictions["ASTRatioCalibratedMeshCorrector"] = np.asarray(
            fs_rows[sid]["ratioCalibratedMeshCorrection"], dtype=np.float64).reshape(468, 3)
        predictions["ASTStackedRatioMeshCorrector"] = np.asarray(
            fs_rows[sid]["stackedRatioMeshCorrection"], dtype=np.float64).reshape(468, 3)
        cv_mesh = cv_mesh_dir / f"subject-{sid:03d}.ply"
        write_ply(cv_mesh, predictions["ASTStackedRatioMeshCorrector"], fs_faces)
        uv_vertices, actual_faces = read_ply(uv_root / str(sid) / "result.ply")
        if not np.array_equal(actual_faces, uv_faces):
            raise ValueError(f"AST/{sid}: UVFaceFusion topology mismatch")
        mapped_uv = np.einsum("ij,ijk->ik", uv_bary, uv_vertices[uv_faces[uv_face_ids]])
        predictions["UVFaceFusion"] = mapped_uv
        vgg_vertices, vgg_result_faces = read_ply(vgg_root / str(sid) / "result.ply")
        if not np.array_equal(vgg_result_faces, vgg_faces):
            raise ValueError(f"AST/{sid}: VGGTFace result topology mismatch")
        vgg_points = np.full((468, 3), np.nan, dtype=np.float64)
        vgg_points[valid] = np.einsum("ij,ijk->ik", mapped_weights[valid],
                                      vgg_vertices[vgg_faces[mapped_faces[valid]]])
        predictions["VGGTFace"] = vgg_points
        for name in ("RealDenseFaceCorrector", "NasalPatchCorrector", "NasalWeightedCorrector"):
            path = candidate_dirs[name] / f"subject-{sid:03d}.ply"
            predictions[name] = read_ascii_468(path)
        record = {"subject": sid, "inputSha256": item["sha256"],
                  "vggtfaceMesh": str((vgg_root / str(sid) / "result.ply").relative_to(DATA)),
                  "astCrossValidatedMesh": str(cv_mesh.relative_to(DATA)),
                  "astCrossValidatedMeshMeasurementsCm": measurements(predictions["ASTStackedRatioMeshCorrector"].reshape(-1)),
                  **{name: score(points, truth, valid) for name, points in predictions.items()}}
        rows.append(record)
    labels = list(candidate_dirs)
    summary = {name: summarize(rows, name) for name in labels}
    paired = {name: {metric: paired_delta(rows, name, "VGGTFace", metric, seed)
                     for seed, metric in enumerate(("wholeValid468MeanErrorMm", "nose12MeanErrorMm",
                                                    "widthIwdRatioApePercent", "noseLengthMaeMm",
                                                    "noseHeightMaeMm"), start=990)}
              for name in labels if name != "VGGTFace"}
    ast_cv_paired = {baseline: {metric: paired_delta(rows, "ASTStackedRatioMeshCorrector", baseline, seed_metric, seed)
                                for seed, (metric, seed_metric) in enumerate((
                                    ("wholeValid468MeanErrorMm", "wholeValid468MeanErrorMm"),
                                    ("nose12MeanErrorMm", "nose12MeanErrorMm"),
                                    ("widthIwdRatioApePercent", "widthIwdRatioApePercent"),
                                    ("noseLengthMaeMm", "noseLengthMaeMm"),
                                    ("noseHeightMaeMm", "noseHeightMaeMm")), start=1110)}
                     for baseline in ("FaceStudio", "UVFaceFusion")}
    result = {
        "dataset": "AST-Face registered neutral meshes; controlled five-view renders",
        "subjects": len(rows), "sharedVggMappedControls": int(valid.sum()),
        "missingVggMappedFaceStudioControls": np.flatnonzero(~valid).tolist(),
        "vggInputsMatched": True,
        "protocol": "Same 96 subjects and exact five image hashes for all methods. VGGTFace and all 468-point candidates are sampled at common Face Studio semantic controls; two VGG-pruned controls are excluded from every method's whole-face mean. Predictions receive one seven-landmark similarity alignment to the registered AST mesh. Ratio metrics are dimensionless and unaffected by this scale alignment; absolute dimensions are conditioned on scan-based similarity alignment.",
        "astCrossValidatedMethods": "The three AST correction fields come from the existing seven-fold subject-held-out nested benchmark; each subject prediction was produced without that subject's scan labels. They measure within-AST controlled-domain learning and are not RealDenseFace-to-AST external-transfer results.",
        "mappingProjectionP95CanonicalUnits": float(np.quantile(mapping_distance, .95)),
        "limitations": ["AST inputs are renders from the registered geometry, not ordinary photos.",
                        "Two VGGTFace mouth controls have no UV surface counterpart after its prescribed boundary removal.",
                        "Absolute dimensions after similarity alignment do not test metric scale recovery."],
        "summary": summary, "pairedAgainstVGGTFace": paired,
        "astCrossValidatedStackedVsMainBaselines": ast_cv_paired, "rows": rows,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(rows), "sharedControls": int(valid.sum()),
                     "summary": summary, "pairedAgainstVGGTFace": paired}, indent=2))


if __name__ == "__main__":
    main()
