"""Compare mesh-derived MICA nose measurements to registered AST references.

Face Studio canonical points are mapped through the shared FLAME UV atlas to
MICA's native topology by barycentric coordinates, then scored with nose-
excluded rigid alignment. No AST geometry is used for fitting or selection.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_dense_benchmark import barycentric
from score_realdenseface_dense_uv_correction import measurements
from score_realdenseface_dense_surface_shape_cues import canonical_fs
from score_realdenseface_shape_correction_surface import similarity_transform
from score_3dmdlab_surface import transform_mesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "dense-benchmark" / "mica-nose-geometry-ast.json"
NOSE_FREE_ALIGN = np.asarray([33, 133, 263, 362, 61, 291])


def score_nose_excluded(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    # Refit alignment without landmark 2, which is an endpoint of the nasal
    # height measurement. This avoids letting the scored measurement anchor
    # influence the transform used to evaluate itself.
    a, b = prediction[NOSE_FREE_ALIGN], truth[NOSE_FREE_ALIGN]
    ac, bc = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((a - ac).T @ (b - bc))
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    aligned = (prediction - ac) @ r + bc
    err = np.linalg.norm(aligned - truth, axis=1)
    pm, tm = measurements(aligned.reshape(-1)), measurements(truth.reshape(-1))
    width = np.linalg.norm(aligned[129] - aligned[358]) / np.linalg.norm(aligned[133] - aligned[362])
    target_width = np.linalg.norm(truth[129] - truth[358]) / np.linalg.norm(truth[133] - truth[362])
    return {"whole468MeanErrorMm": float(err.mean() * 10),
            "nose12MeanErrorMm": float(err[np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327])].mean() * 10),
            "widthIwdRatio": float(width),
            "widthIwdRatioApePercent": float(abs(width / target_width - 1) * 100),
            "noseLengthMm": float(pm["noseLengthCm"] * 10),
            "noseLengthMaeMm": float(abs(pm["noseLengthCm"] - tm["noseLengthCm"]) * 10),
            "noseLengthIwdRatio": float(pm["noseLengthCm"] / pm["innerCanthalDistanceCm"]),
            "noseHeightMm": float(pm["nasalHeightCm"] * 10),
            "noseHeightMaeMm": float(abs(pm["nasalHeightCm"] - tm["nasalHeightCm"]) * 10),
            "noseHeightIwdRatio": float(pm["nasalHeightCm"] / pm["innerCanthalDistanceCm"])}


def main() -> None:
    fs, fs_faces = canonical_fs()
    anchor_ids = np.asarray([129, 358, 133, 362])
    stable = np.asarray([33, 133, 263, 362, 61, 291, 152])
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv_coords = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_face_ids, uv_bary, _ = project_template(fs, uv_template, uv_faces)
    target_uv = np.einsum("ij,ijk->ik", uv_bary, uv_coords[uv_faces[uv_face_ids]])
    # Pixel3DMM's released OBJ contains the FLAME UV atlas and corner indices;
    # its geometric face indices match MICA's native FLAME topology exactly.
    obj_lines = (DATA / "pixel3dmm" / "assets" / "head_template.obj").read_text().splitlines()
    mica_uv = np.asarray([line.split()[1:3] for line in obj_lines if line.startswith("vt ")], dtype=np.float64)
    mica_uv[:, 1] = 1.0 - mica_uv[:, 1]
    corners = np.asarray([[part.split("/")[:2] for part in line.split()[1:]]
                          for line in obj_lines if line.startswith("f ")], dtype=np.int64) - 1
    mica_faces = corners[:, :, 0]
    uv_hits, uv_weights = [], []
    mica_uv_triangles = mica_uv[corners[:, :, 1]]
    for i, query in enumerate(target_uv):
        hits, weights = barycentric(query, mica_uv_triangles)
        if len(hits) != 1:
            raise ValueError(f"Canonical point {i}: expected one MICA UV triangle, got {len(hits)}")
        uv_hits.append(int(hits[0]))
        uv_weights.append(weights[0])
    uv_hits = np.asarray(uv_hits, dtype=np.int64)
    uv_weights = np.asarray(uv_weights, dtype=np.float64)
    truth_all = np.fromfile(DATA / "ast-face" / "registered.f32", dtype="<f4").reshape(-1, 468, 3)
    fusion = json.loads((DATA / "five-view-mesh-predictions.json").read_text())
    fs_by_sid = {int(r["subject"]): r for r in fusion["rows"]}
    ast_uv = DATA / "dense-benchmark" / "uvfacefusion" / "all" / "subjects"
    mica_dir = DATA / "dense-benchmark" / "mica-ast-meshes"
    mica_json_dir = DATA / "mica-ast"
    rows = []
    for sid in sorted(fs_by_sid):
        mp = mica_dir / f"subject-{sid:03d}.ply"
        up = ast_uv / str(sid) / "result.ply"
        if not mp.exists() or not up.exists() or sid >= len(truth_all):
            continue
        mv, mf = read_ply(mp)
        if not np.array_equal(mf, mica_faces):
            raise ValueError(f"MICA output topology differs from its UV atlas for subject {sid}")
        mica_mm = np.einsum("ij,ijk->ik", uv_weights, mv[mica_faces[uv_hits]])
        landmark_data = json.loads((mica_json_dir / f"mica-predictions-{sid}.json").read_text())
        # Align with the exact UV-anchor readout used by the released MICA
        # benchmark. The canonical vertex samples are a distinct point set and
        # need not coincide with those anatomical anchors.
        source_anchors_cm = np.asarray(landmark_data["landmarks_mm"], dtype=np.float64) / 10.0
        rotation, scale, translation = similarity_transform(source_anchors_cm, fs[anchor_ids])
        mica = (mica_mm / 10.0) * scale @ rotation + translation
        uvv, uvf = read_ply(up)
        if not np.array_equal(uvf, uv_faces):
            raise ValueError(f"UVFaceFusion topology mismatch for AST subject {sid}")
        uv = np.einsum("ij,ijk->ik", uv_bary, uvv[uv_faces[uv_face_ids]])
        fs_pred = np.asarray(fs_by_sid[sid]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        uv = transform_mesh(uv, uv[stable], fs_pred[stable])
        truth = np.asarray(truth_all[sid], dtype=np.float64)
        methods = {"MICA_five_view_mean": score_nose_excluded(mica, truth),
                   "UVFaceFusion": score_nose_excluded(uv, truth),
                   "FaceStudio_five_view": score_nose_excluded(fs_pred, truth)}
        rows.append({"subject": sid,
                     "meshMeasurementsCmBeforeAlignment": measurements(mica.reshape(-1)),
                     "metrics": methods})
    if len(rows) < 90:
        raise ValueError(f"Expected at least 90 matched subjects, got {len(rows)}")
    names = tuple(rows[0]["metrics"])
    metrics = {
        name: {key: float(np.mean([r["metrics"][name][key] for r in rows]))
               for key in rows[0]["metrics"][name]}
        for name in names}
    paired = {}
    rng = np.random.default_rng(20261224)
    for baseline in ("UVFaceFusion", "FaceStudio_five_view"):
        paired[baseline] = {}
        for key in ("noseLengthMaeMm", "noseHeightMaeMm", "nose12MeanErrorMm", "whole468MeanErrorMm"):
            delta = np.asarray([r["metrics"]["MICA_five_view_mean"][key] -
                                r["metrics"][baseline][key] for r in rows])
            draws = rng.choice(delta, size=(30_000, len(delta)), replace=True).mean(axis=1)
            paired[baseline][key] = {
                "meanMicaMinusBaseline": float(delta.mean()),
                "bootstrap95CI": [float(v) for v in np.quantile(draws, [.025, .975])],
                "subjectsMicaBetter": int((delta < 0).sum()),
                "subjectsMicaWorse": int((delta > 0).sum())}
    result = {
        "dataset": "AST-Face registered neutral 468-point references; controlled rendered input views",
        "subjects": len(rows),
        "method": "MICA released neutral monocular predictions averaged over the exact five-view input set; canonical Face Studio points are transferred to MICA native FLAME topology by barycentric mapping through the shared UV atlas, then the output is similarity-aligned on four alar/inner-eye anchors.",
        "protocol": "All methods use a six-point stable rigid alignment on [33,133,263,362,61,291], explicitly excluding point 2 because it is an endpoint of nasal-height measurement. Nose length is distance between Face Studio points 168 and 4; nasal height is distance between points 168 and 2. Absolute errors are in mm. Registered AST points are scoring references only.",
        "barycentricMapping": {"validCanonicalPoints": int(len(uv_hits)),
                               "allPointsUniqueUVTriangle": bool(len(uv_hits) == len(fs)),
                               "atlas": "Pixel3DMM/UVFaceFusion shared FLAME UV topology"},
        "limitations": ["AST views are controlled renders derived from registered geometry, not ordinary phone photos.",
                        "MICA is monocular per image; averaging five predictions is not native multiview inference.",
                        "The fixed UV correspondence samples MICA's parametric FLAME surface and does not add geometric detail beyond its native mesh.",
                        "Registered AST geometry is not an independent physical scanner ground truth."],
        "summary": metrics, "paired": paired, "rows": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(rows), "summary": metrics, "paired": paired}, indent=2))


if __name__ == "__main__":
    main()
