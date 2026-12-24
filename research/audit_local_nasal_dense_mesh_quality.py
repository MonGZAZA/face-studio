"""Audit local nasal PLY topology/area changes against mapped UVFaceFusion."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
RESULT = DATA / "dense-benchmark/local-nasal-dense-corrector-ast-transfer.json"
UV_ROOT = DATA / "dense-benchmark/uvfacefusion/all/subjects"


def read_ascii_ply(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="ascii").splitlines()
    vertex_count = int(next(row.split()[2] for row in lines if row.startswith("element vertex ")))
    end = lines.index("end_header")
    vertices = np.asarray([[float(value) for value in row.split()[:3]]
                           for row in lines[end + 1:end + 1 + vertex_count]], dtype=np.float64)
    if not np.isfinite(vertices).all():
        raise ValueError(f"Non-finite vertex coordinate in {path}")
    return vertices


def quality(base: np.ndarray, candidate: np.ndarray, faces: np.ndarray) -> dict:
    base_tri, candidate_tri = base[faces], candidate[faces]
    base_normal = np.cross(base_tri[:, 1] - base_tri[:, 0], base_tri[:, 2] - base_tri[:, 0])
    candidate_normal = np.cross(candidate_tri[:, 1] - candidate_tri[:, 0], candidate_tri[:, 2] - candidate_tri[:, 0])
    base_area2, candidate_area2 = np.linalg.norm(base_normal, axis=1), np.linalg.norm(candidate_normal, axis=1)
    area_ratio = candidate_area2 / np.maximum(base_area2, 1e-12)
    return {"degenerateTriangles": int(np.sum(candidate_area2 < 1e-10)),
            "orientationReversalsVsReference": int(np.sum(np.einsum("ij,ij->i", base_normal, candidate_normal) < 0)),
            "areaRatioP01": float(np.quantile(area_ratio, .01)),
            "areaRatioP50": float(np.quantile(area_ratio, .50)),
            "areaRatioP99": float(np.quantile(area_ratio, .99)),
            "extremeAreaRatioTrianglesOutside005To20": int(np.sum((area_ratio < .05) | (area_ratio > 20.0)))}


def main() -> None:
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    fusion = json.loads((DATA / "five-view-mesh-predictions.json").read_text(encoding="utf-8"))
    fs_rows = {int(row["subject"]): row for row in fusion["rows"]}
    fs_template, faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    face_ids, bary, _ = project_template(fs_template, uv_template, uv_faces)
    for row in result["rows"]:
        sid = int(row["subject"])
        fs = np.asarray(fs_rows[sid]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        base = dense_shape(sid, UV_ROOT, face_ids, bary, fs, uv_faces)
        candidate = read_ascii_ply(DATA / row["candidateMesh"])
        if len(candidate) != 468:
            raise ValueError(f"AST/{sid}: expected 468 candidate vertices")
        row["meshQualityVsMappedUV"] = quality(base, candidate, faces)
    rows = [row["meshQualityVsMappedUV"] for row in result["rows"]]
    result["meshQualitySummary"] = {
        "subjects": len(rows),
        "degenerateTrianglesTotal": int(sum(row["degenerateTriangles"] for row in rows)),
        "orientationReversalsVsMappedUVTotal": int(sum(row["orientationReversalsVsReference"] for row in rows)),
        "extremeAreaRatioTrianglesOutside005To20Total": int(sum(row["extremeAreaRatioTrianglesOutside005To20"] for row in rows)),
        "minimumSubjectP01AreaRatio": float(min(row["areaRatioP01"] for row in rows)),
        "maximumSubjectP99AreaRatio": float(max(row["areaRatioP99"] for row in rows)),
        "reference": "Mapped UVFaceFusion 468-point surface, same canonical triangles; not a self-intersection test.",
    }
    RESULT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["meshQualitySummary"], indent=2))


if __name__ == "__main__":
    main()
