"""Train-only ablation of nose-focused dense reprojection weighting."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from score_realdenseface_calibrated_uv_triangulation import (
    DATA, TRAIN_REFERENCES, VALID_REFERENCES, CAMERAS_PATH, TRAIN_UV, VALID_UV,
    TARGETS_PATH, inverse_map_subject, template_uvs,
)
from score_realdenseface_visibility_smooth_refinement import (
    fit_mesh, graph_laplacian, aligned_vertex_error,
)
from score_realdenseface_dense_uv_correction import measurements, write_ply

WEIGHTS = (0., .5, 1., 2., 4., 8.)
PRIOR_STRENGTH = 100.
SMOOTH_STRENGTH = 0.
OUT = DATA / "realdenseface-nasal-weight-refinement-predictions.json"


def nasal_mask(faces: np.ndarray) -> np.ndarray:
    # Local support around the four endpoints that define width and length;
    # include one and two mesh-edge rings so reprojection data can move the
    # local surface rather than only the endpoint vertices.
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    adjacency = [set() for _ in range(468)]
    for a, b in edges:
        adjacency[int(a)].add(int(b)); adjacency[int(b)].add(int(a))
    selected = {129, 358, 168, 4, 2}
    frontier = set(selected)
    for _ in range(2):
        frontier = {n for v in frontier for n in adjacency[v]} - selected
        selected |= frontier
    mask = np.zeros(468, dtype=np.float64)
    mask[list(selected)] = 1.
    return mask


def main() -> None:
    data = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    train_rows, val_rows = data["datasets"]["train"]["rows"], data["datasets"]["validation"]["rows"]
    train_refs = json.loads(TRAIN_REFERENCES.read_text(encoding="utf-8"))["subjects"]
    val_refs = json.loads(VALID_REFERENCES.read_text(encoding="utf-8"))["subjects"]
    cameras = json.loads(CAMERAS_PATH.read_text(encoding="utf-8"))
    uvs, faces = template_uvs()
    lap = graph_laplacian(faces)
    mask = nasal_mask(faces)

    def prepare(rows, refs, uv_root):
        result = []
        for row in rows:
            obs, proj, dist = inverse_map_subject(int(row["subject"]), refs, cameras, uv_root, uvs)
            # Keep the same frozen prior alignment and calibrated observations
            # as the already reported visibility/smooth baseline.
            from score_realdenseface_calibrated_uv_triangulation import triangulate, align_similarity
            tri, support, _ = triangulate(obs, proj, dist, .006, 16.)
            stable = np.isfinite(tri).all(axis=1) & (support >= 3)
            prior = align_similarity(np.asarray(row["positionsCm"]).reshape(468, 3) * 10., tri[stable], ids=np.flatnonzero(stable))
            result.append({"row": row, "observations": obs, "projections": proj, "distances": dist,
                           "prior": prior, "stable": stable, "support": support, "triangulated": tri})
        return result

    train = prepare(train_rows, train_refs, TRAIN_UV)
    val = prepare(val_rows, val_refs, VALID_UV)
    visibility_baseline = json.loads((DATA / "realdenseface-visibility-smooth-refinement-predictions.json").read_text(encoding="utf-8"))
    baseline_by_subject = {int(r["subject"]): r["blendedPositionsCm"] for r in visibility_baseline["rows"]}
    candidates = []
    for weight in WEIGHTS:
        geom, ratio_errors = [], []
        for item in train:
            mesh, _ = fit_mesh(item, lap, PRIOR_STRENGTH, SMOOTH_STRENGTH, weight, mask)
            geom.append(aligned_vertex_error(mesh, item["row"]))
            pred = measurements(mesh / 10.)
            truth = measurements(item["row"]["targetPositionsCm"])
            ratio_errors.append(abs(pred["noseWidthOverInnerCanthal"] / truth["noseWidthOverInnerCanthal"] - 1) * 100)
        candidates.append({"nasalRegionWeight": weight, "subjectsScored": len(geom),
                           "meanAlignedVertexErrorMm": float(np.mean(geom)),
                           "mappedTargetNoseWidthRatioMapePercent": float(np.mean(ratio_errors))})
    best_geometry = min(candidates, key=lambda x: x["meanAlignedVertexErrorMm"])
    best_ratio = min(candidates, key=lambda x: x["mappedTargetNoseWidthRatioMapePercent"])
    out_dir = DATA / "realdenseface-nasal-weight-refinement-meshes"
    out_dir.mkdir(exist_ok=True)
    rows_out = []
    for item in val:
        row = item["row"]
        predictions = {}
        for label, selected in (("geometrySelected", best_geometry), ("ratioSelected", best_ratio)):
            mesh, diag = fit_mesh(item, lap, PRIOR_STRENGTH, SMOOTH_STRENGTH,
                                  selected["nasalRegionWeight"], mask)
            predictions[label] = (mesh / 10.).reshape(-1).tolist()
            if label == "ratioSelected":
                write_ply(out_dir / f"subject-{int(row['subject']):03d}.ply", mesh / 10., faces)
        rows_out.append({**row, "blendedPositionsCm": baseline_by_subject[int(row["subject"])],
                         "geometrySelectedPositionsCm": predictions["geometrySelected"],
                         "nasalWeightPositionsCm": predictions["ratioSelected"],
                         "triangles": faces.tolist(), "meshPly": f"realdenseface-nasal-weight-refinement-meshes/subject-{int(row['subject']):03d}.ply",
                         "meshMeasurements": {"raw": measurements(row["positionsCm"]),
                             "visibilitySmoothBaseline": measurements(baseline_by_subject[int(row["subject"])]),
                             "geometrySelected": measurements(predictions["geometrySelected"]),
                             "nasalWeight": measurements(predictions["ratioSelected"]),
                             "registeredTargetMappedToFaceStudioTopology": measurements(row["targetPositionsCm"])}})
    result = {"dataset": "RealDenseFace-Ava256 held-out validation", "trainingSubjects": len(train),
              "validationSubjects": len(val), "method": "Same calibrated multi-view dense reprojection fit as visibility-smooth refinement, with multiplicative confidence increase inside a two-edge-ring mask around alar and nasal bridge endpoints.",
              "selectionProtocol": "Prior=100, smooth=0, UV cutoff=.006 and reprojection cutoff=16px are frozen from prior train-only selection. Nasal weighting is selected only on 232 official train scans. Geometry and mapped-target width-ratio selections are both carried to validation; no validation tuning.",
              "nasalMaskVertexCount": int(mask.sum()), "candidateScores": candidates,
              "geometrySelected": best_geometry, "ratioSelected": best_ratio, "rows": rows_out}
    OUT.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "geometrySelected": best_geometry, "ratioSelected": best_ratio,
                      "candidateScores": candidates}, indent=2))


if __name__ == "__main__":
    main()
