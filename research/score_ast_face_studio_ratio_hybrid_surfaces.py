"""Compare Face Studio, UVFaceFusion and the ratio hybrid on AST scan surfaces."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from evaluate_realdenseface_corrector_on_ast import rigid_align_seven, score
from score_3dmdlab_surface import transform_mesh
from score_realdenseface_dense_surface_shape_cues import canonical_fs
from score_realdenseface_shape_correction_surface import similarity_transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
AST_PREDICTIONS = DATA / "five-view-mesh-predictions.json"
HYBRID_REPORT = DATA / "dense-benchmark" / "facestudio-base-uv-ratio-hybrid" / "results.json"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "all" / "subjects"
TRUTH_PATH = DATA / "ast-face" / "registered.f32"
OUTPUT = DATA / "dense-benchmark" / "facestudio-base-uv-ratio-hybrid" / "ast-surface-score.json"
STABLE = np.asarray([33, 133, 362, 263, 61, 291, 152], dtype=np.int64)
IOD_IDS = np.asarray([133, 362], dtype=np.int64)
SAMPLE_N = 100_000


def sample_surface(vertices, faces, seed):
    tri = vertices[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2.
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(faces), SAMPLE_N, p=area / area.sum())
    uv = rng.random((SAMPLE_N, 2))
    reflect = uv.sum(axis=1) > 1.
    uv[reflect] = 1. - uv[reflect]
    t = tri[selected]
    return t[:, 0] + uv[:, :1] * (t[:, 1] - t[:, 0]) + uv[:, 1:] * (t[:, 2] - t[:, 0])


def chamfer(predicted_points, reference_points, mask_center=None, radius=None):
    pred, ref = predicted_points, reference_points
    if mask_center is not None:
        pred = pred[np.linalg.norm(pred - mask_center[None, :], axis=1) <= radius]
        ref = ref[np.linalg.norm(ref - mask_center[None, :], axis=1) <= radius]
    if len(pred) < 100 or len(ref) < 100:
        raise ValueError(f"Surface ROI too sparse: prediction={len(pred)} reference={len(ref)}")
    d = np.r_[cKDTree(ref).query(pred, workers=-1)[0], cKDTree(pred).query(ref, workers=-1)[0]]
    return {"meanMm": float(d.mean()), "medianMm": float(np.median(d)), "p90Mm": float(np.quantile(d, .9)),
            "predictionSamples": int(len(pred)), "referenceSamples": int(len(ref))}


def paired(candidate, baseline, seed):
    d = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    boot = np.random.default_rng(seed).choice(d, size=(50_000, len(d)), replace=True).mean(axis=1)
    return {"meanCandidateMinusBaselineMm": float(d.mean()),
            "bootstrap95CI": [float(x) for x in np.quantile(boot, [.025, .975])],
            "subjectsImproved": int((d < 0).sum()), "subjectsWorse": int((d > 0).sum())}


def main():
    fs_template, faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv_face_ids, uv_bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    baseline_rows = {int(r["subject"]): r for r in json.loads(AST_PREDICTIONS.read_text(encoding="utf-8"))["rows"]}
    hybrid_rows = {int(r["subject"]): r for r in json.loads(HYBRID_REPORT.read_text(encoding="utf-8"))["astFace"]["rows"]}
    truth_all = np.fromfile(TRUTH_PATH, "<f4").reshape(-1, 468, 3)
    rows = []
    for sid in sorted(set(baseline_rows) & set(hybrid_rows)):
        baseline = np.asarray(baseline_rows[sid]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        truth = np.asarray(truth_all[sid], dtype=np.float64)
        hybrid, hybrid_faces = read_ply(DATA / hybrid_rows[sid]["mesh"])
        if not np.array_equal(hybrid_faces, faces):
            raise ValueError(f"AST {sid}: hybrid topology mismatch")
        uv_vertices, uv_actual_faces = read_ply(UV_ROOT / str(sid) / "result.ply")
        if not np.array_equal(uv_actual_faces, uv_faces):
            raise ValueError(f"AST {sid}: UVFaceFusion topology mismatch")
        mapped_uv = np.einsum("ij,ijk->ik", uv_bary, uv_vertices[uv_faces[uv_face_ids]])
        # Map the UVFaceFusion surface to Face Studio units/frame using only
        # stable non-nasal template points; then apply the shared AST scorer.
        mapped_uv = transform_mesh(mapped_uv, mapped_uv[STABLE], baseline[STABLE])
        aligned = {"FaceStudio": rigid_align_seven(baseline, truth),
                   "FaceStudio+UVratio": rigid_align_seven(hybrid, truth),
                   "UVFaceFusion": rigid_align_seven(mapped_uv, truth)}
        truth_points = sample_surface(truth, faces, 20261400 + sid)
        pred_points = {name: sample_surface(mesh, faces, 20261500 + sid * 3 + i)
                       for i, (name, mesh) in enumerate(aligned.items())}
        iod = float(np.linalg.norm(truth[IOD_IDS[0]] - truth[IOD_IDS[1]]))
        nose_center = truth[4]
        scores = {}
        for name, mesh in aligned.items():
            scores[name] = {"wholeSurface": chamfer(pred_points[name], truth_points),
                            "nasalSurface0_75Iod": chamfer(pred_points[name], truth_points, nose_center, .75 * iod),
                            "nasalSurface1_0Iod": chamfer(pred_points[name], truth_points, nose_center, iod),
                            "landmarkScores": score(mesh, truth)}
        rows.append({"subject": sid, "iodMm": iod, "scores": scores})

    summaries, comparisons = {}, {}
    for metric in ("wholeSurface", "nasalSurface0_75Iod", "nasalSurface1_0Iod"):
        summaries[metric] = {method: {stat: float(np.mean([r["scores"][method][metric][stat] for r in rows]))
                                      for stat in ("meanMm", "medianMm", "p90Mm", "predictionSamples", "referenceSamples")}
                             for method in ("FaceStudio", "FaceStudio+UVratio", "UVFaceFusion")}
        comparisons[metric] = {baseline: paired(
            [r["scores"]["FaceStudio+UVratio"][metric]["meanMm"] for r in rows],
            [r["scores"][baseline][metric]["meanMm"] for r in rows],
            20261600 + len(comparisons) * 10 + i)
            for i, baseline in enumerate(("FaceStudio", "UVFaceFusion"))}
    landmark_summary = {method: {metric: float(np.mean([r["scores"][method]["landmarkScores"][metric] for r in rows]))
                                 for metric in ("whole468MeanErrorMm", "nose12MeanErrorMm",
                                                "widthIwdRatioApePercent", "noseLengthMaeMm", "noseHeightMaeMm")}
                        for method in ("FaceStudio", "FaceStudio+UVratio", "UVFaceFusion")}
    result = {
        "dataset": "AST-Face controlled renders with registered 468-point meshes; 96 exact matched five-view subjects",
        "protocol": "Map UVFaceFusion onto Face Studio topology by canonical barycentric projection, scale/frame match to Face Studio on seven stable non-nasal controls, then rigidly align all methods to the same seven AST ground-truth controls. Compare 100,000 area-weighted surface samples over the full face and in fixed spheres centered at ground-truth nose-tip index 4 (radii 0.75 and 1.0 IOD). No scan geometry enters prediction or the ratio hybrid.",
        "uvToFaceStudioMappingDistanceCanonicalP95": float(np.quantile(mapping_distance, .95)),
        "subjects": len(rows), "surfaceSummaries": summaries, "hybridPairedComparisons": comparisons,
        "landmarkMetricMeans": landmark_summary, "rows": rows,
        "limitations": ["AST-Face uses controlled renders and was used in previous project experiments; this is exploratory cross-dataset evidence, not an untouched final test.",
                        "The UVFaceFusion-to-FaceStudio mapping introduces cross-topology correspondence error.",
                        "The hybrid's ratio is set to UVFaceFusion's estimate from the same images, so ratio MAPE is equal by construction."],
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"surfaceSummaries": summaries, "hybridPairedComparisons": comparisons,
                      "landmarkMetricMeans": landmark_summary}, indent=2))


if __name__ == "__main__":
    main()
