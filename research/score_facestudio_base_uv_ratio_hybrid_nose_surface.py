"""Score the ratio-fused mesh on a scan-defined nasal surface neighborhood."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from dense_ply_io import read_ply
from score_dense_benchmark import reference_anchors, vgg_reference
from score_realdenseface_dense_surface_shape_cues import canonical_fs
from score_realdenseface_shape_correction_surface import similarity_transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-two-view-shape-targets.json"
HYBRID = DATA / "dense-benchmark" / "facestudio-base-uv-ratio-hybrid" / "results.json"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-validation-all" / "subjects"
VGG_ROOT = DATA / "dense-benchmark" / "vggtface" / "realdenseface-av256-validation-all" / "subjects"
REGISTRATIONS = DATA / "RealDenseFace-Ava256" / "registrations"
ASSETS = DATA / "dense-weights" / "realdenseface-flame-assets.npz"
OUT = DATA / "dense-benchmark" / "facestudio-base-uv-ratio-hybrid" / "nasal-surface-score.json"
ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)
NOSE_POINTS = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=np.int64)
SAMPLE_N = 100_000


def sample_surface(vertices, faces, seed):
    triangles = np.asarray(vertices)[np.asarray(faces, dtype=np.int64)]
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                   triangles[:, 2] - triangles[:, 0]), axis=1) / 2.
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(faces), SAMPLE_N, p=area / area.sum())
    uv = rng.random((SAMPLE_N, 2))
    flip = uv.sum(axis=1) > 1.
    uv[flip] = 1. - uv[flip]
    tri = triangles[selected]
    return tri[:, 0] + uv[:, :1] * (tri[:, 1] - tri[:, 0]) + uv[:, 1:] * (tri[:, 2] - tri[:, 0])


def metrics(prediction_points, scan_points, center, radius):
    p = prediction_points[np.linalg.norm(prediction_points - center[None, :], axis=1) <= radius]
    t = scan_points[np.linalg.norm(scan_points - center[None, :], axis=1) <= radius]
    if len(p) < 100 or len(t) < 100:
        raise ValueError(f"Sparse nasal ROI: prediction={len(p)}, scan={len(t)}")
    distances = np.r_[cKDTree(t).query(p, workers=-1)[0], cKDTree(p).query(t, workers=-1)[0]]
    return {"symmetricChamferMeanMm": float(distances.mean()),
            "symmetricChamferMedianMm": float(np.median(distances)),
            "symmetricChamferP90Mm": float(np.quantile(distances, .9)),
            "predictionSamples": int(len(p)), "scanSamples": int(len(t))}


def bootstrap(delta, seed):
    delta = np.asarray(delta, dtype=np.float64)
    samples = np.random.default_rng(seed).choice(delta, (50_000, len(delta)), replace=True).mean(axis=1)
    return {"meanCandidateMinusBaselineMm": float(delta.mean()),
            "bootstrap95CI": [float(x) for x in np.quantile(samples, [.025, .975])],
            "subjectsImproved": int((delta < 0).sum()), "subjectsWorse": int((delta > 0).sum())}


def main():
    targets = json.loads(TARGETS.read_text(encoding="utf-8"))["datasets"]["validation"]["rows"]
    hybrid = json.loads(HYBRID.read_text(encoding="utf-8"))["realDenseFace"]
    hybrid_rows = {int(r["subject"]): r for r in hybrid["rows"]}
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv_texture = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(uv_template, uv_faces, uv_texture)
    _, _, vgg_anchors = vgg_reference(DATA, uv_anchors)
    _, fs_faces = canonical_fs()
    scan_faces = np.load(ASSETS, allow_pickle=False)["faces"].astype(np.int64)
    per_subject = []
    for row in targets:
        sid = int(row["subject"])
        reg = np.load(REGISTRATIONS / f"{row['sourceSubject']}.npz", allow_pickle=False)
        frame = np.flatnonzero(reg["frame_ids"].astype(str) == str(row["sourceFrame"]))
        if len(frame) != 1:
            raise ValueError(f"Subject {sid}: scan frame is missing or duplicated")
        scan_vertices = reg["vertices_world"][int(frame[0])].astype(np.float64)
        base = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
        target468 = np.asarray(row["targetPositionsCm"], dtype=np.float64).reshape(468, 3) * 10.
        target_anchors = np.asarray(row["referencePointsWorld"], dtype=np.float64)
        rot, scale, trans = similarity_transform(target468[ANCHORS], target_anchors)
        nose_center = scale * target468[4] @ rot + trans
        anchor_fit_rmse = float(np.sqrt(np.mean(np.sum((scale * target468[ANCHORS] @ rot + trans - target_anchors) ** 2, axis=1))))
        nose_center_scan_distance = float(cKDTree(scan_vertices).query(nose_center, workers=-1)[0])
        iod = float(np.linalg.norm(target_anchors[2] - target_anchors[3]))
        hybrid_mesh, fs_actual = read_ply(DATA / hybrid_rows[sid]["mesh"])
        if not np.array_equal(fs_actual, fs_faces):
            raise ValueError(f"Subject {sid}: hybrid topology mismatch")

        method_meshes = {}
        method_anchors = np.stack([base[i] for i in ANCHORS])
        r, s, t = similarity_transform(method_anchors, target_anchors)
        method_meshes["FaceStudio"] = (s * base @ r + t, fs_faces)
        r, s, t = similarity_transform(hybrid_mesh[ANCHORS], target_anchors)
        method_meshes["FaceStudio+UVratio"] = (s * hybrid_mesh @ r + t, fs_faces)

        uv_vertices, uv_topology = read_ply(UV_ROOT / str(sid) / "result.ply")
        uv_method_anchors = np.stack([np.asarray(a["weights"]) @ uv_vertices[np.asarray(a["face"], dtype=np.int64)]
                                      for a in uv_anchors])
        r, s, t = similarity_transform(uv_method_anchors, target_anchors)
        method_meshes["UVFaceFusion"] = (s * uv_vertices @ r + t, uv_topology.astype(np.int64))

        vgg_vertices, vgg_topology = read_ply(VGG_ROOT / str(sid) / "result.ply")
        vgg_method_anchors = np.stack([np.asarray(a["weights"]) @ vgg_vertices[np.asarray(a["face"], dtype=np.int64)]
                                       for a in vgg_anchors])
        r, s, t = similarity_transform(vgg_method_anchors, target_anchors)
        method_meshes["VGGTFace"] = (s * vgg_vertices @ r + t, vgg_topology.astype(np.int64))

        scan = (scan_vertices, scan_faces)
        row_scores = {"subject": sid, "iodMm": iod, "noseCenterWorldMm": nose_center.tolist(),
                      "targetAnchorFitRmseMm": anchor_fit_rmse,
                      "noseCenterNearestScanVertexMm": nose_center_scan_distance, "radii": {}}
        scan_samples = sample_surface(scan_vertices, scan_faces, 20261280 + sid)
        prediction_samples = {name: sample_surface(mesh[0], mesh[1], 20261281 + sid * 7 + i)
                              for i, (name, mesh) in enumerate(method_meshes.items())}
        for radius_iwd in (.75, 1.0):
            radius = radius_iwd * iod
            block = {name: metrics(prediction_samples[name], scan_samples, nose_center, radius)
                     for name in method_meshes}
            row_scores["radii"][str(radius_iwd)] = block
        per_subject.append(row_scores)

    summaries, comparisons = {}, {}
    for radius_iwd in (.75, 1.0):
        key = str(radius_iwd)
        summaries[key] = {name: {
            metric: float(np.mean([r["radii"][key][name][metric] for r in per_subject]))
            for metric in ("symmetricChamferMeanMm", "symmetricChamferMedianMm", "symmetricChamferP90Mm",
                           "predictionSamples", "scanSamples")}
            for name in ("FaceStudio", "FaceStudio+UVratio", "UVFaceFusion", "VGGTFace")}
        comparisons[key] = {baseline: bootstrap(
            [r["radii"][key]["FaceStudio+UVratio"]["symmetricChamferMeanMm"] -
             r["radii"][key][baseline]["symmetricChamferMeanMm"] for r in per_subject],
            20261330 + int(radius_iwd * 100) + i)
            for i, baseline in enumerate(("FaceStudio", "UVFaceFusion", "VGGTFace"))}
    result = {
        "dataset": "RealDenseFace-Ava256 registered scans; 11 reused validation identities",
        "protocol": "For each method, fit the existing four scan-defined alar/inner-canthal anchors; define nasal ROI as a 3D sphere centered at target-topology nose tip index 4, with radius 0.75 or 1.0 times scan IOD; compare symmetric surface Chamfer on 100,000 area-weighted samples per mesh. The scan is used only for alignment/ROI/scoring, never to build the hybrid.",
        "methods": "Face Studio, UVFaceFusion, VGGTFace and Face Studio base + same-image UVFaceFusion ratio warp",
        "summariesByRadiusIod": summaries,
        "hybridMinusBaselineByRadiusIod": comparisons,
        "rows": per_subject,
        "limitations": ["The 11 validation scans have been reused in prior model development.",
                        "The ROI is a scan-defined spherical neighborhood around the registered nose tip; it includes nearby perinasal tissue and is reported at two fixed radii as a sensitivity check.",
                        "This tests geometry/measurement trade-offs, not a newly trained model; the ratio is inherited from UVFaceFusion by construction."],
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summariesByRadiusIod": summaries, "hybridMinusBaselineByRadiusIod": comparisons}, indent=2))


if __name__ == "__main__":
    main()
