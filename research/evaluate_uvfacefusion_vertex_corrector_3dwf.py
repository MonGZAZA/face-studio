"""Cross-domain evaluation of the frozen RealDenseFace corrector on 3DWF.

The model is trained only on RealDenseFace identities. 3DWF is scored against
its paired low-resolution point clouds and five 3D landmarks; cloud points are
never used to adapt predictions. This is a sensor-cloud diagnostic, not a
high-resolution scan benchmark.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
sys.path.insert(0, str(ROOT / "research"))
import experiment_uvfacefusion_three_view_vertex_corrector as exp
import experiment_three_view_local_region_residual as local_exp
from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_3dwf_dense_pilot import ARCHIVE, parse_cloud, parse_landmarks, similarity, transform


def stable(points: np.ndarray) -> np.ndarray:
    ids = np.asarray((33, 133, 362, 263, 61, 291, 1))
    selected = points[ids]
    return np.stack((selected[:2].mean(axis=0), selected[2:4].mean(axis=0),
                     selected[4], selected[5], selected[6]))


def surface_scores(vertices: np.ndarray, faces: np.ndarray, cloud: np.ndarray,
                   iod: float, seed: int) -> dict:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    sampled, _ = trimesh.sample.sample_surface(mesh, 5000, seed=seed)
    scan_to_mesh = trimesh.proximity.closest_point_naive(mesh, cloud)[1]
    mesh_to_scan = cKDTree(cloud).query(sampled, k=1)[0]
    sym = (scan_to_mesh.mean() + mesh_to_scan.mean()) / (2 * iod) * 100
    return {"symmetricMeanPercentIod": float(sym),
            "scanToMeshMeanPercentIod": float(scan_to_mesh.mean() / iod * 100),
            "meshToScanMeanPercentIod": float(mesh_to_scan.mean() / iod * 100),
            "cloudPoints": int(len(cloud))}


def main() -> None:
    exp.VIEWS = (0, 1, 2)
    model_path = DATA / "uvfacefusion-3-view-vertex-corrector-0-1-2.json"
    report = json.loads(model_path.read_text(encoding="utf-8"))
    local_report = json.loads((DATA / "uvfacefusion-three-view-local-region-residual.json").read_text(encoding="utf-8"))
    local_cfg = local_report["finalRegionConfig"]
    model = {key: np.asarray(value, dtype=np.float64) if isinstance(value, list) else value
             for key, value in report["model"].items()}
    beta = float(report["trainingOofLocalRatioWarpSelection"]["selectedBeta"])
    sigma = float(report["trainingOofLocalRatioWarpSelection"]["selectedSigmaIod"])
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv_coords = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    fs_template, fs_faces = exp.canonical_fs()
    face_ids, bary, _ = project_template(fs_template, uv_template, uv_faces)
    source_rows = json.loads((DATA / "3dwf-full-fusion-meshes.json").read_text(encoding="utf-8"))["rows"]
    source_rows = {int(row["subject"]): row for row in source_rows}
    ids = sorted(source_rows)
    rows = []

    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in ids:
            base = np.asarray(source_rows[sid]["positionsCm"], dtype=np.float64).reshape(468, 3)
            row = {"subject": sid, "positionsCm": base.reshape(-1).tolist()}
            proposal, support = exp.load_cues(row, face_ids, bary, uv_faces, uv_coords, split="3dwf")
            weights = np.clip(support, 0., 1.)
            denom = weights.sum(axis=0)
            uv_proxy = np.einsum("vn,vnc->nc", weights, proposal) / np.maximum(denom[:, None], 1e-8)
            uv_proxy[denom < .5] = base[denom < .5]
            x, _, iod = exp.make_features(base, proposal, support)
            raw = base + exp.predict(model, x[None])[0] * iod
            raw = base + (raw - base) * np.asarray(model["vertexGain"], dtype=np.float64)[:, None]
            localized_raw = local_exp.localize(base, raw, float(local_cfg["alphaNose"]),
                                                float(local_cfg["alphaMouth"]),
                                                float(local_cfg["sigmaIod"]))
            local_guard, local_quality = exp.topology_safe_scale(base, localized_raw, fs_faces)
            localized = base + local_guard * (localized_raw - base)
            smoothing = model["meshSmoothing"]
            raw = base + exp.smooth_displacement(raw - base, fs_faces,
                                                  float(smoothing["strength"]),
                                                  int(smoothing["steps"]))
            guard, guard_quality = exp.topology_safe_scale(base, raw, fs_faces)
            learned = base + guard * (raw - base)
            warped_raw = exp.local_alar_ratio_warp(learned, exp.alar_ratio(uv_proxy), beta, sigma)
            warp_guard, warp_quality = exp.topology_safe_scale(base, warped_raw, fs_faces)
            candidate = base + warp_guard * (warped_raw - base)
            cloud = parse_cloud(archive, sid)
            marks = parse_landmarks(archive, sid)
            target_anchors = marks[[0, 1, 3]]  # eyes and left mouth; nose/right mouth held out
            iod_scan = float(np.linalg.norm(marks[0] - marks[1]))
            scores, heldout = {}, {}
            for name, mesh in (("faceStudio", base), ("learnedResidualOnly", learned),
                               ("localizedNoseMouthResidual", localized),
                               ("correctorPlusPerViewMeanRatioWarp", candidate)):
                stable_mesh = stable(mesh)
                sim = similarity(stable_mesh[[0, 1, 2]], target_anchors)
                aligned = transform(mesh, sim)
                aligned_stable = transform(stable_mesh, sim)
                scores[name] = surface_scores(aligned, fs_faces, cloud, iod_scan, 20261224 + sid)
                heldout[name] = {"noseTipErrorPercentIod": float(np.linalg.norm(aligned_stable[4] - marks[2]) / iod_scan * 100),
                                 "rightMouthErrorPercentIod": float(np.linalg.norm(aligned_stable[3] - marks[4]) / iod_scan * 100)}
            rows.append({"subject": sid, "cloudPoints": int(len(cloud)),
                         "topologyGuardScale": float(guard), "ratioWarpGuardScale": float(warp_guard),
                         "localRegionGuardScale": float(local_guard),
                         "localRegionTopologyQuality": local_quality,
                         "topologyQuality": guard_quality, "ratioWarpTopologyQuality": warp_quality,
                         "scores": scores, "heldOutLandmarks": heldout,
                         "faceStudioPositionsCm": base.reshape(-1).tolist(),
                         "learnedResidualPositionsCm": learned.reshape(-1).tolist(),
                         "correctorPlusPerViewMeanRatioWarpPositionsCm": candidate.reshape(-1).tolist()})
            if len(rows) % 15 == 0:
                print(f"scored {len(rows)}/{len(ids)} 3DWF identities", flush=True)

    names = ("faceStudio", "learnedResidualOnly", "localizedNoseMouthResidual",
             "correctorPlusPerViewMeanRatioWarp")
    summary = {}
    rng = np.random.default_rng(20261224)
    for name in names:
        values = np.asarray([r["scores"][name]["symmetricMeanPercentIod"] for r in rows])
        baseline = np.asarray([r["scores"]["faceStudio"]["symmetricMeanPercentIod"] for r in rows])
        delta = values - baseline
        draws = delta[rng.integers(0, len(delta), size=(20000, len(delta)))].mean(axis=1)
        nose = np.asarray([r["heldOutLandmarks"][name]["noseTipErrorPercentIod"] for r in rows])
        mouth = np.asarray([r["heldOutLandmarks"][name]["rightMouthErrorPercentIod"] for r in rows])
        nose_base = np.asarray([r["heldOutLandmarks"]["faceStudio"]["noseTipErrorPercentIod"] for r in rows])
        mouth_base = np.asarray([r["heldOutLandmarks"]["faceStudio"]["rightMouthErrorPercentIod"] for r in rows])
        nose_delta, mouth_delta = nose - nose_base, mouth - mouth_base
        nose_draws = nose_delta[rng.integers(0, len(nose_delta), size=(20000, len(nose_delta)))].mean(axis=1)
        mouth_draws = mouth_delta[rng.integers(0, len(mouth_delta), size=(20000, len(mouth_delta)))].mean(axis=1)
        summary[name] = {"meanSymmetricSurfaceErrorPercentIod": float(values.mean()),
                         "pairedDeltaVsFaceStudio": float(delta.mean()),
                         "pairedSubjectBootstrap95": [float(v) for v in np.quantile(draws, [.025, .975])],
                         "subjectsImproved": int(np.sum(delta < 0)),
                         "meanNoseTipErrorPercentIod": float(np.mean([r["heldOutLandmarks"][name]["noseTipErrorPercentIod"] for r in rows])),
                         "noseTipDeltaVsFaceStudio": float(nose_delta.mean()),
                         "noseTipPairedSubjectBootstrap95": [float(v) for v in np.quantile(nose_draws, [.025, .975])],
                         "noseTipSubjectsImproved": int(np.sum(nose_delta < 0)),
                         "meanRightMouthErrorPercentIod": float(np.mean([r["heldOutLandmarks"][name]["rightMouthErrorPercentIod"] for r in rows])),
                         "rightMouthDeltaVsFaceStudio": float(mouth_delta.mean()),
                         "rightMouthPairedSubjectBootstrap95": [float(v) for v in np.quantile(mouth_draws, [.025, .975])],
                         "rightMouthSubjectsImproved": int(np.sum(mouth_delta < 0))}
    output = DATA / "dense-benchmark" / "uvfacefusion-realdenseface-corrector-3dwf-transfer.json"
    result = {"method": "Frozen three-view per-vertex corrector trained on RealDenseFace only; 3DWF low-resolution sensor clouds and landmarks used only for scoring",
              "localizedMethod": "Training-fold-selected Gaussian support around nose and both mouth corners; scan references excluded from selection and prediction",
              "localizedRegionConfig": local_cfg,
              "trainingSubjects": 232, "crossDomainSubjects": len(rows),
              "protocol": "Three exact RGB inputs per identity; align each mesh to both eyes and left mouth; evaluate symmetric surface distance to the paired 2K point cloud and held-out nose tip/right mouth; normalize by eye distance. This is not a dense high-resolution scan benchmark. Ratio warp target, where reported, is a simple support-weighted mean of sampled per-view UV point maps, not the official fused UVFaceFusion output.",
              "summary": summary, "rows": rows,
              "limitations": ["3DWF point clouds average roughly two thousand points per scan and are low-resolution sensor surfaces.",
                              "The 3DWF corpus has been used in earlier project experiments, although this model was trained only on RealDenseFace.",
                              "Alignment uses three 3D landmarks; the nose tip and other mouth corner are held out.",
                              "Triangle distance uses trimesh closest_point_naive and uniform mesh sampling."]}
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "summary": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
