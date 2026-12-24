"""Score staged Face Studio meshes against all paired 3DWF 2K sensor clouds.

This is a low-resolution RGB-D point-cloud diagnostic, not a Faro scan or
phone-RGB benchmark. Each mesh is similarity-aligned to two eye centers and
one mouth corner; the nose tip and opposite mouth corner are held out.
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
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402

MESHES = DATA / "3dwf-full-fusion-meshes.json"
ARCHIVE = DATA / "3dwf-2k.zip"
OUTPUT = DATA / "3dwf-full-coarse-surface-score.json"


def similarity(source: np.ndarray, target: np.ndarray):
    a, b = source.mean(axis=0), target.mean(axis=0)
    x, y = source - a, target - b
    u, singular, vh = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vh))
    rotation = u @ correction @ vh
    scale = float(np.sum(singular * np.diag(correction)) / np.sum(x * x))
    return scale, rotation, b - scale * a @ rotation


def transform(points: np.ndarray, sim) -> np.ndarray:
    scale, rotation, translation = sim
    return scale * points @ rotation + translation


def main() -> None:
    data = json.loads(MESHES.read_text(encoding="utf-8"))
    topology_data = json.loads((DATA / "3dwf-dense-pilot-meshes.json").read_text(encoding="utf-8"))
    faces = np.asarray(topology_data["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    rows = data["rows"]
    if len(rows) != 90 or len({int(row["subject"]) for row in rows}) != len(rows):
        raise ValueError(f"Expected 90 unique staged mesh IDs, got {len(rows)}")
    scored = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        for row in rows:
            sid = int(row["subject"])
            cloud = parse_cloud(archive, sid)
            marks = parse_landmarks(archive, sid)
            vertices = np.asarray(row["positionsCm"], dtype=np.float64).reshape(-1, 3)
            # Match the established 3DWF protocol: eye centers are averages of
            # two Face Studio points each; left mouth corner is the third anchor.
            # Nose tip and opposite mouth corner remain evaluation points.
            source_anchors = np.stack((vertices[[33, 133]].mean(axis=0),
                                       vertices[[362, 263]].mean(axis=0),
                                       vertices[61]))
            sim = similarity(source_anchors, marks[np.asarray((0, 1, 3))])
            aligned = transform(vertices, sim)
            mesh = trimesh.Trimesh(vertices=aligned, faces=faces, process=False)
            scan_to_mesh = trimesh.proximity.closest_point_naive(mesh, cloud)[1]
            samples, _ = trimesh.sample.sample_surface(mesh, 12000, seed=20261222 + sid)
            mesh_to_cloud = cKDTree(cloud).query(samples, k=1)[0]
            iod = float(np.linalg.norm(marks[0] - marks[1]))
            nose_error = float(np.linalg.norm(transform(vertices[[1]], sim)[0] - marks[2]))
            opposite_mouth_error = float(np.linalg.norm(transform(vertices[[291]], sim)[0] - marks[4]))
            # Production mesh ratio indices: alar width (129,358) / IOD (133,362).
            ratio = float(np.linalg.norm(aligned[129] - aligned[358]) /
                          np.linalg.norm(aligned[133] - aligned[362]))
            scored.append({
                "subject": sid,
                "cloudPoints": int(len(cloud)),
                "eyeDistanceCloudUnits": iod,
                "meshScaleToCloud": float(sim[0]),
                "scanToMeshMeanPercentIod": float(scan_to_mesh.mean() / iod * 100),
                "scanToMeshMedianPercentIod": float(np.median(scan_to_mesh) / iod * 100),
                "scanToMeshP90PercentIod": float(np.quantile(scan_to_mesh, .9) / iod * 100),
                "meshToCloudMeanPercentIod": float(mesh_to_cloud.mean() / iod * 100),
                "symmetricMeanPercentIod": float((scan_to_mesh.mean() + mesh_to_cloud.mean()) /
                                                  (2 * iod) * 100),
                "heldOutNoseTipErrorPercentIod": float(nose_error / iod * 100),
                "heldOutOppositeMouthCornerErrorPercentIod": float(opposite_mouth_error / iod * 100),
                "meshAlarWidthToIodRatio": ratio,
            })

    metrics = [key for key in scored[0] if key not in ("subject", "cloudPoints")]
    summary = {key: {"mean": float(np.mean([r[key] for r in scored])),
                     "median": float(np.median([r[key] for r in scored])),
                     "p90": float(np.quantile([r[key] for r in scored], .9))}
               for key in metrics}
    output = {
        "dataset": "3DWF synchronized Marker1 RGB and 2K RGB-D point clouds",
        "method": "staged Face Studio three-view fusion mesh",
        "n": len(scored),
        "protocol": "same-ID 2K sensor cloud; similarity alignment to two eye centers and one mouth corner; nose tip and opposite mouth corner held out; 6000 uniform mesh surface samples; no ICP; distances normalized by cloud eye distance",
        "groundTruthLimitations": [
            "The 2K reference is a Kinect-derived sensor cloud, not the high-resolution Faro scan.",
            "The alignment uses sparse 3DWF eye/mouth labels and fits scale per subject.",
            "The labeled ratio is a mesh-derived prediction only; no 3DWF ratio ground truth is scored here.",
            "These measurements are a coarse-sensor diagnostic and must not be compared numerically with Faro or NoW scores."
        ],
        "summary": summary,
        "rows": scored,
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "n": len(scored), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
