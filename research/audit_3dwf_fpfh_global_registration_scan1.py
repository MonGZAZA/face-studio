"""Test FPFH/RANSAC global registration for the 3DWF Faro scan-1 crop.

The 2K eye distance supplies a scale initialization of 55 mm. This is a
population-scale prior, not a subject-specific scan label. Subject 1's manual
Faro crop is used only to quantify this feasibility result.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import open3d as o3d
import pye57

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "3dwf-fpfh-global-registration-scan1.json"
sys.path.insert(0, str(ROOT / "research"))
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402
from score_3dwf_faro_scan1_pilot import scan_crop, transform, register_cloud_to_scan  # noqa: E402


def cloud(points: np.ndarray, voxel: float) -> tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd = pcd.voxel_down_sample(voxel)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 2.5, max_nn=40))
    pcd.normalize_normals()
    feature = o3d.pipelines.registration.compute_fpfh_feature(
        pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 5.0, max_nn=100))
    return pcd, feature


def main() -> None:
    with zipfile.ZipFile(DATA / "3dwf-2k.zip") as archive:
        source_raw = parse_cloud(archive, 1)
        landmarks = parse_landmarks(archive, 1)
    iod_source = float(np.linalg.norm(landmarks[0] - landmarks[1]))
    scale_prior_mm = 55.0
    scale = (scale_prior_mm / 1000) / iod_source
    source = source_raw * scale

    e57 = pye57.E57(str(DATA / "3dwf-scan1.e57"))
    try:
        scan = e57.read_scan(0, ignore_missing_fields=True)
    finally:
        e57.close()
    full = np.column_stack([scan["cartesianX"], scan["cartesianY"], scan["cartesianZ"]]).astype(np.float64)
    full = full[np.isfinite(full).all(axis=1)]
    top = float(np.quantile(full[:, 1], .999))
    seed = full[full[:, 1] >= np.quantile(full[:, 1], .995)]
    center = np.median(seed[:, [0, 2]], axis=0)
    mask = ((full[:, 1] >= top - .20) & (full[:, 1] <= top + .01) &
            (np.linalg.norm(full[:, [0, 2]] - center, axis=1) <= .35))
    target = full[mask]

    voxel = .006
    src_pcd, src_fpfh = cloud(source, voxel)
    tgt_pcd, tgt_fpfh = cloud(target, voxel)
    reg = o3d.pipelines.registration
    result = reg.registration_ransac_based_on_feature_matching(
        src_pcd, tgt_pcd, src_fpfh, tgt_fpfh, True, voxel * 2.0,
        reg.TransformationEstimationPointToPoint(False), 4,
        [reg.CorrespondenceCheckerBasedOnEdgeLength(.85),
         reg.CorrespondenceCheckerBasedOnDistance(voxel * 2.0)],
        reg.RANSACConvergenceCriteria(100000, .999))
    source_full = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(source))
    icp = reg.registration_icp(source_full, o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target)),
                               voxel * 2.5, result.transformation,
                               reg.TransformationEstimationPointToPoint(),
                               reg.ICPConvergenceCriteria(max_iteration=100))
    manual_transform, manual_stats = register_cloud_to_scan(source_raw, scan_crop(full))
    manual_landmarks = transform(landmarks, manual_transform)
    homog = np.column_stack([landmarks * scale, np.ones(len(landmarks))])
    global_landmarks = (icp.transformation @ homog.T).T[:, :3]
    deviations = np.linalg.norm(global_landmarks - manual_landmarks, axis=1) * 1000
    source_full.transform(icp.transformation)
    result_out = {
        "dataset": "3DWF Faro scan 1",
        "status": "single-subject global-registration feasibility; manual crop used only for evaluation",
        "method": "55 mm population IOD scale prior, 6 mm voxel FPFH, mutual feature matching, RANSAC, then point-to-point ICP",
        "sourcePoints": int(len(source)), "targetCropPoints": int(len(target)),
        "sourceDownsampled": int(len(src_pcd.points)), "targetDownsampled": int(len(tgt_pcd.points)),
        "sourceIodRawUnits": iod_source, "scalePriorMm": scale_prior_mm,
        "ransac": {"fitness": float(result.fitness), "inlierRmseM": float(result.inlier_rmse)},
        "icp": {"fitness": float(icp.fitness), "inlierRmseM": float(icp.inlier_rmse)},
        "manualCropReference": manual_stats,
        "mappedIodMm": float(np.linalg.norm(global_landmarks[0] - global_landmarks[1]) * 1000),
        "landmarkDeviationFromManualMm": {"mean": float(deviations.mean()),
                                         "median": float(np.median(deviations)),
                                         "max": float(deviations.max()), "perLandmark": deviations.tolist()},
        "transform": icp.transformation.tolist(),
        "interpretation": "This is one subject; do not claim cohort registration accuracy from this result.",
    }
    OUT.write_text(json.dumps(result_out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result_out.items() if k != "transform"}, indent=2))


if __name__ == "__main__":
    main()
