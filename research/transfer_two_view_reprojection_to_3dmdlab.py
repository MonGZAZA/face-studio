"""Transfer frozen two-view dense-reprojection refinement to the 3dMDLab pilot."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from ratio_uv_anchors import estimate_uv_cameras, share_camera_focal_length
from score_realdenseface_calibrated_uv_triangulation import triangulate, template_uvs, align_similarity
from score_realdenseface_dense_surface_shape_cues import canonical_fs
from score_realdenseface_dense_uv_correction import measurements, write_ply
from score_realdenseface_visibility_smooth_refinement import graph_laplacian, fit_mesh
from experiment_realdenseface_nasal_weighted_reprojection import nasal_mask, NOSE_SCORE_IDS
from score_realdenseface_anchor_corrected_shape import ratio
from score_3dmdlab_surface import transform_mesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
MODEL_INPUTS = DATA / "3dmdlab-face-studio-meshes.json"
REALDENSE_TARGETS = DATA / "realdenseface-two-view-nasal-reprojection.json"
UV_ROOT = DATA / "dense-benchmark/uvfacefusion/3dmdlab-real-all/subjects"
OUT = DATA / "3dmdlab-two-view-nasal-reprojection-transfer.json"
OUT_DIR = DATA / "3dmdlab-two-view-nasal-reprojection-meshes"
STABLE_FS_IDS = np.asarray([33, 133, 362, 263, 61, 291, 152], dtype=int)


def inverse_uv_observations(folder: Path, targets: np.ndarray,
                            image_sizes: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    observations, distances = [], []
    for view, (width, height) in enumerate(image_sizes):
        uv = np.load(folder / "uv" / f"{view}_uv.npy", allow_pickle=False)
        mask = np.load(folder / "mask" / f"{view}.npy", allow_pickle=False)
        if mask.shape[:2] != uv.shape[:2]:
            mask = cv2.resize(mask, (uv.shape[1], uv.shape[0]), interpolation=cv2.INTER_LINEAR)
        yy, xx = np.nonzero(mask > .8)
        dist, index = cKDTree(uv[yy, xx]).query(targets, k=4)
        coords = np.stack((xx[index], yy[index]), axis=-1)
        radius = np.linalg.norm(coords - coords[:, :1], axis=2)
        weight = np.exp(-.5 * (dist / .006) ** 2 - .5 * (radius / 6.) ** 2)
        weight /= np.maximum(weight.sum(axis=1, keepdims=True), 1e-20)
        pixel = np.sum(coords * weight[..., None], axis=1)
        side = min(width, height)
        origin = np.asarray([(width - side) // 2, (height - side) // 2])
        pixel = (pixel + .5) * (side / uv.shape[0]) + origin - .5
        observations.append(pixel)
        distances.append(dist[:, 0])
    return np.asarray(observations), np.asarray(distances)


def main() -> None:
    model_data = json.loads(MODEL_INPUTS.read_text(encoding="utf-8"))
    config_data = json.loads(REALDENSE_TARGETS.read_text(encoding="utf-8"))
    selected = config_data["selected"]
    fs_template, fs_faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    uv_targets, _ = template_uvs()
    face_ids, bary, map_distance = project_template(fs_template, uv_template, uv_faces)
    nasal = nasal_mask(fs_faces)
    camera_vertex_ids = np.flatnonzero(nasal < .01)
    laplacian = graph_laplacian(fs_faces)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for fs_row in model_data["rows"]:
        subject = int(fs_row["subject"])
        folder = UV_ROOT / str(subject)
        images = [cv2.imread(str(DATA / "3dmdlab-real" / "captures" / str(subject) / f"{view}.png"))
                  for view in range(2)]
        if any(image is None for image in images):
            raise FileNotFoundError(f"Missing 3dMDLab two-view image for subject {subject}")
        image_sizes = [image.shape[1::-1] for image in images]
        observations, distances = inverse_uv_observations(folder, uv_targets, image_sizes)
        uv_mesh, topology = read_ply(folder / "result.ply")
        if not np.array_equal(topology, uv_faces):
            raise ValueError(f"UVFaceFusion topology mismatch for 3dMDLab subject {subject}")
        dense_mapped = np.einsum("ij,ijk->ik", bary, uv_mesh[uv_faces[face_ids]])
        raw = np.asarray(fs_row["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
        # Calibrate the arbitrary UVFaceFusion model scale to the frozen Face
        # Studio input using non-nasal stable anchors before estimating cameras.
        dense_mapped_fs = transform_mesh(dense_mapped, dense_mapped[STABLE_FS_IDS], raw[STABLE_FS_IDS])
        projections, camera_residuals = estimate_uv_cameras(
            dense_mapped_fs[camera_vertex_ids] * 10., observations[:, camera_vertex_ids], image_sizes)
        shared_projections, shared_residuals, shared_focal_scale = share_camera_focal_length(
            projections, dense_mapped_fs * 10., observations, image_sizes)

        def fit_camera_variant(projection_set: np.ndarray, tag: str):
            triangulated, support, _ = triangulate(observations, projection_set, distances, .006, 16.)
            stable = np.isfinite(triangulated).all(axis=1) & (support >= 2)
            if stable.sum() < 100:
                raise RuntimeError(f"3dMDLab subject {subject}: only {stable.sum()} two-view vertices triangulated ({tag})")
            prior = align_similarity(raw * 10., triangulated[stable], ids=np.flatnonzero(stable))
            row = {"subject": subject, "positionsCm": raw.reshape(-1).tolist()}
            item = {"row": row, "observations": observations, "projections": projection_set,
                    "distances": distances, "prior": prior, "stable": stable,
                    "support": support, "triangulated": triangulated}
            refined, diagnostics = fit_mesh(
                item, laplacian, selected["priorStrength"], selected["smoothStrength"],
                region_weight=selected["nasalObservationWeight"], region_mask=nasal)
            refined_cm = refined / 10.
            if not np.isfinite(refined_cm).all():
                if tag == "shared-focal":
                    return {"available": False, "rejectionReason": "non-finite coordinates"}
                raise ValueError(f"Non-finite refined coordinates for subject {subject} ({tag})")
            alar_width_cm = measurements(refined_cm)["alarWidthCm"]
            if not 1.0 < alar_width_cm < 10.0:
                if tag == "shared-focal":
                    return {"available": False,
                            "rejectionReason": f"implausible alar width {alar_width_cm:.4f} cm"}
                raise ValueError(f"Implausible nasal width {alar_width_cm:.4f} cm for subject {subject} ({tag}); check units")
            ply = OUT_DIR / f"subject-{subject:02d}-{tag}.ply"
            write_ply(ply, refined_cm, fs_faces)
            return {"available": True, "positionsCm": refined_cm.reshape(-1).tolist(),
                    "ratio": ratio(refined_cm), "measurements": measurements(refined_cm),
                    "meshPly": str(ply.relative_to(DATA)),
                    "cameraMedianResidualPx": [float(x) for x in camera_residuals] if tag == "independent" else [float(x) for x in shared_residuals],
                    "stableTriangulatedVertices": int(stable.sum()),
                    "fitDiagnostics": diagnostics}

        independent = fit_camera_variant(projections, "independent")
        shared = fit_camera_variant(shared_projections, "shared-focal")
        rows.append({"subject": subject, "inputSha256": fs_row["inputSha256"],
                     "independentFocal": independent, "sharedFocal": shared,
                     "sharedFocalScale": float(shared_focal_scale)})
    result = {"dataset": "iBUG 3dMDLab real external two-view transfer pilot",
              "trainingDataset": "RealDenseFace-Ava256 official two-view train split",
              "trainingSubjects": config_data["trainSubjects"],
              "configuration": selected,
              "adaptedOn3dMDLab": False,
              "cameraProtocol": "Per-view cameras estimated from UVFaceFusion-mapped 3D points and non-nasal UV correspondences in the exact two input images. Also fit a sensitivity variant that shares one focal-length scale across the two views. No scan labels used.",
              "geometryMappingDistanceCanonicalUnits": {"mean": float(map_distance.mean()),
                                                         "p95": float(np.quantile(map_distance, .95))},
              "subjects": len(rows), "rows": rows,
              "sharedFocalCameraSensitivity": {"completeSubjects": sum(r["sharedFocal"]["available"] for r in rows),
                                                "totalSubjects": len(rows),
                                                "rejections": [{"subject": r["subject"],
                                                                "reason": r["sharedFocal"]["rejectionReason"]}
                                                               for r in rows if not r["sharedFocal"]["available"]]},
              "limitations": ["Four independent external subjects and eight expression-specific scans.",
                              "3dMDLab camera poses are estimated from UVFaceFusion dense correspondences, unlike the calibrated RealDenseFace training cameras.",
                              "External scan landmarks are used only by the separate scorer, never by this transfer."]}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "configuration": selected,
                      "subjects": len(rows),
                      "independentFocalResidualPx": [r["independentFocal"]["cameraMedianResidualPx"] for r in rows],
                      "sharedFocalSensitivity": result["sharedFocalCameraSensitivity"],
                      "independentFocalStableVertices": [r["independentFocal"]["stableTriangulatedVertices"] for r in rows],
                      "sharedFocalStableVertices": [r["sharedFocal"].get("stableTriangulatedVertices") for r in rows]}, indent=2))


if __name__ == "__main__":
    main()
