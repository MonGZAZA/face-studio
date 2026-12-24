"""Lift the frozen local nasal residual onto the original dense UVFaceFusion mesh."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_3dmdlab_surface import transform_mesh
from score_realdenseface_dense_surface_shape_cues import canonical_fs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "3dmdlab-real-all" / "subjects"
FS_DATA = DATA / "3dmdlab-face-studio-meshes.json"
PATCH_DATA = DATA / "two-view-uvfacefusion-local-nasal-patch-3dmdlab-results.json"
CALIBRATION_DATA = DATA / "two-view-uvfacefusion-local-nasal-patch-dense-lift-selection.json"
OUT_DIR = DATA / "two-view-uvfacefusion-local-nasal-patch-dense-meshes"
HYBRID_DATA = DATA / "two-view-uvbase-component-ratio-hybrid.json"
OUT_JSON = DATA / "two-view-uvfacefusion-local-nasal-patch-dense-transfer.json"

STABLE = np.asarray((33, 133, 362, 263, 61, 291, 152), dtype=np.int64)
NOSE = np.asarray((168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327), dtype=np.int64)
MEASURE_IDS = np.asarray((129, 358, 133, 362, 168, 4, 2, 33, 263), dtype=np.int64)


def main() -> None:
    fs, fs_faces = canonical_fs()
    calibration = json.loads(CALIBRATION_DATA.read_text(encoding="utf-8"))
    selected_lift = calibration["selected"]
    neighbors = int(selected_lift["neighbors"])
    softening_iod = float(selected_lift["softeningIOD"])
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    face_ids, bary, mapping_distance = project_template(fs, uv_template, uv_faces)
    fs_by_subject = {int(row["subject"]): row for row in json.loads(FS_DATA.read_text())["rows"]}
    patch_by_subject = {int(row["subject"]): row for row in json.loads(PATCH_DATA.read_text())["externalRows"]}
    hybrid_by_subject = {int(row["subject"]): row for row in json.loads(HYBRID_DATA.read_text())["externalRows"]}
    hybrid_radius = float(json.loads(HYBRID_DATA.read_text())["selected"]["sigmaEyeWidth"])
    result_rows = []
    OUT_DIR.mkdir(exist_ok=True)

    for subject in sorted(patch_by_subject):
        fs_row = fs_by_subject[subject]
        raw_fs = np.asarray(fs_row["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
        uv_path = UV_ROOT / str(subject) / "result.ply"
        uv_vertices, faces = read_ply(uv_path)
        if not np.array_equal(faces, uv_faces):
            raise ValueError(f"UVFaceFusion topology mismatch for subject {subject}")

        # Map UVFaceFusion to the canonical 468-point surface, then put the
        # dense mesh and its mapped control points in the frozen Face Studio frame.
        mapped = np.einsum("ij,ijk->ik", bary, uv_vertices[faces[face_ids]])
        aligned_dense = transform_mesh(uv_vertices, mapped[STABLE], raw_fs[STABLE])
        aligned_mapped = transform_mesh(mapped, mapped[STABLE], raw_fs[STABLE])

        source_patch = trimesh.load(DATA / patch_by_subject[subject]["meshPly"], force="mesh", process=False)
        patch = np.asarray(source_patch.vertices, dtype=np.float64)
        if patch.shape != raw_fs.shape or not np.array_equal(np.asarray(source_patch.faces), fs_faces):
            raise ValueError(f"Frozen 468-point patch topology mismatch for subject {subject}")
        # Interpolate the already selected 468-point displacement onto each
        # dense UVFaceFusion vertex with softened inverse-distance weights.
        displacement = patch - aligned_mapped
        iwd = float(np.linalg.norm(aligned_mapped[133] - aligned_mapped[362]))
        distances, indices = cKDTree(aligned_mapped).query(aligned_dense, k=neighbors, workers=-1)
        epsilon = max(softening_iod * iwd, 1e-8)
        weights = 1.0 / (distances * distances + epsilon * epsilon)
        if weights.ndim == 1:
            weights = weights[:, None]
            indices = indices[:, None]
        weights /= weights.sum(axis=1, keepdims=True)
        lifted = np.sum(displacement[indices] * weights[:, :, None], axis=1)
        corrected = aligned_dense + lifted

        output_path = OUT_DIR / f"subject-{subject}.ply"
        trimesh.Trimesh(vertices=corrected, faces=faces, process=False).export(output_path)
        # Barycentric projection of the original Face Studio anatomical marks
        # onto the deformed dense mesh provides the mesh-derived measurements.
        measured_points = np.einsum("ij,ijk->ik", bary[MEASURE_IDS], corrected[faces[face_ids[MEASURE_IDS]]])
        eye_points = measured_points[[7, 2, 3, 8]]
        eye_center = eye_points.mean(axis=0)
        _, _, vh = np.linalg.svd(eye_points - eye_center, full_matrices=False)
        measurements = {
            "noseWidthOverInnerCanthal": float(np.linalg.norm(measured_points[0] - measured_points[1]) /
                                                max(np.linalg.norm(measured_points[2] - measured_points[3]), 1e-10)),
            "noseLengthOverInnerCanthal": float(np.linalg.norm(measured_points[4] - measured_points[5]) /
                                                 max(np.linalg.norm(measured_points[2] - measured_points[3]), 1e-10)),
            "nasalHeightOverInnerCanthal": float(np.linalg.norm(measured_points[4] - measured_points[6]) /
                                                  max(np.linalg.norm(measured_points[2] - measured_points[3]), 1e-10)),
            "tipProtrusionOverInnerCanthal": float(abs(np.dot(measured_points[5] - eye_center, vh[-1])) /
                                                     max(np.linalg.norm(measured_points[2] - measured_points[3]), 1e-10)),
        }
        # Combine the learned local shape residual with the separately
        # RealDenseFace-CV-selected alar-width predictor. The target ratio is
        # inferred from input mesh measurements, never from the external scan.
        target_width_ratio = float(hybrid_by_subject[subject]["predictedRatio"])
        right, left = measured_points[0].copy(), measured_points[1].copy()
        eye_width = float(np.linalg.norm(measured_points[2] - measured_points[3]))
        desired_width = target_width_ratio * eye_width
        width_scale = desired_width / max(float(np.linalg.norm(right - left)), 1e-10)
        width_center = 0.5 * (right + left)
        new_right = width_center + (right - width_center) * width_scale
        new_left = width_center + (left - width_center) * width_scale
        sigma = max(hybrid_radius * eye_width, 1e-8)
        right_weight = np.exp(-np.sum((corrected - right) ** 2, axis=1) / (2 * sigma * sigma))[:, None]
        left_weight = np.exp(-np.sum((corrected - left) ** 2, axis=1) / (2 * sigma * sigma))[:, None]
        combined = corrected + right_weight * (new_right - right) + left_weight * (new_left - left)
        combined_points = np.einsum("ij,ijk->ik", bary[MEASURE_IDS], combined[faces[face_ids[MEASURE_IDS]]])
        combined_eye_points = combined_points[[7, 2, 3, 8]]
        combined_eye_center = combined_eye_points.mean(axis=0)
        _, _, combined_vh = np.linalg.svd(combined_eye_points - combined_eye_center, full_matrices=False)
        combined_measurements = {
            "noseWidthOverInnerCanthal": float(np.linalg.norm(combined_points[0] - combined_points[1]) /
                                                max(np.linalg.norm(combined_points[2] - combined_points[3]), 1e-10)),
            "noseLengthOverInnerCanthal": float(np.linalg.norm(combined_points[4] - combined_points[5]) /
                                                 max(np.linalg.norm(combined_points[2] - combined_points[3]), 1e-10)),
            "nasalHeightOverInnerCanthal": float(np.linalg.norm(combined_points[4] - combined_points[6]) /
                                                  max(np.linalg.norm(combined_points[2] - combined_points[3]), 1e-10)),
            "tipProtrusionOverInnerCanthal": float(abs(np.dot(combined_points[5] - combined_eye_center, combined_vh[-1])) /
                                                     max(np.linalg.norm(combined_points[2] - combined_points[3]), 1e-10)),
        }
        combined_path = OUT_DIR / f"subject-{subject}-with-ratio-warp.ply"
        trimesh.Trimesh(vertices=combined, faces=faces, process=False).export(combined_path)
        nose_anchor_points = aligned_mapped[NOSE]
        nose_displacement = np.linalg.norm(displacement[NOSE], axis=1)
        result_rows.append({
            "subject": subject,
            "sourcePatchMesh": patch_by_subject[subject]["meshPly"],
            "denseMeshPly": str(output_path.relative_to(DATA)),
            "uvFaceFusionVertices": int(len(uv_vertices)),
            "uvFaceFusionFaces": int(len(faces)),
            "projectionP95CanonicalUnits": float(np.quantile(mapping_distance, 0.95)),
            "controlIwdCm": iwd,
            "controlNoseDisplacementMeanMm": float(nose_displacement.mean() * 10),
            "controlNoseDisplacementMaxMm": float(nose_displacement.max() * 10),
            "ratioMeasurements": measurements,
            "combinedDenseMeshPly": str(combined_path.relative_to(DATA)),
            "componentRatioTarget": target_width_ratio,
            "combinedRatioMeasurements": combined_measurements,
            "ratioWarpSigmaEyeWidth": hybrid_radius,
            "lifting": {"method": f"{neighbors}-nearest canonical control vertices, softened inverse-distance-squared interpolation",
                        "softeningIod": softening_iod, "trainingOrSelectionOn3dmdLab": False},
        })

    result = {
        "method": "Frozen RealDenseFace local nasal residual lifted onto full-resolution UVFaceFusion meshes",
        "trainingDataset": "RealDenseFace-Ava256 two-view training split",
        "externalDataset": "iBUG 3dMDLab real, same two photographs per subject as UVFaceFusion",
        "externalSubjects": len(result_rows),
        "hyperparametersInheritedFromFrozenPatch": json.loads(PATCH_DATA.read_text())["selectedLocalNasalPatch"],
        "ratioWarpSource": {"source": HYBRID_DATA.name, "selection": json.loads(HYBRID_DATA.read_text())["selected"],
                            "selectedOnExternalScans": False},
        "liftingSelection": {"source": CALIBRATION_DATA.name, "parameters": selected_lift,
                             "selectedOnExternalScans": False},
        "rows": result_rows,
        "limitations": [
            "Four independent external subjects only.",
            "The patch correction remains trained on 468-point RealDenseFace outputs; dense lifting uses spatial interpolation.",
            "No scan data was used for the lift or parameter selection.",
        ],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"externalSubjects": len(result_rows), "outputs": [r["denseMeshPly"] for r in result_rows],
                      "meanNoseControlDisplacementMm": float(np.mean([r["controlNoseDisplacementMeanMm"] for r in result_rows])),
                      "result": str(OUT_JSON)}, indent=2))


if __name__ == "__main__":
    main()
