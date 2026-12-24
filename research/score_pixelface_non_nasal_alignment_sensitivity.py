"""Re-score Pixel-Face nose crops with eye/chin alignment, excluding alar anchors."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
CAPTURE = DATA / "pixelface-public"
RUNS = DATA / "dense-benchmark"
sys.path.insert(0, str(ROOT / "research"))
from benchmark_uv_surface_projection import canonical_fs, project_template
from dense_ply_io import read_ply
from score_cross_dataset_ratios import uv_assets
from score_dense_benchmark import barycentric, subdivide
from score_pixelface_armse_style_sample import metrics, sample_surface, SEED
from score_realdenseface_shape_correction_surface import similarity_transform

OUT = CAPTURE / "non-nasal-alignment-sensitivity.json"
FS_POINTS = np.asarray([133, 362, 152, 4], dtype=np.int64)
SCAN_POINTS = np.asarray([55, 58, 16], dtype=np.int64)


def main() -> None:
    manifest = json.loads((CAPTURE / "input-manifest.json").read_text(encoding="utf-8"))
    expected = [p["sha256"] for p in manifest["rows"][0]["photos"]]
    scan_raw = loadmat(CAPTURE / "sample/mesh/fusion/gt.mat")["new_kpt_gt_obj"][0, 0]
    scan = np.asarray(scan_raw["v"], dtype=np.float64)
    scan_faces = np.asarray(scan_raw["f"], dtype=np.int64) - 1
    kpts = scan[np.asarray(scan_raw["kpt_ind"], dtype=np.int64).ravel() - 1]
    target = kpts[SCAN_POINTS]
    tip = kpts[46]
    iwd = float(np.linalg.norm(target[0] - target[1]))
    fs_template, _ = canonical_fs()
    uv_template, uv_faces, uv_coords, _, _, _ = uv_assets(DATA)
    fs_to_uv_face, fs_to_uv_bary, projection_distance = project_template(fs_template, uv_template, uv_faces)

    def transfer_point(mesh: np.ndarray, faces: np.ndarray, index: int,
                       vertex_uvs: np.ndarray | None = None) -> np.ndarray:
        if vertex_uvs is None:
            face_id = int(fs_to_uv_face[index])
            weights = fs_to_uv_bary[index]
            return weights @ mesh[faces[face_id]]
        uv = fs_to_uv_bary[index] @ uv_coords[uv_faces[int(fs_to_uv_face[index])]]
        found, weights = barycentric(uv, vertex_uvs[faces])
        if not len(found):
            raise ValueError(f"Face Studio vertex {index} UV missed the target template")
        points = np.einsum("ij,ijk->ik", weights, mesh[faces[found]])
        # Prefer the outward frontal surface when a UV seam creates duplicate hits.
        choice = int(np.argmax(np.einsum("ij,ij->i", weights, vertex_uvs[faces[found]][:, :, 1])))
        return points[choice]

    # Recreate VGGTFace's exact subdivided and mouth-boundary-filtered UV layout.
    vgg_assets = DATA / "vggtface/assets"
    vgg_template, vgg_base_faces = read_ply(vgg_assets / "flame_template.ply")
    vgg_uv = np.load(vgg_assets / "flame_template_uvs.npy", allow_pickle=False)
    vgg_template, vgg_base_faces, vgg_uv = subdivide(vgg_template, vgg_base_faces, vgg_uv)
    with (vgg_assets / "boundary_indices.pkl").open("rb") as f:
        removed = pickle.load(f)["mouth_indices_refine"]
    retain = np.ones(len(vgg_template), dtype=bool)
    retain[removed] = False
    kept = retain[vgg_base_faces].all(axis=1)
    remap = np.cumsum(retain) - 1
    vgg_faces = remap[vgg_base_faces[kept]]
    vgg_template, vgg_uv = vgg_template[retain], vgg_uv[retain]

    face_data = json.loads((CAPTURE / "facestudio-meshes.json").read_text(encoding="utf-8"))
    if face_data["inputsSha256"] != expected:
        raise ValueError("Face Studio input images do not match the frozen manifest")
    items: list[tuple[str, np.ndarray, np.ndarray, str]] = []
    for row in face_data["outputs"]:
        items.append((row["name"], np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3),
                      np.asarray(row["triangles"], dtype=np.int64).reshape(-1, 3), "fs"))

    for name, run_name, template, faces, uv_array in (
            ("UVFaceFusion", "uvfacefusion", uv_template, uv_faces, uv_coords),
            ("VGGTFace", "vggtface", vgg_template, vgg_faces, vgg_uv)):
        mesh_path = RUNS / run_name / "pixelface-public-all/subjects/0/result.ply"
        mesh, mesh_faces = read_ply(mesh_path)
        if not np.array_equal(mesh_faces, faces):
            raise ValueError(f"{name} topology differs from its expected template")
        items.append((name, mesh, mesh_faces, run_name))

    transfer_sources = (
        ("realdenseface-corrector-transfer.json", "RealDenseFace"),
        ("surface-aware-corrector-transfer.json", "Surface-aware"),
        ("3dwf-realdense-composition-transfer.json", "3DWF composition"),
    )
    for filename, prefix in transfer_sources:
        path = CAPTURE / filename
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        photo_hashes = data.get("sameFrozenPhotoHashesAsBaseline", data.get("inputPhotoSha256"))
        if photo_hashes != expected or data.get("scanUsedDuringInference") is not False:
            raise ValueError(f"{filename} does not attest to the frozen scan-free inputs")
        for row in data["rows"]:
            items.append((f"{prefix}: {row.get('inputVariant', row.get('name'))} / {row['name']}",
                          np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3),
                          np.asarray(face_data["outputs"][0]["triangles"], dtype=np.int64).reshape(-1, 3), "fs"))

    scan_samples = sample_surface(scan, scan_faces, SEED)
    results = {}
    for idx, (name, mesh, faces, kind) in enumerate(items):
        if kind == "fs":
            source = mesh[FS_POINTS[:3]]
            predicted_tip = mesh[FS_POINTS[3]]
        elif kind == "uvfacefusion":
            source = np.asarray([transfer_point(mesh, faces, int(i)) for i in FS_POINTS[:3]])
            predicted_tip = transfer_point(mesh, faces, int(FS_POINTS[3]))
        else:
            source = np.asarray([transfer_point(mesh, faces, int(i), vgg_uv) for i in FS_POINTS[:3]])
            predicted_tip = transfer_point(mesh, faces, int(FS_POINTS[3]), vgg_uv)
        rotation, scale, translation = similarity_transform(source, target)
        aligned = scale * mesh @ rotation + translation
        tip_aligned = scale * predicted_tip @ rotation + translation
        predicted = sample_surface(aligned, faces, SEED + 100 + idx)
        crops = {str(radius): metrics(predicted, scan_samples, aligned, faces, scan, scan_faces,
                                      tip, radius, iwd) for radius in (0.6, 0.8, 1.0)}
        results[name] = {"noseTipErrorIwd": float(np.linalg.norm(tip_aligned - tip) / iwd),
                         "cropRadiiIwd": crops}
    report = {"dataset": "Pixel-Face public example; one subject, three synchronized RGB views and registered structured-light scan",
              "subjects": 1, "inputPhotoSha256": expected,
              "alignment": "one global similarity transform from Face Studio canonical inner canthi 133/362 and chin 152 to scan landmarks 55/58/16; no alar landmarks and no ICP",
              "noseTip": "Face Studio index 4 transferred to dense templates by UV correspondence; scan landmark 46",
              "scanUsedDuringInference": False,
              "mapping": {"FaceStudio468PointsToUVSurfaceMeanCm": float(projection_distance.mean()),
                          "FaceStudio468PointsToUVSurfaceP95Cm": float(np.quantile(projection_distance, .95))},
              "methods": results,
              "limitations": ["Single-subject exploratory sensitivity analysis, not an official Pixel-Face benchmark score.",
                              "The three non-nasal anchors are manually checked semantic points, but their annotation error still affects every surface metric.",
                              "The scan crop is centered on the released nose-tip landmark; surface integration uses the project's sampled ARMSE-style metric.",
                              "This three-view studio rig does not represent ordinary five-photo phone capture."]}
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {"output": str(OUT), "alignment": report["alignment"],
               "mappingP95Cm": report["mapping"]["FaceStudio468PointsToUVSurfaceP95Cm"],
               "methods": {k: {"noseTipErrorIwd": v["noseTipErrorIwd"],
                              "noseSurface": {r: v["cropRadiiIwd"][r]["symmetricArmseStyleIwd"]
                                              for r in ("0.6", "0.8", "1.0")}}
                           for k, v in results.items()}}
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
