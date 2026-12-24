"""Keep UVFaceFusion geometry and apply only the frozen scan-trained ratio warp."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_realdenseface_anchor_corrected_shape import ratio
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape
from score_realdenseface_dense_uv_correction import measurements, write_ply
from score_3dmdlab_face_studio_surface import apply_ratio_to_mesh
from experiment_surface_mesh_uv_ratio_hybrid import mesh_quality

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
UV_RATIO_MODEL = DATA / "two-view-uvbase-component-ratio-hybrid.json"
FS_INPUTS = DATA / "3dmdlab-face-studio-meshes.json"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "3dmdlab-real-all" / "subjects"
OUT = DATA / "3dmdlab-uv-only-surface-ratio-warp.json"
MESH_DIR = DATA / "3dmdlab-uv-only-surface-ratio-warp-meshes"


def main() -> None:
    transfer = json.loads(UV_RATIO_MODEL.read_text(encoding="utf-8"))
    inputs = json.loads(FS_INPUTS.read_text(encoding="utf-8"))
    ratio_by_subject = {int(row["subject"]): row for row in transfer["externalRows"]}
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    fs_template, fs_faces = canonical_fs()
    face_ids, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)

    MESH_DIR.mkdir(exist_ok=True)
    rows = []
    for row in inputs["rows"]:
        subject = int(row["subject"])
        ratio_row = ratio_by_subject[subject]
        source = np.asarray(row["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
        uv_surface = dense_shape(subject, UV_ROOT, face_ids, bary, source, uv_faces)
        target_ratio = float(ratio_row["predictedRatio"])
        corrected = apply_ratio_to_mesh(uv_surface, target_ratio)
        mesh_path = MESH_DIR / f"subject-{subject:02d}.ply"
        write_ply(mesh_path, corrected, fs_faces)
        realized = ratio(corrected)
        if abs(realized - target_ratio) > 1e-6:
            raise ValueError(f"Ratio warp did not realize the frozen prediction for subject {subject}")
        rows.append({
            "subject": subject,
            "inputSha256": row["inputSha256"],
            "base": "UVFaceFusion mapped to Face Studio 468-point topology",
            "frozenRatioPrediction": target_ratio,
            "basePositionsCm": uv_surface.reshape(-1).tolist(),
            "ratio": realized,
            "measurements": measurements(corrected),
            "meshQuality": mesh_quality(uv_surface, corrected, fs_faces),
            "positionsCm": corrected.reshape(-1).tolist(),
            "meshPly": str(mesh_path.relative_to(DATA)),
        })

    result = {
        "method": "UVFaceFusion-mapped surface plus local alar warp to the frozen RealDenseFace ratio estimate",
        "externalSubjects": len(rows),
        "trainingData": "RealDenseFace-Ava256 two-view training split only; ratio estimate is from the frozen component model",
        "warpSigmaEyeWidth": float(transfer["selected"]["sigmaEyeWidth"]),
        "no3dMDLabScanAdaptation": True,
        "selectionNote": "The ratio predictor and warp radius were selected on RealDenseFace training folds. This experiment changes the base surface to UVFaceFusion only; 3dMDLab scans are used exclusively by the fixed scorer.",
        "mappingDistanceCanonicalUnits": {"mean": float(np.mean(mapping_distance)),
                                           "p95": float(np.quantile(mapping_distance, .95))},
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(rows),
                      "ratios": [r["ratio"] for r in rows],
                      "meshes": [r["meshPly"] for r in rows]}, indent=2))


if __name__ == "__main__":
    main()
