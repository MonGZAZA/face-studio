"""Score mesh-derived nasal dimensions and ratios against registered scan targets."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_realdenseface_anchor_corrected_shape import corrected_target
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape
from score_realdenseface_dense_uv_correction import measurements
from score_realdenseface_shape_correction_surface import similarity_transform

DATA = Path("research-data")
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
NATIVE = DATA / "uvfacefusion-native-mesh-correction-results.json"
LOCAL = DATA / "uvfacefusion-local-alar-refinement-results.json"
OUT = DATA / "realdenseface-mesh-measurement-ratio-study.json"
DIMENSIONS = {"alarWidthMm": "alarWidthCm", "noseLengthMm": "noseLengthCm",
              "nasalHeightMm": "nasalHeightCm", "tipToBridgeProjectionMm": None}
RATIOS = ("noseWidthOverInnerCanthal", "noseLengthOverInnerCanthal",
          "nasalHeightOverInnerCanthal", "noseDepthOverInnerCanthal",
          "tipToBridgeProjectionOverInnerCanthal")


def read_ascii_vertices(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="ascii").splitlines()
    if lines[0] != "ply" or lines[1] != "format ascii 1.0":
        raise ValueError(f"Expected ASCII PLY: {path}")
    count = int(next(line for line in lines if line.startswith("element vertex ")).split()[-1])
    start = lines.index("end_header") + 1
    return np.asarray([[float(x) for x in line.split()[:3]] for line in lines[start:start + count]])


def bootstrap_delta(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = candidate - baseline
    rng = np.random.default_rng(seed)
    draws = delta[rng.integers(0, len(delta), size=(50_000, len(delta)))].mean(axis=1)
    return {"candidateMinusBaselinePp": float(delta.mean()),
            "subjectBootstrapCi95Pp": [float(x) for x in np.quantile(draws, [.025, .975])],
            "subjectsImproved": int((delta < 0).sum()), "subjectsWorse": int((delta > 0).sum())}


def main() -> None:
    target_data = json.loads(TARGETS.read_text(encoding="utf-8"))["datasets"]["validation"]["rows"]
    native_rows = {int(row["subject"]): row for row in json.loads(NATIVE.read_text(encoding="utf-8"))["validationRows"]}
    local_rows = {int(row["subject"]): row for row in json.loads(LOCAL.read_text(encoding="utf-8"))["validationRows"]}
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    fs_template, _ = canonical_fs()
    face_ids, bary, _ = project_template(fs_template, uv_template, uv_faces)
    uv_root = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-validation-all" / "subjects"
    subjects = []
    for row in target_data:
        sid = int(row["subject"])
        native = native_rows[sid]
        local = local_rows[sid]
        native_points = read_ascii_vertices(DATA / native["meshPly"])
        local_points = read_ascii_vertices(DATA / local["meshPly"])
        fs_points = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
        uv_points = dense_shape(sid, uv_root, face_ids, bary, fs_points, uv_faces)
        target_points = corrected_target(row)
        points = {"FaceStudio": fs_points, "UVFaceFusion": uv_points,
                  "nativeScanCorrection": native_points, "localAlarCorrection": local_points}
        anchor_ids = np.asarray([129, 358, 133, 362], dtype=np.int64)
        reference_anchors = np.asarray(row["referencePointsWorld"], dtype=np.float64)
        source_mm = fs_points * 10.
        target_rotation, target_scale, target_translation = similarity_transform(source_mm[anchor_ids], reference_anchors)
        target_world = target_scale * (target_points * 10.) @ target_rotation + target_translation
        target = measurements(target_world / 10.)
        direct_scan_width_ratio = float(row["referenceRatio"])
        ref_ratio = {RATIOS[0]: direct_scan_width_ratio,
                     **{name: float(target[name]) for name in RATIOS[1:-1]}}
        face_plane_ids = np.asarray([33, 133, 362, 263], dtype=np.int64)
        eye_plane = target_world[face_plane_ids]
        _, _, vt = np.linalg.svd(eye_plane - eye_plane.mean(axis=0), full_matrices=False)
        face_normal = vt[-1]
        if np.dot(face_normal, target_world[4] - target_world[168]) < 0:
            face_normal = -face_normal
        target_projection = float(np.dot(target_world[4] - target_world[168], face_normal))
        target_eye_width = float(np.linalg.norm(target_world[133] - target_world[362]))
        ref_ratio[RATIOS[-1]] = target_projection / target_eye_width
        errors, measured, dimension_mae = {}, {}, {}
        for method, mesh in points.items():
            measured[method] = measurements(mesh)
            pred_rotation, pred_scale, pred_translation = similarity_transform(mesh[anchor_ids] * 10., reference_anchors)
            pred_world = pred_scale * (mesh * 10.) @ pred_rotation + pred_translation
            aligned_measurement = measurements(pred_world / 10.)
            projection = float(np.dot(pred_world[4] - pred_world[168], face_normal))
            eye_width = float(np.linalg.norm(pred_world[133] - pred_world[362]))
            measured[method]["tipToBridgeProjectionMm"] = projection
            measured[method]["tipToBridgeProjectionOverInnerCanthal"] = projection / eye_width
            errors[method] = {name: abs(measured[method][name] / ref_ratio[name] - 1) * 100 for name in RATIOS}
            dimension_mae[method] = {label: (abs(aligned_measurement[name] - target[name]) * 10 if name is not None
                                             else abs(projection - target_projection))
                                     for label, name in DIMENSIONS.items()}
        subjects.append({"subject": sid, "ratioReferences": ref_ratio, "measurementsFromMeshCm": measured,
                         "ratioApePercent": errors, "dimensionMaeMm": dimension_mae,
                         "nativeCorrectedMesh": native["meshPly"], "localAlarMesh": local["meshPly"]})
    summary = {"subjects": len(subjects), "ratioMapePercent": {}, "dimensionMaeMm": {},
               "pairedRatioComparisons": {}, "pairedDimensionComparisons": {}, "rows": subjects,
               "protocol": {
                   "widthRatioReference": "direct registered-scan alar width divided by inner-canthal distance",
                   "lengthHeightDepthRatioReference": "corresponding ratios measured on the scan-mapped 468-point target after the frozen scan-anchor coordinate correction",
                   "depthDefinition": "absolute z-coordinate difference between nose tip-lower vertex 4 and bridge-top vertex 168, divided by inner-canthal distance",
                   "tipProjectionDefinition": "signed projection of tip-lower vertex 4 minus bridge-top vertex 168 onto the normal of the plane through eye-corner landmarks 33, 133, 362, and 263; plane normal is oriented toward the scan-target nose and the result is divided by inner-canthal distance",
                   "units": "measurements are centimeters; dimension MAE is millimeters; ratio MAPE is percent",
                   "alignment": "No scan surface ICP. UVFaceFusion mapping uses the fixed seven non-nasal anchors. Candidate positions are scored in the common Face Studio topology."}}
    for method in ("FaceStudio", "UVFaceFusion", "nativeScanCorrection", "localAlarCorrection"):
        summary["ratioMapePercent"][method] = {name: float(np.mean([r["ratioApePercent"][method][name] for r in subjects])) for name in RATIOS}
        summary["dimensionMaeMm"][method] = {name: float(np.mean([r["dimensionMaeMm"][method][name] for r in subjects])) for name in DIMENSIONS}
    for method in ("nativeScanCorrection", "localAlarCorrection"):
        summary["pairedRatioComparisons"][method] = {
            name: bootstrap_delta(np.asarray([r["ratioApePercent"][method][name] for r in subjects]),
                                  np.asarray([r["ratioApePercent"]["UVFaceFusion"][name] for r in subjects]),
                                  20261230 + i)
            for i, name in enumerate(RATIOS)}
        summary["pairedDimensionComparisons"][method] = {
            name: bootstrap_delta(np.asarray([r["dimensionMaeMm"][method][name] for r in subjects]),
                                  np.asarray([r["dimensionMaeMm"]["UVFaceFusion"][name] for r in subjects]),
                                  20261240 + i)
            for i, name in enumerate(DIMENSIONS)}
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"subjects": summary["subjects"], "ratioMapePercent": summary["ratioMapePercent"],
                      "dimensionMaeMm": summary["dimensionMaeMm"],
                      "pairedRatioComparisons": summary["pairedRatioComparisons"],
                      "pairedDimensionComparisons": summary["pairedDimensionComparisons"]}, indent=2))


if __name__ == "__main__":
    main()
