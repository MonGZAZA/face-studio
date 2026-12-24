"""Transfer the frozen RealDenseFace nasal mesh corrector to Pixel-Face."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from experiment_local_nasal_dense_corrector_ast import local_weights
from experiment_scan_calibrated_nose_length_ast import apply_tip_edit, lengths
from score_realdenseface_anchor_corrected_shape import corrected_target
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape, fit_model, predict
from score_realdenseface_dense_uv_correction import measurements, write_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
LOCAL = DATA / "dense-benchmark/local-nasal-dense-corrector-ast-transfer.json"
LENGTH = DATA / "dense-benchmark/scan-calibrated-nose-length-ast-transfer.json"
CAPTURE = DATA / "pixelface-public"
UV_ROOT = DATA / "dense-benchmark/uvfacefusion/pixelface-public-all/subjects"
OUT = CAPTURE / "realdenseface-corrector-transfer.json"
MESH_DIR = CAPTURE / "realdenseface-corrector-meshes"


def main() -> None:
    capture = json.loads((CAPTURE / "facestudio-meshes.json").read_text(encoding="utf-8"))
    manifest = json.loads((CAPTURE / "input-manifest.json").read_text(encoding="utf-8"))
    expected = [p["sha256"] for p in manifest["rows"][0]["photos"]]
    if capture["inputsSha256"] != expected:
        raise ValueError("Face Studio and frozen Pixel-Face input hashes differ")
    uv_path = UV_ROOT / "0" / "result.ply"
    uv, uv_faces = read_ply(uv_path)

    targets = json.loads(TARGETS.read_text(encoding="utf-8"))
    train = targets["datasets"]["train"]["rows"]
    fs_template, fs_faces = canonical_fs()
    uv_template, uv_template_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    if not np.array_equal(uv_faces, uv_template_faces):
        raise ValueError("Pixel-Face UVFaceFusion topology differs from canonical template")
    face_ids, bary, map_distance = project_template(fs_template, uv_template, uv_template_faces)
    train_fs = np.asarray([r["positionsCm"] for r in train], dtype=np.float64)
    train_truth = np.asarray([corrected_target(r).reshape(-1) for r in train], dtype=np.float64)
    train_uv_root = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-train-all/subjects"
    train_uv = np.asarray([
        dense_shape(int(r["subject"]), train_uv_root, face_ids, bary,
                    np.asarray(r["positionsCm"], dtype=np.float64).reshape(468, 3), uv_template_faces)
        for r in train
    ])
    local_config = json.loads(LOCAL.read_text(encoding="utf-8"))
    cfg = local_config["baseCorrector"]
    model = fit_model(train_fs, train_truth, train_uv, cfg["mode"], float(cfg["ridge"]), rank=50)
    length_config = json.loads(LENGTH.read_text(encoding="utf-8"))
    length_cal = length_config["calibration"]
    tip_cfg = length_config["selection"]["selected"]
    alpha, sigma = float(tip_cfg["alpha"]), float(tip_cfg["sigmaIwd"])

    MESH_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for output in capture["outputs"]:
        fs = np.asarray(output["positionsCm"], dtype=np.float64).reshape(468, 3)
        mapped_uv = dense_shape(0, UV_ROOT, face_ids, bary, fs, uv_template_faces)
        proposal = predict(model, fs.reshape(1, -1), mapped_uv.reshape(1, 468, 3))[0].reshape(468, 3)
        weight = (float(local_config["selectedBlend"]["alpha"]) *
                  local_weights(mapped_uv, float(local_config["selectedBlend"]["sigmaIwd"])))[:, None]
        local = mapped_uv + weight * (proposal - mapped_uv)
        target_length = float(length_cal["finalSlope"]) * float(lengths(mapped_uv[None])[0]) + float(length_cal["finalInterceptCm"])
        composed = apply_tip_edit(local, target_length, alpha, sigma)
        for name, mesh in (("LocalNasalDenseCorrector", local), ("ComposedNasalCorrection", composed)):
            path = MESH_DIR / f"{output['name'].lower().replace(' ', '-')}-{name.lower()}.ply"
            write_ply(path, mesh, fs_faces)
            rows.append({"inputVariant": output["name"], "name": name,
                         "positionsCm": mesh.reshape(-1).tolist(),
                         "meshDerivedMeasurementsCm": measurements(mesh.reshape(-1)),
                         "mesh": str(path.relative_to(DATA))})
    result = {
        "dataset": "Pixel-Face public example; single subject; three synchronized RGB views",
        "subjects": 1, "views": 3, "scanUsedDuringInference": False,
        "sameFrozenPhotoHashesAsBaseline": expected,
        "training": {"dataset": "RealDenseFace-Ava256 registered scan training split",
                     "subjects": len(train), "correctorMode": cfg["mode"], "ridge": cfg["ridge"],
                     "nasalBlend": local_config["selectedBlend"], "tipLengthCalibration": length_cal,
                     "tipGate": {"alpha": alpha, "sigmaIwd": sigma}},
        "mapping": {"source": "UVFaceFusion canonical surface to Face Studio 468-point topology",
                    "canonicalProjectionDistanceMean": float(map_distance.mean()),
                    "canonicalProjectionDistanceP95": float(np.quantile(map_distance, .95))},
        "uvInputSha256": hashlib.sha256(uv_path.read_bytes()).hexdigest(),
        "rows": rows,
        "limitations": ["One real scanned subject only; no population-level transfer claim.",
                        "The corrector was trained from five-view RealDenseFace captures and evaluated on a three-view Pixel-Face rig.",
                        "Both input methods use the same three images; the external scan is used only by the separate scoring process.",
                        "The shared later scan alignment uses nasal anchors, so report the existing alar-conditioned ARMSE-style limitations."]}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "trainSubjects": len(train), "variants": len(rows),
                      "uvInputSha256": result["uvInputSha256"], "meshes": [r["mesh"] for r in rows]}, indent=2))


if __name__ == "__main__":
    main()
