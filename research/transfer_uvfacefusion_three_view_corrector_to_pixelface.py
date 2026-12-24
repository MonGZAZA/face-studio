"""Transfer the frozen RealDenseFace three-view UV corrector to Pixel-Face.

Prediction reads only the three frozen RGB views and their UVFaceFusion
point-map sidecar. The registered scan is not read here; it is used only by
the independent Pixel-Face scorer.
"""
from __future__ import annotations

import hashlib
import json
import argparse
from pathlib import Path

import numpy as np

import experiment_uvfacefusion_three_view_vertex_corrector as exp
import experiment_three_view_local_region_residual as local_exp
from benchmark_uv_surface_projection import project_template
from dense_ply_io import TriangleMesh, read_ply, write_ply
from score_realdenseface_dense_surface_shape_cues import dense_shape

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
CAPTURE = DATA / "pixelface-public"
MODEL_PATH = DATA / "uvfacefusion-3-view-vertex-corrector-0-1-2.json"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "pixelface-public-all" / "subjects"
OUT = CAPTURE / "uvfacefusion-three-view-0-1-2-corrector-transfer.json"
MESH_DIR = CAPTURE / "uvfacefusion-three-view-0-1-2-corrector-meshes"
LOCAL_REPORT = DATA / "uvfacefusion-three-view-local-region-residual.json"
LOCAL_OUT = CAPTURE / "uvfacefusion-three-view-local-region-transfer.json"
LOCAL_MESH_DIR = CAPTURE / "uvfacefusion-three-view-local-region-meshes"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--mesh-dir", type=Path, default=MESH_DIR)
    args = parser.parse_args()
    model_path = args.model if args.model.is_absolute() else ROOT / args.model
    out_path = args.output if args.output.is_absolute() else ROOT / args.output
    mesh_dir = args.mesh_dir if args.mesh_dir.is_absolute() else ROOT / args.mesh_dir
    manifest = json.loads((CAPTURE / "input-manifest.json").read_text(encoding="utf-8"))
    expected = [item["sha256"] for item in manifest["rows"][0]["photos"]]
    capture = json.loads((CAPTURE / "facestudio-meshes.json").read_text(encoding="utf-8"))
    if capture["inputsSha256"] != expected:
        raise ValueError("Face Studio outputs do not match the frozen Pixel-Face photos")
    model_data = json.loads(model_path.read_text(encoding="utf-8"))
    if model_data["trainingSubjects"] != 232 or model_data["views"] != [0, 1, 2]:
        raise ValueError("Unexpected frozen three-view model provenance")
    model = {key: (np.asarray(value, dtype=np.float64) if isinstance(value, list) else value)
             for key, value in model_data["model"].items()}
    local_data = json.loads(LOCAL_REPORT.read_text(encoding="utf-8"))
    region_config = local_data["finalRegionConfig"]
    if local_data["baseModel"] != str(model_path.relative_to(ROOT)):
        raise ValueError("Localized correction was selected for a different frozen base model")
    exp.VIEWS = (0, 1, 2)
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    fs_template, fs_faces = exp.canonical_fs()
    face_ids, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    uv_mesh, uv_mesh_faces = read_ply(UV_ROOT / "0" / "result.ply")
    if not np.array_equal(uv_faces, uv_mesh_faces):
        raise ValueError("Pixel-Face UVFaceFusion output topology differs from canonical mesh")
    mesh_dir.mkdir(parents=True, exist_ok=True)
    LOCAL_MESH_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    local_rows = []
    for output in capture["outputs"]:
        source = np.asarray(output["positionsCm"], dtype=np.float64).reshape(468, 3)
        row = {"subject": 0, "positionsCm": source.reshape(-1).tolist()}
        proposal, support = exp.load_cues(row, face_ids, bary, uv_faces,
                                           np.load(DATA / "UVFaceFusion" / "assets" /
                                                   "canonical_mesh_flame_uvs.npy", allow_pickle=False),
                                           split="pixelface")
        features, _, iod = exp.make_features(source, proposal, support)
        raw = source + exp.predict(model, features[None])[0] * iod
        raw = source + (raw - source) * model["vertexGain"][None, :, None]
        localized_raw = local_exp.localize(source, raw[0], float(region_config["alphaNose"]),
                                           float(region_config["alphaMouth"]),
                                           float(region_config["sigmaIod"]))
        local_scale, local_quality = exp.topology_safe_scale(source, localized_raw, fs_faces)
        localized = source + local_scale * (localized_raw - source)
        smoothing = model["meshSmoothing"]
        raw = source + exp.smooth_displacement(raw[0] - source, fs_faces,
                                                float(smoothing["strength"]),
                                                int(smoothing["steps"]))
        scale, quality = exp.topology_safe_scale(source, raw, fs_faces)
        guarded = source + scale * (raw - source)
        # Apply the frozen training-selected local alar warp, using the
        # same-input Pixel-Face UVFaceFusion mesh as its ratio cue.
        uv_aligned = dense_shape(0, UV_ROOT, face_ids, bary, source, uv_faces)
        beta = float(model_data["trainingOofLocalRatioWarpSelection"]["selectedBeta"])
        sigma = float(model_data["trainingOofLocalRatioWarpSelection"]["selectedSigmaIod"])
        warped = exp.local_alar_ratio_warp(guarded, exp.alar_ratio(uv_aligned), beta, sigma)
        warp_scale, warp_quality = exp.topology_safe_scale(source, warped, fs_faces)
        warped = source + warp_scale * (warped - source)
        for method, mesh, guard_scale, mesh_quality in (
                ("ThreeViewCorrector", guarded, scale, quality),
                ("ThreeViewCorrectorPlusUVRatio", warped, warp_scale, warp_quality)):
            path = mesh_dir / f"{output['name'].lower().replace(' ', '-')}-{method.lower()}.ply"
            write_ply(path, TriangleMesh(mesh, fs_faces))
            rows.append({"inputVariant": output["name"], "name": method,
                         "positionsCm": mesh.reshape(-1).tolist(),
                         "mesh": str(path.relative_to(DATA)),
                         "topologyScale": float(guard_scale),
                         "topologyQuality": mesh_quality,
                         "validViewFraction": float(np.mean(support >= .5)),
                         "validViewsPerVertex": (support >= .5).sum(axis=0).astype(int).tolist()})
        local_path = LOCAL_MESH_DIR / f"{output['name'].lower().replace(' ', '-')}-localized-nose-mouth.ply"
        write_ply(local_path, TriangleMesh(localized, fs_faces))
        local_rows.append({"inputVariant": output["name"], "name": "ThreeViewLocalizedNoseMouth",
                           "positionsCm": localized.reshape(-1).tolist(),
                           "mesh": str(local_path.relative_to(DATA)),
                           "topologyScale": float(local_scale), "topologyQuality": local_quality,
                           "validViewFraction": float(np.mean(support >= .5)),
                           "regionConfig": region_config})
    uv_file = UV_ROOT / "0" / "result.ply"
    report = {
        "dataset": "Pixel-Face public sample; one subject; three synchronized RGB views",
        "subjects": 1, "views": 3, "scanUsedDuringInference": False,
        "sameFrozenPhotoHashesAsBaseline": expected,
        "training": {"dataset": "RealDenseFace registered scan training split",
                     "subjects": 232, "nestedSubjectHeldOutSelection": True,
                     "checkpoint": str(model_path.relative_to(ROOT)),
                     "checkpointSha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                     "selectedAlpha": model_data["model"]["alpha"],
                     "ratioWarpBeta": model_data["trainingOofLocalRatioWarpSelection"]["selectedBeta"],
                     "ratioWarpSigmaIod": model_data["trainingOofLocalRatioWarpSelection"]["selectedSigmaIod"]},
        "uvInputSha256": hashlib.sha256(uv_file.read_bytes()).hexdigest(),
        "canonicalMappingDistanceCm": {"mean": float(mapping_distance.mean()),
                                       "p95": float(np.quantile(mapping_distance, .95))},
        "rows": rows,
        "limitations": ["Single scanned subject; this is an external transfer diagnostic, not population evidence.",
                        "RealDenseFace training used five capture images and selected three views 0/2/4; Pixel-Face supplies three views 0/1/2.",
                        "The ratio warp uses the same-input three-view UVFaceFusion ratio, while training selected the warp using five-view UVFaceFusion ratios.",
                        "Pixel-Face is a controlled three-view rig and does not represent ordinary phone capture."]}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    local_report = {**report, "methodName": "localized nose/mouth residual",
                    "training": {**report["training"], "regionConfig": region_config,
                                 "regionSelectionReport": str(LOCAL_REPORT.relative_to(ROOT))},
                    "rows": local_rows,
                    "limitations": report["limitations"] + [
                        "The localized nose/mouth support was selected on RealDenseFace training folds only."]}
    LOCAL_OUT.write_text(json.dumps(local_report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out_path), "rows": len(rows),
                      "localOutput": str(LOCAL_OUT),
                      "validViewFraction": rows[0]["validViewFraction"],
                      "topologyScaleMin": min(row["topologyScale"] for row in rows),
                      "localTopologyScaleMin": min(row["topologyScale"] for row in local_rows)}, indent=2))


if __name__ == "__main__":
    main()
