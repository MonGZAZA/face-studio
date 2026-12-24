"""Evaluate frozen 3DWF ratio-guided UVFaceFusion warp on RealDenseFace scans."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
CAPTURE = DATA / "realdenseface-av256-validation"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-validation-all" / "subjects"
MESH_OUT = DATA / "3dwf-ratio-native-uvfacefusion-realdenseface-meshes"
OUT = DATA / "3dwf-ratio-native-uvfacefusion-realdenseface-transfer.json"
sys.path.insert(0, str(ROOT / "research"))

from evaluate_3dwf_nested_sensor_shape_correction import (  # noqa: E402
    ARCHIVE, FACE_TOPOLOGY, MESH_FILE, fold_for,
)
from evaluate_3dwf_input_mesh_only_shape_conditioned_correction import (  # noqa: E402
    prepare_photo_only,
)
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402
from transfer_3dwf_input_mesh_only_to_3dmdlab import candidate_from_fold  # noqa: E402
from experiment_native_uvfacefusion_ratio_warp_3dmdlab import local_width_warp  # noqa: E402
from experiment_surface_mesh_uv_ratio_hybrid import mesh_quality  # noqa: E402
from dense_ply_io import read_ply, write_ply, TriangleMesh  # noqa: E402
from score_dense_benchmark import measure, reference_anchors  # noqa: E402
from evaluate_3dwf_multiobjective_sensor_shape_correction import (  # noqa: E402
    largest_topology_safe_alpha,
)


def compare(name: str, rows: list[dict], baseline_key: str, seed: int) -> dict:
    delta = np.asarray([row["candidateErrorPercent"] - row[baseline_key] for row in rows], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, (100_000, len(delta)), replace=True).mean(axis=1)
    wins = int(np.sum(delta < 0))
    signs = np.asarray([[1 if mask & (1 << index) else -1 for index in range(len(delta))]
                        for mask in range(1 << len(delta))], dtype=np.float64)
    sign_flip_p = float(np.mean(np.abs((signs * delta).mean(axis=1)) >= abs(delta.mean()) - 1e-12))
    return {"baseline": name, "meanCandidateMinusBaselinePercentagePoints": float(delta.mean()),
            "candidateMapePercent": float(np.mean([r["candidateErrorPercent"] for r in rows])),
            "baselineMapePercent": float(np.mean([r[baseline_key] for r in rows])),
            "pairedBootstrapCi95": [float(x) for x in np.quantile(draws, [.025, .975])],
            "subjectsCandidateLower": wins, "subjects": len(rows),
            "twoSidedExactSignFlipP": sign_flip_p}


def main() -> None:
    dense = json.loads(MESH_FILE.read_text(encoding="utf-8"))
    faces = np.asarray(json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    records = {int(row["subject"]): {"vertices": np.asarray(row["positionsCm"], dtype=np.float64).reshape(-1, 3)}
               for row in dense["rows"]}
    clouds, marks = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in records:
            clouds[sid], marks[sid] = parse_cloud(archive, sid), parse_landmarks(archive, sid)
    examples = prepare_photo_only(records, clouds, marks)
    config_data = json.loads((DATA / "3dwf-input-mesh-only-shape-conditioned-correction.json").read_text(encoding="utf-8"))
    selected = [row["selected"] for row in config_data["outerFolds"]]
    fs = json.loads((DATA / "realdenseface-face-studio-meshes.json").read_text(encoding="utf-8"))
    fs_by_subject = {int(row["subject"]): row for row in fs["rows"]}
    replay = {int(row["subject"]): row for row in json.loads((CAPTURE / "face-studio-replay.json").read_text(encoding="utf-8"))["rows"]}
    truth = json.loads((CAPTURE / "reference-ratios.json").read_text(encoding="utf-8"))["subjects"]
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv_tex = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(uv_template, uv_faces, uv_tex)
    sigma = float(json.loads((DATA / "3dmdlab-native-uvfacefusion-ratio-warp.json").read_text(encoding="utf-8"))["sigmaEyeWidth"])
    rows = []
    MESH_OUT.mkdir(exist_ok=True)
    for sid in sorted(fs_by_subject):
        fs_row = fs_by_subject[sid]
        source_vertices = np.asarray(fs_row["positionsCm"], dtype=np.float64).reshape(468, 3)
        if tuple(fs_row["inputSha256"]) != tuple(replay[sid]["sha256"]):
            raise ValueError(f"Face Studio mesh and replay use different images for subject {sid}")
        fold_meshes, fold_quality = [], []
        for outer, config in enumerate(selected):
            train_ids = sorted(s for s in records if fold_for(s) != outer)
            candidate_mesh, quality = candidate_from_fold(source_vertices, config, train_ids, examples, faces)
            fold_meshes.append(candidate_mesh)
            fold_quality.append(quality)
        candidate_fs_mean = np.mean(np.stack(fold_meshes), axis=0)
        ensemble_alpha, ensemble_quality = largest_topology_safe_alpha(
            source_vertices, candidate_fs_mean - source_vertices, 1.0, faces)
        candidate_fs = source_vertices + ensemble_alpha * (candidate_fs_mean - source_vertices)
        candidate_ratio = float(np.linalg.norm(candidate_fs[129] - candidate_fs[358]) /
                                np.linalg.norm(candidate_fs[133] - candidate_fs[362]))
        uv, uv_topology = read_ply(UV_ROOT / str(sid) / "result.ply")
        uv_ratio = float(measure(uv, uv_anchors)[0])
        corrected, warp_alpha = local_width_warp(uv, uv_topology, uv_anchors, candidate_ratio, sigma)
        final_ratio = float(measure(corrected, uv_anchors)[0])
        if abs(final_ratio - candidate_ratio) > 1e-7:
            raise ValueError(f"Native warp ratio mismatch for validation subject {sid}")
        quality = mesh_quality(uv, corrected, uv_topology)
        write_ply(MESH_OUT / f"subject-{sid:03d}.ply", TriangleMesh(corrected, uv_topology))
        reference = float(truth[str(sid)]["ratio"])
        fs_ratio = float(replay[sid]["ratio"])
        rows.append({"subject": sid, "sourceSubject": truth[str(sid)]["source_subject"],
            "registeredFrame": truth[str(sid)]["source_frame"], "referenceRatio": reference,
            "threeView3dwfRatioPrediction": candidate_ratio, "nativeUvRatio": uv_ratio,
            "nativeUvWarpedRatio": final_ratio,
            "candidateErrorPercent": abs(final_ratio / reference - 1) * 100,
            "uvErrorPercent": abs(uv_ratio / reference - 1) * 100,
            "faceStudioErrorPercent": abs(fs_ratio / reference - 1) * 100,
            "meshQuality": quality, "warpAlpha": warp_alpha,
            "ensembleSafeAlpha": ensemble_alpha, "ensembleTopology": ensemble_quality,
            "foldTopologyChecks": fold_quality,
            "candidateMesh": str((MESH_OUT / f"subject-{sid:03d}.ply").relative_to(DATA))})
    output = {"dataset": "RealDenseFace-Ava256 validation split",
        "independentSubjects": len(rows), "stagedReferences": len(truth),
        "method": "Five nested input-mesh-only correction models trained on 3DWF predict a ratio from the Face Studio mesh; the ratio is realized with a local alar warp on the native UVFaceFusion mesh.",
        "trainingAndSelection": "The 3DWF models and settings were selected without RealDenseFace data. Local warp sigma 0.04 eye-width was selected on RealDenseFace train only under the existing protocol. No validation ratio selects a model, hyperparameter, or warp setting.",
        "groundTruth": "The reference ratios come from registered RealDenseFace scans, transferred through a UV atlas with projection-order checks. They are scan-derived mesh endpoints, not manual clinical annotations.",
        "captureDomain": "The correction was trained from three-view 3DWF Face Studio meshes and applied to five-view RealDenseFace Face Studio meshes. The external test is therefore both a dataset and view-count shift.",
        "limitations": ["Only 11 of 13 validation identities have complete Face Studio replay meshes; results are restricted to the matched 11.",
            "The reference is scan-derived but atlas-transferred, not manual expert landmarking.",
            "This validation measures alar-width/IOD ratio only; full surface geometry is not scored here.",
            "No production change is made from this exploratory result."],
        "comparison": {"UVFaceFusion": compare("UVFaceFusion", rows, "uvErrorPercent", 20261281),
                       "Face Studio": compare("Face Studio", rows, "faceStudioErrorPercent", 20261282)},
        "rows": rows}
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT.relative_to(ROOT)), "independentSubjects": len(rows),
                      "comparison": output["comparison"]}, indent=2))


if __name__ == "__main__":
    main()
