"""Frozen 3DWF + RealDenseFace composition on the one public Pixel-Face scan example."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
CAPTURE = DATA / "pixelface-public"
sys.path.insert(0, str(ROOT / "research"))
import evaluate_3dwf_input_mesh_only_shape_conditioned_correction as shape_model
from evaluate_3dwf_shape_conditioned_sensor_correction import fit_predictor
from evaluate_3dwf_multiobjective_sensor_shape_correction import largest_topology_safe_alpha
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks

OUT = CAPTURE / "3dwf-realdense-composition-transfer.json"


def main() -> None:
    face_data = json.loads((CAPTURE / "facestudio-meshes.json").read_text(encoding="utf-8"))
    transfer_data = json.loads((CAPTURE / "realdenseface-corrector-transfer.json").read_text(encoding="utf-8"))
    if face_data["inputsSha256"] != transfer_data["sameFrozenPhotoHashesAsBaseline"]:
        raise ValueError("Face Studio and RealDenseFace residual transfer use different Pixel-Face photos")
    baseline_row = next(row for row in face_data["outputs"]
                        if row["name"] == "Face Studio generic three-view fusion")
    baseline = np.asarray(baseline_row["positionsCm"], dtype=np.float64).reshape(468, 3)
    faces = np.asarray(baseline_row["triangles"], dtype=np.int64).reshape(-1, 3)
    rd_row = next(row for row in transfer_data["rows"]
                  if row["inputVariant"] == baseline_row["name"] and row["name"] == "ComposedNasalCorrection")
    rd_candidate = np.asarray(rd_row["positionsCm"], dtype=np.float64).reshape(468, 3)
    rd_residual = rd_candidate - baseline

    mesh_data = json.loads(shape_model.MESH_FILE.read_text(encoding="utf-8"))
    topology = json.loads(shape_model.FACE_TOPOLOGY.read_text(encoding="utf-8"))
    train_faces = np.asarray(topology["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    records = {int(r["subject"]): {"vertices": np.asarray(r["positionsCm"], dtype=np.float64).reshape(468, 3)}
               for r in mesh_data["rows"]}
    completed = json.loads((DATA / "3dwf-input-mesh-only-shape-conditioned-correction.json").read_text(encoding="utf-8"))
    with zipfile.ZipFile(shape_model.ARCHIVE) as archive:
        clouds = {sid: parse_cloud(archive, sid) for sid in records}
        landmarks = {sid: parse_landmarks(archive, sid) for sid in records}
    examples = shape_model.prepare_photo_only(records, clouds, landmarks)

    # Each ensemble member follows the frozen outer-fold configuration and is
    # trained without that fold. No Pixel-Face scan data enter model fitting.
    fold_candidates = []
    for outer, fold_report in enumerate(completed["outerFolds"]):
        train_ids = [sid for sid in sorted(records) if shape_model.fold_for(sid) != outer]
        selected = fold_report["selected"]
        surface_model, _ = fit_predictor(train_ids, examples, float(selected["ridge"]))
        tip_model = shape_model.fit_tip_predictor(train_ids, examples, float(selected["ridge"]))
        _, basis, iod = shape_model.canonical_frame(baseline)
        feature = shape_model.canonical_frame(baseline)[0]
        surface_prediction = surface_model(feature)
        tip_prediction = tip_model(feature)
        surface_delta = (surface_prediction * iod) @ basis.T
        surface_scale, _ = largest_topology_safe_alpha(baseline, surface_delta, 1.0, faces)
        surface = baseline + surface_scale * float(selected["strength"]) * surface_delta
        tip_delta = (tip_prediction * iod) @ basis.T
        tip_field = shape_model.tip_field(surface, float(selected["tipSigmaIod"]))[:, None] * tip_delta[None]
        tip_scale, _ = largest_topology_safe_alpha(surface, tip_field, float(selected["tipAmplitude"]), faces)
        fold_candidates.append(surface + tip_scale * tip_field)
    model_candidate = np.mean(fold_candidates, axis=0)
    model_scale, model_quality = largest_topology_safe_alpha(
        baseline, model_candidate - baseline, 1.0, faces)
    model_candidate = baseline + model_scale * (model_candidate - baseline)
    full_candidate = model_candidate + rd_residual
    full_scale, full_quality = largest_topology_safe_alpha(baseline, full_candidate - baseline, 1.0, faces)
    full_candidate = baseline + full_scale * (full_candidate - baseline)
    rows = [
        {"name": "3DWF five-fold ensemble", "positionsCm": model_candidate.reshape(-1).tolist(),
         "topologyScale": float(model_scale), "topology": model_quality},
        {"name": "3DWF ensemble plus RealDenseFace composed residual", "positionsCm": full_candidate.reshape(-1).tolist(),
         "topologyScale": float(full_scale), "topology": full_quality},
    ]
    report = {"dataset": "Pixel-Face public example, one subject, three synchronized RGB views and one registered structured-light scan",
              "subjects": 1, "inputViews": 3, "scanUsedDuringInference": False,
              "inputPhotoSha256": face_data["inputsSha256"],
              "baseInput": baseline_row["name"],
              "training": {"surfaceCorrector": "3DWF input-mesh-only nested five-fold model; each ensemble member uses its stored fold-selected hyperparameters and excludes that fold's subjects",
                           "compositionResidual": "frozen RealDenseFace train-only transfer from the identical Pixel-Face images",
                           "threeDwfTrainingIdentities": len(records),
                           "threeDwfFoldConfigurations": [r["selected"] for r in completed["outerFolds"]]},
              "composition": {"definition": "3DWF ensemble output plus (RealDenseFace composed candidate minus Face Studio generic three-view baseline)",
                      "threeDwfEnsembleTopologyScale": float(model_scale),
                      "threeDwfEnsembleTopology": model_quality,
                      "composedTopologyScale": float(full_scale), "composedTopology": full_quality},
              "rows": rows,
              "limitations": ["Single subject: this is a diagnostic, not a population result.",
                              "The 3DWF correction is trained on low-resolution Kinect clouds; RealDenseFace correction is trained on registered studio scans.",
                              "Scan data were excluded from inference; the existing Pixel-Face scan is reserved for the separate scoring script.",
                              "Pixel-Face is a controlled three-view rig, not ordinary phone capture."]}
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "folds": len(fold_candidates),
                      "topologyScale": full_scale, "topology": full_quality,
                      "threeDwfTopologyScale": model_scale, "threeDwfTopology": model_quality}, indent=2))


if __name__ == "__main__":
    main()
