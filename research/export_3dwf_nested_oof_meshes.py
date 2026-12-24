"""Export held-out meshes from the frozen nested 3DWF shape corrector.

For each identity, model fitting uses only its outer training folds and the
fold-selected configuration already stored in the completed 3DWF evaluation.
The point cloud/landmarks for the held-out identity are not used to construct
its predicted mesh.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
sys.path.insert(0, str(ROOT / "research"))
import evaluate_3dwf_input_mesh_only_shape_conditioned_correction as shape_model
from evaluate_3dwf_shape_conditioned_sensor_correction import fit_predictor, inverse_transform
from evaluate_3dwf_multiobjective_sensor_shape_correction import largest_topology_safe_alpha
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks


def main() -> None:
    mesh_data = json.loads(shape_model.MESH_FILE.read_text(encoding="utf-8"))
    topology = json.loads(shape_model.FACE_TOPOLOGY.read_text(encoding="utf-8"))
    faces = np.asarray(topology["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    records = {int(row["subject"]): {"vertices": np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)}
               for row in mesh_data["rows"]}
    completed = json.loads((DATA / "3dwf-input-mesh-only-shape-conditioned-correction.json").read_text(encoding="utf-8"))
    per_subject = {int(sid): row for sid, row in completed["perSubject"].items()}
    clouds, landmarks = {}, {}
    with zipfile.ZipFile(shape_model.ARCHIVE) as archive:
        for sid in records:
            clouds[sid] = parse_cloud(archive, sid)
            landmarks[sid] = parse_landmarks(archive, sid)
    examples = shape_model.prepare_photo_only(records, clouds, landmarks)
    folds = {fold: sorted(sid for sid in records if shape_model.fold_for(sid) == fold) for fold in range(5)}
    predicted = {}
    for outer in range(5):
        heldout_ids = folds[outer]
        train_ids = [sid for fold, ids in folds.items() if fold != outer for sid in ids]
        selected = per_subject[heldout_ids[0]]["selected"]
        if any(per_subject[sid]["selected"] != selected for sid in heldout_ids):
            raise ValueError(f"Fold {outer}: selected parameters differ among held-out subjects")
        ridge = float(selected["ridge"])
        surface_model, _ = fit_predictor(train_ids, examples, ridge)
        tip_model = shape_model.fit_tip_predictor(train_ids, examples, ridge)
        for sid in heldout_ids:
            example = examples[sid]
            surface_prediction = surface_model(example["feature"])
            tip_prediction = tip_model(example["feature"])
            strength = float(selected["strength"])
            sigma = float(selected["tipSigmaIod"])
            amplitude = float(selected["tipAmplitude"])
            surface_delta = (surface_prediction * example["iod"]) @ example["basis"].T
            surface_scale, _ = largest_topology_safe_alpha(example["vertices"], surface_delta, 1.0, faces)
            surface_base = example["vertices"] + surface_scale * strength * surface_delta
            tip_delta = (tip_prediction * example["iod"]) @ example["basis"].T
            tip_field = shape_model.tip_field(surface_base, sigma)[:, None] * tip_delta[None]
            tip_scale, _ = largest_topology_safe_alpha(surface_base, tip_field, amplitude, faces)
            candidate = surface_base + tip_scale * tip_field
            predicted[sid] = {"outerFold": outer, "selected": selected,
                              "surfaceSafeAlpha": float(surface_scale), "tipSafeScale": float(tip_scale),
                              "predictedPositionsCm": candidate.reshape(-1).tolist()}
        print(f"exported fold {outer + 1}/5 ({len(heldout_ids)} held-out identities)", flush=True)
    out = DATA / "3dwf-input-mesh-only-shape-conditioned-oof-meshes.json"
    report = {"sourceEvaluation": "research-data/3dwf-input-mesh-only-shape-conditioned-correction.json",
              "protocol": "Re-fit each outer-fold model on the other four folds and export predictions for its held-out identities. Held-out point clouds and landmarks do not enter model fitting or mesh construction.",
              "subjects": len(predicted), "predictions": {str(sid): value for sid, value in sorted(predicted.items())}}
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "subjects": len(predicted)}, indent=2))


if __name__ == "__main__":
    main()
