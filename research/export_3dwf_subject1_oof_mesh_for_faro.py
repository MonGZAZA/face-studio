"""Export subject 1's strict outer-fold 3DWF correction for Faro scan scoring.

Subject 1 and its Kinect reference are excluded from model fitting. Its
hyperparameters are selected on the already-defined inner validation fold.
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
from evaluate_3dwf_nested_sensor_shape_correction import ARCHIVE, FACE_TOPOLOGY, MESH_FILE, fold_for  # noqa: E402
from evaluate_3dwf_input_mesh_only_shape_conditioned_correction import (  # noqa: E402
    fit_tip_predictor, prepare_photo_only, tip_field,
)
from evaluate_3dwf_multiobjective_sensor_shape_correction import largest_topology_safe_alpha  # noqa: E402
from evaluate_3dwf_shape_conditioned_sensor_correction import fit_predictor  # noqa: E402
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402

SUBJECT = 1
CV_REPORT = DATA / "3dwf-input-mesh-only-shape-conditioned-correction.json"
OUTPUT = DATA / "3dwf-subject1-oof-input-mesh-correction.json"


def main() -> None:
    mesh_data = json.loads(MESH_FILE.read_text(encoding="utf-8"))
    topology = json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))
    faces = np.asarray(topology["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    records = {int(row["subject"]): {"vertices": np.asarray(row["positionsCm"], dtype=np.float64).reshape(-1, 3)}
               for row in mesh_data["rows"]}
    clouds, landmarks = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in records:
            clouds[sid] = parse_cloud(archive, sid)
            landmarks[sid] = parse_landmarks(archive, sid)
    examples = prepare_photo_only(records, clouds, landmarks)
    outer = fold_for(SUBJECT)
    cv = json.loads(CV_REPORT.read_text(encoding="utf-8"))
    fold = next(row for row in cv["outerFolds"] if int(row["outerFold"]) == outer)
    selected = fold["selected"]
    training_ids = sorted(sid for sid in records if fold_for(sid) != outer)
    surface_model, _ = fit_predictor(training_ids, examples, float(selected["ridge"]))
    tip_model = fit_tip_predictor(training_ids, examples, float(selected["ridge"]))
    example = examples[SUBJECT]
    vertices = example["vertices"]
    surface_delta = (surface_model(example["feature"]) * example["iod"]) @ example["basis"].T
    surface_alpha, surface_quality = largest_topology_safe_alpha(vertices, surface_delta, 1.0, faces)
    surface_base = vertices + surface_alpha * float(selected["strength"]) * surface_delta
    tip_delta = (tip_model(example["feature"]) * example["iod"]) @ example["basis"].T
    tip_delta_field = tip_field(surface_base, float(selected["tipSigmaIod"]))[:, None] * tip_delta[None, :]
    tip_alpha, tip_quality = largest_topology_safe_alpha(
        surface_base, tip_delta_field, float(selected["tipAmplitude"]), faces)
    candidate = surface_base + tip_alpha * tip_delta_field
    quality = {"surface": surface_quality, "tip": tip_quality}
    output = {
        "dataset": "3DWF subject 1 strict outer-fold prediction, exported for paired Faro scan check",
        "subject": SUBJECT,
        "outerFold": outer,
        "trainingSubjects": len(training_ids),
        "trainingSubjectIds": training_ids,
        "selectedByInnerValidation": selected,
        "selectionProtocol": "The subject's entire 5-fold outer-test partition is excluded from training. Hyperparameters were selected on the distinct next-fold validation partition; the reported OOF experiment does not train on the Faro subject or its Kinect scan targets.",
        "surfaceSafeAlpha": surface_alpha,
        "tipSafeScale": tip_alpha,
        "topologyDiagnostics": quality,
        "positionsCm": candidate.reshape(-1).tolist(),
        "triangles": faces.reshape(-1).tolist(),
        "inputPositionsCm": vertices.reshape(-1).tolist(),
    }
    OUTPUT.write_text(json.dumps(output, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "outerFold": outer,
                      "trainingSubjects": len(training_ids), "selected": selected,
                      "surfaceSafeAlpha": surface_alpha, "tipSafeScale": tip_alpha,
                      "topology": quality}, indent=2))


if __name__ == "__main__":
    main()
