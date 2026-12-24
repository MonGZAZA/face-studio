"""Transfer the frozen AST-Face endpoint head to RealDenseFace-Ava256.

No RealDenseFace labels are used for fitting or hyperparameter selection.  The
head, feature construction and lambda are reproduced from
``score_learned_multiview_correction.py`` and trained only on AST-Face.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import measure, reference_anchors
from score_learned_multiview_correction import ast_cases, extract_case, ridge_fit, ridge_predict


def main(root: Path = Path("research-data")) -> None:
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion" / "assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)

    # Fit exactly on AST-Face labels. The selected lambda is the predeclared
    # nested-CV choice from the AST experiment, not selected on this cohort.
    ast = ast_cases(data, detector, template, faces, uvs, anchors)
    lam = 10.0
    model = ridge_fit(np.asarray([r["feature"] for r in ast]),
                      np.asarray([np.log(r["truth"] / r["raw"]) for r in ast]), lam)

    external = data / "realdenseface-av256-validation"
    reference_doc = json.loads((external / "reference-ratios.json").read_text(encoding="utf-8"))
    references = reference_doc["subjects"]
    run = data / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-validation-all" / "subjects"
    rows = []
    for subject, record in references.items():
        frames = [cv2.imread(str(external / "captures" / subject / f"{view}.png")) for view in range(5)]
        if any(frame is None for frame in frames):
            raise ValueError(f"Missing RealDenseFace image for subject {subject}")
        raw, feature = extract_case(frames, run / subject, template, faces, uvs, anchors, detector)
        correction = float(ridge_predict(model, np.asarray([feature]))[0])
        corrected = float(raw * np.exp(correction))
        truth = float(record["ratio"])
        rows.append({"subject": int(subject), "reference": truth, "raw_uvfacefusion": float(raw),
                     "corrected_endpoint": corrected, "raw_error_percent": float(abs(raw / truth - 1) * 100),
                     "corrected_error_percent": float(abs(corrected / truth - 1) * 100),
                     "log_correction": correction, "feature": np.asarray(feature).tolist()})
    raw = np.asarray([row["raw_error_percent"] for row in rows])
    corrected = np.asarray([row["corrected_error_percent"] for row in rows])
    delta = corrected - raw
    rng = np.random.default_rng(2719)
    ci = np.quantile(rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1), [.025, .975])
    output = {"dataset": "RealDenseFace-Ava256", "training_dataset": "AST-Face",
              "reference_protocol": reference_doc.get("protocol_note", "unspecified"),
              "subjects": len(rows), "lambda": lam,
              "raw_mape_percent": float(raw.mean()), "corrected_mape_percent": float(corrected.mean()),
              "absolute_change_pp": float(delta.mean()), "bootstrap_ci95_pp": ci.tolist(),
              "runtime_note": "Feature extraction uses the same UVFaceFusion mesh, camera estimation and RTMPose residual path as the AST head.",
              "rows": rows}
    path = data / "realdenseface-av256-endpoint-transfer.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
