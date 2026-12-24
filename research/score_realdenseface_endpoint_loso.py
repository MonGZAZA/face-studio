"""Evaluate endpoint correction with RealDenseFace subject-held-out training."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from score_learned_multiview_correction import ridge_fit, ridge_predict


def main() -> None:
    data = Path("research-data")
    transfer = json.loads((data / "realdenseface-av256-endpoint-transfer.json").read_text(encoding="utf-8"))
    rows = transfer["rows"]
    x = np.asarray([row["feature"] for row in rows], dtype=float)
    y = np.asarray([np.log(row["reference"] / row["raw_uvfacefusion"]) for row in rows], dtype=float)
    raw_errors = []
    corrected_errors = []
    output_rows = []
    lam = 10.0  # predeclared AST choice; no RealDenseFace target selection
    for index, row in enumerate(rows):
        train = np.arange(len(rows)) != index
        model = ridge_fit(x[train], y[train], lam)
        correction = float(ridge_predict(model, x[index:index + 1])[0])
        prediction = float(row["raw_uvfacefusion"] * np.exp(correction))
        truth = float(row["reference"])
        raw_error = abs(row["raw_uvfacefusion"] / truth - 1) * 100
        corrected_error = abs(prediction / truth - 1) * 100
        raw_errors.append(raw_error)
        corrected_errors.append(corrected_error)
        output_rows.append({"subject": row["subject"], "reference": truth,
                            "raw_error_percent": raw_error, "corrected_prediction": prediction,
                            "corrected_error_percent": corrected_error, "log_correction": correction})
    delta = np.asarray(corrected_errors) - np.asarray(raw_errors)
    rng = np.random.default_rng(2719)
    ci = np.quantile(rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1), [.025, .975])
    output = {"dataset": "RealDenseFace-Ava256",
              "reference_protocol": "UVFaceFusion-to-RealDenseFace UV vertical-origin conversion v'=1-v; projection-order check passed all 65 selected views",
              "protocol": "13-subject leave-one-subject-out",
              "training_labels": "RealDenseFace training subjects only; test subject excluded",
              "lambda": lam, "raw_mape_percent": float(np.mean(raw_errors)),
              "corrected_mape_percent": float(np.mean(corrected_errors)),
              "absolute_change_pp": float(delta.mean()), "bootstrap_ci95_pp": ci.tolist(),
              "rows": output_rows}
    path = data / "realdenseface-av256-endpoint-loso.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
