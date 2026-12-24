"""Measure labeled external-scan budget for adapting the endpoint head.

AST-Face supplies the base training set.  For each k, k RealDenseFace subjects
are added as labeled adaptation examples and the remaining subjects are scored.
The held-out subject's ratio is never used for fitting or selection.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_learned_multiview_correction import ast_cases, ridge_fit, ridge_predict


def main() -> None:
    data = Path("research-data")
    transfer = json.loads((data / "realdenseface-av256-endpoint-transfer.json").read_text(encoding="utf-8"))
    external = transfer["rows"]
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion" / "assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    ast = ast_cases(data, detector, template, faces, uvs, anchors)
    ast_x = np.asarray([row["feature"] for row in ast], dtype=float)
    ast_y = np.asarray([np.log(row["truth"] / row["raw"]) for row in ast], dtype=float)
    ext_x = np.asarray([row["feature"] for row in external], dtype=float)
    ext_y = np.asarray([np.log(row["reference"] / row["raw_uvfacefusion"]) for row in external], dtype=float)
    raw_errors = np.abs(np.asarray([row["raw_uvfacefusion"] for row in external]) /
                        np.asarray([row["reference"] for row in external]) - 1) * 100
    rng = np.random.default_rng(2719)
    results = []
    for k in (0, 1, 2, 4, 8):
        trial_values = []
        trial_subjects = []
        # Twenty independent subject subsets make the small-cohort variance
        # visible instead of relying on a five-draw illustration.
        trials = 20 if k else 1
        for trial in range(trials):
            chosen = np.sort(rng.choice(len(external), size=k, replace=False)) if k else np.array([], dtype=int)
            held = np.array([i for i in range(len(external)) if i not in set(chosen)], dtype=int)
            x = np.vstack([ast_x, ext_x[chosen]])
            y = np.concatenate([ast_y, ext_y[chosen]])
            model = ridge_fit(x, y, 10.0)
            corrected = np.asarray([external[i]["raw_uvfacefusion"] for i in held]) * np.exp(ridge_predict(model, ext_x[held]))
            truth = np.asarray([external[i]["reference"] for i in held])
            errors = np.abs(corrected / truth - 1) * 100
            trial_values.append(float(errors.mean()))
            trial_subjects.append(int(len(held)))
        if len(trial_values) > 1:
            ci_rng = np.random.default_rng(8181 + k)
            draws = ci_rng.choice(np.asarray(trial_values), size=(10000, len(trial_values)), replace=True)
            ci95 = [float(np.percentile(draws.mean(axis=1), 2.5)),
                    float(np.percentile(draws.mean(axis=1), 97.5))]
        else:
            ci95 = [float(trial_values[0]), float(trial_values[0])]
        results.append({"adaptation_subjects": k, "trials": trials,
                        "heldout_subjects_mean": float(np.mean(trial_subjects)),
                        "corrected_mape_mean_percent": float(np.mean(trial_values)),
                        "corrected_mape_sd_percent": float(np.std(trial_values, ddof=1)) if len(trial_values) > 1 else 0.0,
                        "bootstrap_ci95_percent": ci95,
                        "trial_mape_percent": trial_values})
    output = {"dataset": "RealDenseFace-Ava256",
              "reference_protocol": "UVFaceFusion-to-RealDenseFace UV vertical-origin conversion v'=1-v; projection-order check passed all 65 selected views",
              "base_training": "AST-Face",
              "lambda": 10.0, "raw_external_mape_percent": float(raw_errors.mean()),
              "protocol": "20 random fixed-seed labeled adaptation subsets per nonzero budget; held-out subject labels excluded",
              "results": results}
    path = data / "realdenseface-av256-fewshot-adaptation.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
