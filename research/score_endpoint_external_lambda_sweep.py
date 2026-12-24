"""Frozen endpoint-head transfer across all available external cohorts."""
import json
from pathlib import Path

import cv2
import numpy as np

import score_endpoint_offset_head as endpoint
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_endpoint_set_invariant import set_invariant_base


def transfer_rows(data, detector, template, faces, uvs, anchors):
    cross = json.loads((data / "cross-dataset-ratios.json").read_text())
    rows = []
    for dataset, key in (("stirling-public", "stirling_public"), ("cafca-sample", "cafca_synthetic")):
        for subject, entry in cross[key].items():
            try:
                base = set_invariant_base(data, dataset, subject, detector, template, faces, uvs, anchors)
            except (ValueError, FileNotFoundError) as error:
                rows.append({"dataset": dataset, "subject": subject, "status": "failed", "error": str(error)})
                continue
            ratio = float(entry["reference"]["measurements"][2])
            rows.append({"dataset": dataset, "subject": subject, "status": "scored", "base": base,
                         "truth": ratio, "interval": entry["reference"].get("ratio_interval")})
    reference = json.loads((data / "4dmaja-real/ratio-results.json").read_text())["subjects"]["0"]
    try:
        base = set_invariant_base(data, "4dmaja-real", "0", detector, template, faces, uvs, anchors)
        rows.append({"dataset": "4dmaja-real", "subject": "0", "status": "scored", "base": base,
                     "truth": float(reference["reference"]["ratio"]), "interval": reference["reference"].get("ratio_interval")})
    except (ValueError, FileNotFoundError) as error:
        rows.append({"dataset": "4dmaja-real", "subject": "0", "status": "failed", "error": str(error)})
    return rows


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda *args: set_invariant_base(*args)
    training = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    external = transfer_rows(data, detector, template, faces, uvs, anchors)
    lambdas = (.01, .1, 1., 10., 100.)
    output = {"training_subjects": len(training), "target_labels_used_for_selection": False, "cohorts": {}}
    for row in external:
        if row["status"] != "scored":
            output["cohorts"].setdefault(row["dataset"], {"rows": []})["rows"].append(row)
    for lam in lambdas:
        model = endpoint.ridge_fit(np.asarray([r["feature"] for r in training]),
                                   np.asarray([r["target_delta"] for r in training]), lam)
        for row in external:
            if row["status"] != "scored":
                continue
            predicted = float(endpoint.corrected_ratios(model, [row["base"]])[0])
            truth = row["truth"]
            bucket = output["cohorts"].setdefault(row["dataset"], {"rows": []})
            bucket.setdefault("lambda_results", {}).setdefault(str(lam), []).append({
                "subject": row["subject"], "prediction": predicted,
                "error_percent": abs(predicted / truth - 1) * 100,
            })
    for dataset, bucket in output["cohorts"].items():
        if "lambda_results" not in bucket:
            continue
        for lam, values in bucket["lambda_results"].items():
            bucket["lambda_results"][lam] = {
                "subjects": len(values),
                "mape_percent": float(np.mean([v["error_percent"] for v in values])),
                "rows": values,
            }
    destination = data / "endpoint-external-lambda-sweep.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
