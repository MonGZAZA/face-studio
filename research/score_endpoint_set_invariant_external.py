"""Transfer the frozen set-invariant endpoint head to non-Pan real-photo cohorts.

No labels from these cohorts are used for fitting or tuning.  The head and
lambda are frozen from the nine Multiface training subjects.
"""
import json
from pathlib import Path

import numpy as np

import score_endpoint_offset_head as endpoint
from score_endpoint_set_invariant import set_invariant_base
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda data_, dataset, subject, detector_, template_, faces_, uvs_, anchors_: set_invariant_base(
        data_, dataset, subject, detector_, template_, faces_, uvs_, anchors_)
    real = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    model = endpoint.ridge_fit(np.asarray([r["feature"] for r in real]),
                               np.asarray([r["target_delta"] for r in real]), 100.0)
    cross = json.loads((data / "cross-dataset-ratios.json").read_text())
    cohorts = {"stirling-public": "stirling_public", "cafca-sample": "cafca_synthetic"}
    output = {"training_real_subjects": len(real), "chosen_lambda": 100.0, "cohorts": {}}
    for dataset, key in cohorts.items():
        rows = []
        for subject, entry in cross[key].items():
            try:
                row = endpoint.base_case(data, dataset, subject, detector, template, faces, uvs, anchors)
            except (ValueError, FileNotFoundError) as error:
                rows.append({"subject": subject, "status": "failed", "error": str(error)})
                continue
            prediction = float(endpoint.corrected_ratios(model, [row])[0])
            truth = float(entry["reference"]["measurements"][2])
            original_item = entry["ratio_results"].get("Original Face Studio")
            uv_item = entry["ratio_results"].get("UVFaceFusion + AST-Face calibration")
            original = float(original_item["ratio"]) if original_item else None
            uv = float(uv_item["ratio"]) if uv_item else None
            rows.append({
                "subject": subject, "status": "scored", "truth_ratio": truth,
                "endpoint_ratio": prediction, "original_ratio": original,
                "calibrated_uv_ratio": uv,
                "endpoint_error_percent": abs(prediction / truth - 1) * 100,
                "original_error_percent": abs(original / truth - 1) * 100 if original is not None else None,
                "calibrated_uv_error_percent": abs(uv / truth - 1) * 100 if uv is not None else None,
                "reference_type": entry["reference"].get("reference_type"),
            })
        scored = [r for r in rows if r["status"] == "scored"]
        output["cohorts"][dataset] = {
            "subjects": len(scored),
            "endpoint_mape_percent": float(np.mean([r["endpoint_error_percent"] for r in scored])) if scored else None,
            "original_coverage": sum(r["original_error_percent"] is not None for r in scored),
            "original_mape_percent": float(np.mean([r["original_error_percent"] for r in scored if r["original_error_percent"] is not None])) if any(r["original_error_percent"] is not None for r in scored) else None,
            "calibrated_uv_coverage": sum(r["calibrated_uv_error_percent"] is not None for r in scored),
            "calibrated_uvfacefusion_mape_percent": float(np.mean([r["calibrated_uv_error_percent"] for r in scored if r["calibrated_uv_error_percent"] is not None])) if any(r["calibrated_uv_error_percent"] is not None for r in scored) else None,
            "rows": rows,
        }
    path = data / "endpoint-set-invariant-external.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
