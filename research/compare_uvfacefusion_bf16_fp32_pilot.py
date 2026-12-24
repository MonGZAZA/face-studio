"""Compare the frozen three-view corrector under BF16 and FP32 VGGT cues."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

import experiment_uvfacefusion_three_view_vertex_corrector as exp

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "uvfacefusion-bf16-fp32-validation-pilot.json"


def main() -> None:
    targets = json.loads(exp.TARGETS.read_text(encoding="utf-8"))
    row = next(r for r in targets["datasets"]["validation"]["rows"] if int(r["subject"]) == 1)
    uv_template, uv_faces = exp.read_ply(exp.UV_ASSETS / "canonical_mesh_flame.ply")
    uv_coords = np.load(exp.UV_ASSETS / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    fs_template, _ = exp.canonical_fs()
    face_ids, bary, _ = exp.project_template(fs_template, uv_template, uv_faces)
    source = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
    target = exp.corrected_target(row).reshape(468, 3)
    model_data = json.loads((DATA / "uvfacefusion-three-view-vertex-corrector.json").read_text(encoding="utf-8"))["model"]
    model = {k: np.asarray(v, dtype=np.float64) if isinstance(v, list) else v for k, v in model_data.items()}
    candidates, supports = {}, {}
    for precision in ("bf16", "fp32"):
        proposal, support = exp.load_cues(row, face_ids, bary, uv_faces, uv_coords,
                                          split="validation", precision=precision)
        feature, _, iod = exp.make_features(source, proposal, support)
        candidates[precision] = source + exp.predict(model, feature[None])[0] * iod
        supports[precision] = support
    distance = np.linalg.norm(candidates["bf16"] - candidates["fp32"], axis=1) * 10
    safe_scale, quality = exp.topology_safe_scale(source, candidates["fp32"], exp.canonical_fs()[1])
    guarded_fp32 = source + safe_scale * (candidates["fp32"] - source)
    report = {
        "subject": 1, "split": "RealDenseFace validation",
        "inputViews": [0, 2, 4], "fullPrecisionInference": "CPU FP32 VGGT and heads",
        "bf16SupportMeanViews": float(np.mean(supports["bf16"] >= .5) * 3),
        "fp32SupportMeanViews": float(np.mean(supports["fp32"] >= .5) * 3),
        "commonUvMaskIoU": float(np.sum((supports["bf16"] >= .5) & (supports["fp32"] >= .5)) /
                                  np.sum((supports["bf16"] >= .5) | (supports["fp32"] >= .5))),
        "correctedMeshDifferenceMm": {"mean": float(distance.mean()), "median": float(np.median(distance)),
                                      "p95": float(np.quantile(distance, .95)), "max": float(distance.max())},
        "bf16Score": exp.score(source[None], candidates["bf16"][None], target[None], [row]),
        "fp32Score": exp.score(source[None], candidates["fp32"][None], target[None], [row]),
        "fp32TopologyGuardScale": safe_scale, "fp32TopologyQuality": quality,
        "fp32TopologyGuardedScore": exp.score(source[None], guarded_fp32[None], target[None], [row]),
        "limitation": "Single validation identity; numerical sensitivity diagnostic only, not a cohort accuracy comparison.",
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
