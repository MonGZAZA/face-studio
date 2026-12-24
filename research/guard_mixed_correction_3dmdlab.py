"""Generate a topology-guarded 3dMDLab transfer of the frozen mixed correction."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from audit_mixed_correction_topology_guard import select_topology_alpha
from score_3dmdlab_face_studio_surface import apply_ratio_to_mesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SOURCE = DATA / "3dmdlab-mixed-shape-correction.json"
FACES = DATA / "3dmdlab-face-studio-meshes.json"
OUT = DATA / "3dmdlab-mixed-shape-correction-topology-guard.json"
RATIO_HYBRID_OUT = DATA / "3dmdlab-mixed-shape-correction-topology-ratio-hybrid.json"
SURFACE_RESULTS = DATA / "dense-benchmark" / "3dmdlab-face-studio-surface-comparison.json"


def main() -> None:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    face_rows = {int(r["subject"]): r for r in json.loads(FACES.read_text(encoding="utf-8"))["rows"]}
    surface_rows = {int(r["subject"]): r for r in json.loads(SURFACE_RESULTS.read_text(encoding="utf-8"))["rows"]}
    rows = []
    hybrid_rows = []
    for item in source["rows"]:
        subject = int(item["subject"])
        base = np.asarray(item["rawPositionsCm"], dtype=np.float64).reshape(468, 3)
        candidate = np.asarray(item["correctedPositionsCm"], dtype=np.float64).reshape(468, 3)
        faces = np.asarray(face_rows[subject]["geometry"]["triangles"], dtype=np.int64).reshape(-1, 3)
        alpha, quality = select_topology_alpha(base, candidate, faces)
        guarded = base + alpha * (candidate - base)
        uv_ratio = float(surface_rows[subject]["predictedRatios"]["UVFaceFusion"])
        ratio_proposal = apply_ratio_to_mesh(guarded, uv_ratio)
        ratio_alpha, ratio_quality = select_topology_alpha(base, ratio_proposal, faces)
        ratio_hybrid = base + ratio_alpha * (ratio_proposal - base)
        rows.append({"subject": subject, "rawPositionsCm": base.reshape(-1).tolist(),
                     "correctedPositionsCm": guarded.reshape(-1).tolist(),
                     "topologyGuardAlpha": alpha, "topologyQuality": quality})
        hybrid_rows.append({"subject": subject, "rawPositionsCm": base.reshape(-1).tolist(),
                            "correctedPositionsCm": ratio_hybrid.reshape(-1).tolist(),
                            "topologyGuardAlpha": alpha, "ratioHybridAlpha": ratio_alpha,
                            "uvFaceFusionRatioTarget": uv_ratio, "topologyQuality": ratio_quality})
    result = {**{k: v for k, v in source.items() if k != "rows"},
              "sourceCorrectionSha256": source["inputSha256"],
              "topologyGuard": "largest alpha on 201-point [0,1] blend grid with all orientations preserved and all triangle area ratios in [0.1,10]; scan labels are not read",
              "rows": rows}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    hybrid = {**result,
              "topologyGuard": result["topologyGuard"] + "; followed by local Gaussian alar warp to the same-input UVFaceFusion ratio and the same topology guard",
              "ratioTargetSource": "same-input UVFaceFusion ratio from the frozen 3dMDLab benchmark; not scan truth",
              "rows": hybrid_rows}
    RATIO_HYBRID_OUT.write_text(json.dumps(hybrid, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(rows),
                      "alphas": [r["topologyGuardAlpha"] for r in rows],
                      "allValid": all(r["topologyQuality"]["flips"] == 0 for r in rows),
                      "ratioHybridOutput": str(RATIO_HYBRID_OUT),
                      "ratioHybridAlphas": [r["ratioHybridAlpha"] for r in hybrid_rows]}, indent=2))


if __name__ == "__main__":
    main()
