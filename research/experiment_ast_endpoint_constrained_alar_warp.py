"""Apply the frozen endpoint-constrained alar warp to AST-Face meshes.

This is a controlled 96-subject ablation against the earlier Gaussian alar
warp. Both methods start from the same five-view Face Studio mesh and use the
same same-input UVFaceFusion ratio as the target. No AST scan label is used to
form a candidate or select a parameter.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dense_ply_io import TriangleMesh, write_ply
from evaluate_realdenseface_corrector_on_ast import paired_delta, score, summarize
from experiment_realdenseface_endpoint_constrained_alar_warp import constrained_warp
from experiment_surface_mesh_uv_ratio_hybrid import mesh_quality
from score_realdenseface_dense_surface_shape_cues import canonical_fs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
PREVIOUS = DATA / "dense-benchmark" / "facestudio-base-uv-ratio-hybrid" / "results.json"
FS_PRED = DATA / "five-view-mesh-predictions.json"
TRUTH = DATA / "ast-face" / "registered.f32"
REALDENSE_SELECTION = DATA / "skullptor-normal-estimator" / "endpoint-constrained-alar-warp.json"


def main() -> None:
    prior = json.loads(PREVIOUS.read_text(encoding="utf-8"))["astFace"]
    sigma = float(json.loads(REALDENSE_SELECTION.read_text(encoding="utf-8"))["selected"]["sigmaIod"])
    scale_tag = f"sigma-{int(round(sigma * 100)):03d}"
    out_path = DATA / "dense-benchmark" / f"ast-endpoint-constrained-alar-warp-{scale_tag}.json"
    mesh_dir = DATA / "dense-benchmark" / f"ast-endpoint-constrained-alar-warp-{scale_tag}-meshes"
    prior_rows = {int(r["subject"]): r for r in prior["rows"]}
    fs_rows = json.loads(FS_PRED.read_text(encoding="utf-8"))["rows"]
    fs_rows = {int(r["subject"]): r for r in fs_rows}
    truth = np.fromfile(TRUTH, dtype="<f4").reshape(-1, 468, 3)
    _, faces = canonical_fs()

    rows = []
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for sid in sorted(prior_rows):
        old = prior_rows[sid]
        if sid not in fs_rows or sid >= len(truth):
            continue
        base = np.asarray(fs_rows[sid]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        reference = np.asarray(truth[sid], dtype=np.float64)
        target_ratio = float(old["uvFaceFusionRatioPrior"])
        candidate = constrained_warp(base, target_ratio, sigma)
        candidate_score = score(candidate, reference)
        base_score = score(base, reference)
        previous_score = old["hybrid"]
        uv_score = old["UVFaceFusion"]
        q = mesh_quality(base, candidate, faces)
        pinned = np.asarray([133, 362, 168, 4, 2], dtype=np.int64)
        max_pinned = float(np.max(np.linalg.norm(candidate[pinned] - base[pinned], axis=1)))
        path = mesh_dir / f"subject-{sid:03d}.ply"
        write_ply(path, TriangleMesh(candidate, faces))
        rows.append({"subject": sid, "targetRatioFromSameInputUVFaceFusion": target_ratio,
                     "FaceStudio": base_score, "UVFaceFusion": uv_score,
                     "previousGaussianWarp": previous_score,
                     "endpointConstrainedRbf": candidate_score,
                     "meshQuality": q, "maxPinnedVertexDisplacement": max_pinned,
                     "meshPly": str(path.relative_to(DATA))})

    if len(rows) != 96:
        raise ValueError(f"Expected 96 paired AST subjects, found {len(rows)}")
    metrics = ("whole468MeanErrorMm", "nose12MeanErrorMm", "widthIwdRatioApePercent",
               "noseLengthMaeMm", "noseHeightMaeMm")
    result = {
        "dataset": "AST-Face 96-subject five-view controlled-render transfer",
        "method": "Face Studio 468 mesh + RealDenseFace-train-frozen endpoint-constrained RBF alar warp",
        "ratioTarget": "same-input UVFaceFusion ratio; same target used by the earlier Gaussian warp",
        "sigmaIod": sigma,
        "pinnedVertices": [133, 362, 168, 4, 2],
        "selection": "sigma frozen from RealDenseFace training-only OOF; no AST labels used for fitting or selection",
        "summary": {name: summarize(rows, name) for name in
                    ("FaceStudio", "previousGaussianWarp", "endpointConstrainedRbf")},
        "paired": {baseline: {metric: paired_delta(rows, "endpointConstrainedRbf", baseline, metric,
                                                     202612240 + bi * 20 + mi)
                              for mi, metric in enumerate(metrics)}
                   for bi, baseline in enumerate(("FaceStudio", "previousGaussianWarp", "UVFaceFusion"))
                   if baseline != "UVFaceFusion"},
        "quality": {key: int(sum(r["meshQuality"][key] for r in rows))
                    for key in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")},
        "maximumPinnedVertexDisplacement": float(max(r["maxPinnedVertexDisplacement"] for r in rows)),
        "limitations": ["AST-Face inputs are controlled renders, not ordinary phone photographs.",
                        "AST-Face has prior project use; this is a frozen transfer ablation, not a pristine final test.",
                        "The ratio target is UVFaceFusion's prediction, so candidate ratio error is not an independent predictor gain.",
                        "This tests one frozen RBF scale and does not establish external real-photo generalization."],
        "rows": rows,
    }
    # Add same-input UVFaceFusion metric comparison by reusing the previous
    # benchmark's exact UV scores; no new alignment or mapping is introduced.
    result["paired"]["UVFaceFusion"] = {
        metric: paired_delta(rows, "endpointConstrainedRbf", "UVFaceFusion", metric, 202612300 + i)
        for i, metric in enumerate(metrics)
    }
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out_path), "subjects": len(rows),
                      "summary": result["summary"], "paired": result["paired"],
                      "quality": result["quality"],
                      "maximumPinnedVertexDisplacement": result["maximumPinnedVertexDisplacement"]},
                     indent=2))


if __name__ == "__main__":
    main()
