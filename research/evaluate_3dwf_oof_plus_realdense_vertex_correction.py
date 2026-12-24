"""Compose the 3DWF nested OOF surface model with a RealDenseFace-only residual.

The 3DWF model prediction for each identity comes from the previously selected
outer-fold model. The added UVFaceFusion residual is frozen from RealDenseFace
only. No 3DWF test cloud or landmark is used in prediction or composition.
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
from evaluate_3dwf_multiobjective_sensor_shape_correction import score_fast, largest_topology_safe_alpha
from evaluate_3dwf_nested_sensor_shape_correction import ARCHIVE, FACE_TOPOLOGY, MESH_FILE
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks


def paired(values: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = values - baseline
    rng = np.random.default_rng(seed)
    boot = delta[rng.integers(0, len(delta), size=(30000, len(delta)))].mean(axis=1)
    return {"baselineMean": float(baseline.mean()), "candidateMean": float(values.mean()),
            "deltaCandidateMinusBaseline": float(delta.mean()),
            "subjectBootstrap95": [float(v) for v in np.quantile(boot, [.025, .975])],
            "subjectsImproved": int(np.sum(delta < 0)), "subjectsWorsened": int(np.sum(delta > 0))}


def main() -> None:
    topology = json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))
    faces = np.asarray(topology["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    base_rows = json.loads(MESH_FILE.read_text(encoding="utf-8"))["rows"]
    base = {int(r["subject"]): np.asarray(r["positionsCm"], dtype=np.float64).reshape(468, 3)
            for r in base_rows}
    domain_oof = json.loads((DATA / "3dwf-input-mesh-only-shape-conditioned-oof-meshes.json").read_text(encoding="utf-8"))
    domain = {int(sid): np.asarray(row["predictedPositionsCm"], dtype=np.float64).reshape(468, 3)
              for sid, row in domain_oof["predictions"].items()}
    dense_report = json.loads((DATA / "dense-benchmark" /
                               "uvfacefusion-realdenseface-corrector-3dwf-transfer.json").read_text(encoding="utf-8"))
    dense = {int(r["subject"]): np.asarray(r["learnedResidualPositionsCm"], dtype=np.float64).reshape(468, 3)
             for r in dense_report["rows"]}
    if set(base) != set(domain) or set(base) != set(dense):
        raise ValueError("Subject mismatch among baseline and two correction predictions")
    clouds, marks = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in base:
            clouds[sid] = parse_cloud(archive, sid)
            marks[sid] = parse_landmarks(archive, sid)

    rows = []
    metrics = ("symmetricMeanPercentIod", "scanToMeshMeanPercentIod", "meshToScanMeanPercentIod",
               "noseTipErrorPercentIod", "oppositeMouthCornerErrorPercentIod")
    for sid in sorted(base):
        combined_raw = domain[sid] + (dense[sid] - base[sid])
        scale, quality = largest_topology_safe_alpha(base[sid], combined_raw - base[sid], 1.0, faces)
        combined = base[sid] + scale * (combined_raw - base[sid])
        meshes = {"faceStudio": base[sid], "threeDwfNestedOof": domain[sid],
                  "realDenseFaceResidual": dense[sid], "combined": combined}
        scores = {name: score_fast(mesh, faces, clouds[sid], marks[sid], sid)
                  for name, mesh in meshes.items()}
        rows.append({"subject": sid, "combinationTopologyScale": float(scale),
                     "combinationTopology": quality,
                     "scores": {name: {metric: float(value[metric]) for metric in metrics}
                                for name, value in scores.items()}})

    oof_fold = {int(sid): int(row["outerFold"]) for sid, row in domain_oof["predictions"].items()}
    row_lookup = {int(row["subject"]): row for row in rows}
    blend_grid = (0.0, 0.25, 0.5, 0.75, 1.0)
    nested_blend, selected_blends = {}, []
    for outer in range(5):
        train_ids = [sid for sid in sorted(base) if oof_fold[sid] != outer]
        test_ids = [sid for sid in sorted(base) if oof_fold[sid] == outer]
        objectives = {}
        for weight in blend_grid:
            train_scores = []
            for sid in train_ids:
                mesh = domain[sid] + weight * (dense[sid] - base[sid])
                safe, _ = largest_topology_safe_alpha(base[sid], mesh - base[sid], 1.0, faces)
                candidate = base[sid] + safe * (mesh - base[sid])
                train_scores.append(score_fast(candidate, faces, clouds[sid], marks[sid], sid))
            ratios = []
            for metric in ("symmetricMeanPercentIod", "noseTipErrorPercentIod",
                           "oppositeMouthCornerErrorPercentIod"):
                candidate_mean = float(np.mean([r[metric] for r in train_scores]))
                baseline_mean = float(np.mean([row_lookup[sid]["scores"]["faceStudio"][metric]
                                               for sid in train_ids]))
                ratios.append(candidate_mean / max(baseline_mean, 1e-9))
            objectives[weight] = float(np.mean(ratios))
        selected = min(blend_grid, key=lambda weight: (objectives[weight], weight))
        selected_blends.append({"outerFold": outer, "heldOutSubjects": test_ids,
                                "selectedDenseResidualWeight": selected,
                                "innerDomainBalancedObjective": objectives[selected]})
        for sid in test_ids:
            mesh = domain[sid] + selected * (dense[sid] - base[sid])
            safe, quality = largest_topology_safe_alpha(base[sid], mesh - base[sid], 1.0, faces)
            candidate = base[sid] + safe * (mesh - base[sid])
            nested_blend[sid] = {"outerFold": outer, "denseResidualWeight": selected,
                                 "topologyScale": float(safe), "topologyQuality": quality,
                                 "scores": score_fast(candidate, faces, clouds[sid], marks[sid], sid)}

    summary = {}
    baseline = {metric: np.asarray([r["scores"]["faceStudio"][metric] for r in rows]) for metric in metrics}
    for name in ("threeDwfNestedOof", "realDenseFaceResidual", "combined"):
        summary[name] = {metric: paired(np.asarray([r["scores"][name][metric] for r in rows]),
                                        baseline[metric], 20261224 + idx)
                         for idx, metric in enumerate(metrics)}
    nested_summary = {metric: paired(
        np.asarray([nested_blend[sid]["scores"][metric] for sid in sorted(base)]), baseline[metric],
        20261300 + idx) for idx, metric in enumerate(metrics)}
    combined_vs_domain = {}
    for idx, metric in enumerate(metrics):
        candidate = np.asarray([r["scores"]["combined"][metric] for r in rows])
        reference = np.asarray([r["scores"]["threeDwfNestedOof"][metric] for r in rows])
        combined_vs_domain[metric] = paired(candidate, reference, 20261280 + idx)
    out = DATA / "3dwf-oof-plus-realdense-vertex-correction-composition.json"
    result = {"dataset": "3DWF paired RGB and low-resolution Kinect 2K point clouds",
              "identities": len(rows),
              "method": "Compose each subject's nested outer-fold 3DWF shape-conditioned correction with the frozen RealDenseFace-only three-view UVFaceFusion residual; apply an input-only topology gate to the composition.",
              "composition": "candidate = threeDwfNestedOOF + (realDenseFaceResidual - faceStudio), followed by a triangle validity line search against the original Face Studio mesh",
              "scanUse": "3DWF clouds and landmarks are used only for final scoring; the 3DWF correction prediction is outer-fold held out and the added UVFaceFusion model was trained on RealDenseFace only.",
              "summaryAgainstFaceStudio": summary,
              "combinedPairedAgainstThreeDwfModel": combined_vs_domain, "rows": rows,
              "nestedBlendSelection": selected_blends, "nestedBlendSummary": nested_summary,
              "nestedBlendPerSubject": {str(sid): row for sid, row in sorted(nested_blend.items())},
              "limitations": ["The 3DWF reference is a low-resolution point cloud, not a high-resolution scan.",
                              "The 3DWF corpus has prior project use, though held-out identities were not used to fit their own nested model.",
                              "The composition is a research ablation and not an independently selected or production method."]}
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
