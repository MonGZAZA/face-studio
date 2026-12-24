"""Score the AST-selected UV surface projection on held-out MultiFace scans."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import trimesh

from benchmark_uv_surface_projection import project_template, transfer_uv
from dense_ply_io import read_ply
from score_dense_surface_ast import best_rigid_icp, chamfer, normalize, read_obj, sample

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SAMPLES = 12000


def canonical_fs() -> tuple[np.ndarray, np.ndarray]:
    text = (ROOT / "src/data/canonicalFace.ts").read_text(encoding="utf-8")
    pos = re.search(r"CANONICAL_POSITIONS\s*=\s*new Float32Array\(\[([^\]]+)", text)
    tri = re.search(r"CANONICAL_TRIANGLES\s*=\s*new Uint16Array\(\[([^\]]+)", text)
    if pos is None or tri is None:
        raise RuntimeError("Cannot parse Face Studio template")
    return np.fromstring(pos.group(1), sep=",").reshape(468, 3), np.fromstring(tri.group(1), sep=",", dtype=np.int64).reshape(-1, 3)


def main() -> None:
    fs_template, fs_faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    face_ids, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    ast_selection = json.loads((DATA / "uv-surface-projection-benchmark.json").read_text())["fullAstSelected"]
    alpha = float(ast_selection["alpha"])
    gate = str(ast_selection["gate"])
    gate_scale = float(ast_selection["gateScale"])
    inputs = json.loads((DATA / "multiface-uv-surface-projection-inputs.json").read_text())
    rows = []
    for row in inputs["rows"]:
        dataset, subject = row["dataset"], int(row["subject"])
        uv_path = DATA / "dense-benchmark/uvfacefusion" / f"{dataset}-all/subjects/{subject}/result.ply"
        uv_vertices, uv_faces_actual = read_ply(uv_path)
        if not np.array_equal(uv_faces_actual, uv_faces):
            raise ValueError(f"Unexpected UVFaceFusion topology: {uv_path}")
        fusion = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
        uv_on_fs = transfer_uv(uv_vertices, uv_faces, face_ids, bary, fusion)
        if gate == "uniform":
            trust = np.ones(len(fusion), dtype=np.float64)
        elif gate == "template":
            trust = np.exp(-0.5 * (mapping_distance / gate_scale) ** 2)
        elif gate == "agreement":
            disagreement_mm = np.linalg.norm(uv_on_fs - fusion, axis=1) * 10
            trust = np.exp(-0.5 * (disagreement_mm / gate_scale) ** 2)
        else:
            raise ValueError(f"Unknown AST-selected gate: {gate}")
        blend = fusion + alpha * trust[:, None] * (uv_on_fs - fusion)
        scan_path = DATA / dataset / "reference-surfaces" / f"{subject}.obj"
        scan = read_obj(scan_path)
        target = sample(scan, SAMPLES, 7000 + subject)
        candidates = {"Face Studio": fusion, "Projected UV blend alpha=0.5": blend,
                      "UVFaceFusion": uv_vertices}
        values = {}
        for offset, (name, vertices) in enumerate(candidates.items()):
            source = sample(vertices, SAMPLES, 8000 + subject + offset * 100_000)
            source, scale = normalize(source, target)
            aligned, _ = best_rigid_icp(source, target)
            values[name] = {"scale": float(scale), **chamfer(aligned, target, unit_to_mm=1.0)}
        rows.append({"dataset": dataset, "subject": subject,
                     "meanBlendDisplacementMm": float(np.mean(np.linalg.norm(blend - fusion, axis=1) * 10)),
                     "metrics": values})
    candidate_name = f"Projected UV blend gate={gate}, alpha={alpha:g}, scale={gate_scale:g}"
    # Rename the stored candidate after creating the three-method comparison.
    for row in rows:
        row["metrics"][candidate_name] = row["metrics"].pop("Projected UV blend alpha=0.5")
    method_names = ["Face Studio", candidate_name, "UVFaceFusion"]
    summaries = {}
    for name in method_names:
        per_subject = np.asarray([r["metrics"][name]["chamfer_l1_mm"] for r in rows])
        summaries[name] = {"subjects": len(per_subject), "meanChamferL1Mm": float(per_subject.mean()),
                           "medianChamferL1Mm": float(np.median(per_subject)), "p90ChamferL1Mm": float(np.quantile(per_subject, .9))}
    rng = np.random.default_rng(20261223)
    comparisons = {}
    for candidate, baseline in ((candidate_name, "Face Studio"), (candidate_name, "UVFaceFusion")):
        delta = np.asarray([r["metrics"][candidate]["chamfer_l1_mm"] - r["metrics"][baseline]["chamfer_l1_mm"] for r in rows])
        boot = delta[rng.integers(0, len(delta), size=(20_000, len(delta)))].mean(axis=1)
        comparisons[f"{candidate} minus {baseline}"] = {"meanDeltaMm": float(delta.mean()),
                                                         "ci95": [float(x) for x in np.quantile(boot, [.025, .975])],
                                                         "subjectsImproved": int((delta < 0).sum()),
                                                         "subjectsWorse": int((delta > 0).sum())}
    by_dataset = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        by_dataset[dataset] = {}
        subset = [r for r in rows if r["dataset"] == dataset]
        for name in method_names:
            by_dataset[dataset][name] = float(np.mean([r["metrics"][name]["chamfer_l1_mm"] for r in subset]))
    output = {"dataset": "MultiFace tracked neutral scan surfaces; three predeclared cohorts", "subjects": len(rows),
              "alpha": alpha, "blendGate": gate, "blendGateScale": gate_scale,
              "alphaSource": "blend gate, alpha and scale selected on AST-Face subject-held-out folds only",
              "surfaceProtocol": f"{SAMPLES} vertex samples per mesh, isotropic normalization, trimmed rigid ICP, symmetric Chamfer L1 in mm; same protocol for all methods",
              "templateProjectionDistanceCanonicalUnits": {"mean": float(mapping_distance.mean()), "median": float(np.median(mapping_distance)),
                                                              "p90": float(np.quantile(mapping_distance, .9)), "max": float(mapping_distance.max())},
              "meanBlendDisplacementMm": {"mean": float(np.mean([r["meanBlendDisplacementMm"] for r in rows])),
                                          "p90": float(np.quantile([r["meanBlendDisplacementMm"] for r in rows], .9)),
                                          "max": float(np.max([r["meanBlendDisplacementMm"] for r in rows]))},
              "summaries": summaries, "pairedComparisons": comparisons, "byDataset": by_dataset, "rows": rows}
    destination = DATA / "dense-benchmark/multiface-uv-surface-projection.json"
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(destination), "subjects": len(rows), "summaries": summaries,
                      "pairedComparisons": comparisons, "byDataset": by_dataset}, indent=2))


if __name__ == "__main__":
    main()
