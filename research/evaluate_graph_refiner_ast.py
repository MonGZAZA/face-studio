"""Evaluate the frozen RealDense graph refiner on the same AST-Face meshes.

This is a transfer test: the refiner is not retrained or calibrated on AST-Face.
It consumes the exact five-view Face Studio meshes saved by the existing mesh
benchmark and scores the 96 subjects that have all five detector views.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from apply_counterfactual_graph_refiner import refine

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
N = 468
ALIGNMENT = [33, 133, 263, 362, 129, 358, 1]
ALA_R, ALA_L, EYE_R, EYE_L = 129, 358, 133, 362

def rigid_align(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    x = pred[ALIGNMENT]
    y = ref[ALIGNMENT]
    cx, cy = x.mean(axis=0), y.mean(axis=0)
    h = (x - cx).T @ (y - cy)
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = vt.T @ u.T
    return (pred - cx) @ r + cy

def ratio(mesh: np.ndarray) -> float:
    return float(np.linalg.norm(mesh[ALA_R] - mesh[ALA_L]) / np.linalg.norm(mesh[EYE_R] - mesh[EYE_L]))

def score(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    aligned = rigid_align(pred, ref)
    return {
        "ratio": ratio(aligned),
        "ratioApePercent": abs(ratio(aligned) / ratio(ref) - 1) * 100,
        "vertexRmseMm": float(np.sqrt(np.mean(np.sum((aligned - ref) ** 2, axis=1))) * 10),
    }

def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}

def paired_bootstrap_delta(raw: list[dict[str, float]], refined: list[dict[str, float]], key: str,
                          seed: int = 2719, repetitions: int = 10000) -> dict[str, float]:
    delta = np.asarray([b[key] - a[key] for a, b in zip(raw, refined)], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(delta), size=(repetitions, len(delta)))
    means = delta[draws].mean(axis=1)
    return {"meanDelta": float(delta.mean()), "ci95Low": float(np.quantile(means, 0.025)),
            "ci95High": float(np.quantile(means, 0.975)), "nImproved": int(np.sum(delta < 0))}

def main() -> None:
    predictions = json.loads((DATA / "five-view-mesh-predictions.json").read_text())['rows']
    truth = np.fromfile(DATA / "ast-face" / "registered.f32", dtype=np.float32).reshape(-1, N, 3)
    methods = ["currentFiveViewFusion", "heldOutShapeCorrection", "ratioCalibratedMeshCorrection", "stackedRatioMeshCorrection"]
    output: dict[str, object] = {"protocol": "RealDense-trained graph refiner transferred without AST-Face fitting", "subjects": len(predictions), "methods": {}}
    for method in methods:
        meshes = np.asarray([row[method] for row in predictions], dtype=np.float32).reshape(-1, N, 3)
        refined = refine(meshes)['outputs']
        raw_scores, graph_scores = [], []
        for row, item in zip(predictions, refined):
            ref = truth[int(row['subject'])]
            raw_scores.append(score(meshes[len(raw_scores)], ref))
            graph_scores.append(score(np.asarray(item['guarded'], dtype=np.float32), ref))
        raw_summary, graph_summary = summarize(raw_scores), summarize(graph_scores)
        output['methods'][method] = {"raw": raw_summary, "graphRefined": graph_summary,
                                     "ratioGainPp": summarize(raw_scores)['ratioApePercent'] - summarize(graph_scores)['ratioApePercent'],
                                     "geometryGainMm": summarize(raw_scores)['vertexRmseMm'] - summarize(graph_scores)['vertexRmseMm'],
                                     "pairedDeltaGraphMinusRaw": {
                                         "ratioApePercent": paired_bootstrap_delta(raw_scores, graph_scores, 'ratioApePercent'),
                                         "vertexRmseMm": paired_bootstrap_delta(raw_scores, graph_scores, 'vertexRmseMm'),
                                     }}
    out = DATA / "ast-face-graph-refiner-transfer.json"
    out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
    print(out)

if __name__ == "__main__":
    main()
