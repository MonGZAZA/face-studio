"""Subject-disjoint AST-Face CV for a graph residual refiner.

Unlike the RealDense transfer experiment, this script trains only on the AST
training identities in each fold and evaluates the held-out identities. It is
an internal baseline for whether the graph architecture can improve Face
Studio's raw mesh before any external-domain claim is made.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from train_counterfactual_graph_refiner import GraphRefiner, adjacency_from_triangles, topology_guard

ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / "research-data"; N = 468
ALIGNMENT = [33, 133, 263, 362, 129, 358, 1]; ALA_R, ALA_L, EYE_R, EYE_L = 129, 358, 133, 362
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def rigid_align(pred, ref):
    x, y = pred[ALIGNMENT], ref[ALIGNMENT]; cx, cy = x.mean(0), y.mean(0)
    u, _, vt = np.linalg.svd((x - cx).T @ (y - cy)); r = vt.T @ u.T
    if np.linalg.det(r) < 0: vt[-1] *= -1; r = vt.T @ u.T
    return (pred - cx) @ r + cy

def ratio(mesh): return float(np.linalg.norm(mesh[ALA_R] - mesh[ALA_L]) / np.linalg.norm(mesh[EYE_R] - mesh[EYE_L]))

def score(pred, ref):
    aligned = rigid_align(pred, ref); return {"ratioApePercent": abs(ratio(aligned) / ratio(ref) - 1) * 100,
        "vertexRmseMm": float(np.sqrt(np.mean(np.sum((aligned - ref) ** 2, axis=1))) * 10)}

def paired_delta(raw, refined, key, seed=2719, repetitions=10000):
    delta = np.asarray([b[key] - a[key] for a, b in zip(raw, refined)], dtype=np.float64)
    rng = np.random.default_rng(seed); draws = rng.integers(0, len(delta), size=(repetitions, len(delta)))
    means = delta[draws].mean(1)
    return {"meanDelta": float(delta.mean()), "ci95Low": float(np.quantile(means, .025)),
            "ci95High": float(np.quantile(means, .975)), "nImproved": int(np.sum(delta < 0))}

def train(x, y, adjacency, seed):
    torch.manual_seed(seed); np.random.seed(seed); model = GraphRefiner(adjacency.to(DEVICE), hidden=48).to(DEVICE)
    xx, yy = torch.from_numpy(x).to(DEVICE), torch.from_numpy(y).to(DEVICE); opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    model.train()
    for _ in range(35):
        pred = model(xx); mse = ((pred - yy) ** 2).mean((1, 2)); smooth = ((model.propagate(pred) - pred) ** 2).mean((1, 2)); loss = (mse + .05 * smooth).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return model

def main():
    rows = json.loads((DATA / "five-view-mesh-predictions.json").read_text())['rows']; truth = np.fromfile(DATA / "ast-face" / "registered.f32", dtype=np.float32).reshape(-1, N, 3)
    meshes = np.asarray([r['currentFiveViewFusion'] for r in rows], dtype=np.float32).reshape(-1, N, 3); targets = truth[[int(r['subject']) for r in rows]]
    checkpoint = torch.load(DATA / "realdenseface-counterfactual-graph-refiner.pt", map_location="cpu", weights_only=True); triangles = np.asarray(checkpoint['triangles'], dtype=np.int64); adjacency = adjacency_from_triangles(triangles)
    outputs = []; raw_all = []; refined_all = []
    for fold in range(7):
        test = np.array([i for i, r in enumerate(rows) if int(r['subject']) % 7 == fold]); train_idx = np.setdiff1d(np.arange(len(rows)), test)
        model = train(meshes[train_idx], targets[train_idx] - meshes[train_idx], adjacency, 2718 + fold); model.eval()
        with torch.no_grad(): deltas = model(torch.from_numpy(meshes[test]).to(DEVICE)).cpu().numpy()
        for local, idx in enumerate(test):
            base, ref = meshes[idx], targets[idx]; proposal = base + deltas[local]; guarded, scale, quality = topology_guard(base, proposal, triangles)
            raw, refined = score(base, ref), score(guarded, ref); raw_all.append(raw); refined_all.append(refined)
            outputs.append({"subject": int(rows[idx]['subject']), "fold": fold, "raw": raw, "graphRefined": refined,
                            "graphMesh": guarded.reshape(-1).tolist(), "topologyScale": float(scale), "topology": quality})
    def avg(key, values): return float(np.mean([v[key] for v in values]))
    report = {"protocol": "AST-Face five-view raw fusion; 7 subject-disjoint folds; graph trained only on each fold's training identities", "device": DEVICE, "subjects": len(rows), "raw": {"ratioApePercent": avg('ratioApePercent', raw_all), "vertexRmseMm": avg('vertexRmseMm', raw_all)}, "graphRefined": {"ratioApePercent": avg('ratioApePercent', refined_all), "vertexRmseMm": avg('vertexRmseMm', refined_all)}, "ratioGainPp": avg('ratioApePercent', raw_all) - avg('ratioApePercent', refined_all), "geometryGainMm": avg('vertexRmseMm', raw_all) - avg('vertexRmseMm', refined_all), "pairedDeltaGraphMinusRaw": {"ratioApePercent": paired_delta(raw_all, refined_all, 'ratioApePercent'), "vertexRmseMm": paired_delta(raw_all, refined_all, 'vertexRmseMm')}, "topologyFailures": int(sum(x['topology']['flips'] for x in outputs)), "rows": outputs}
    out = DATA / "ast-face-graph-refiner-cv.json"; out.write_text(json.dumps(report, indent=2) + "\n"); print(json.dumps(report, indent=2)); print(out)

if __name__ == '__main__': main()
