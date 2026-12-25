"""Train a small topology-aware graph residual refiner for the five-photo model.

The graph is the frozen 468-point Face Studio template.  Each training example
is a strict five-photo candidate mesh.  The network predicts the scan-minus-
candidate vertex residual from the candidate mesh only.  A separate locked
ExtraTrees utility selector chooses the candidate at inference; the scan is
never a feature and the validation identities are never used for training or
hyperparameter choice.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_counterfactual_view_selector import (
    DATA, TARGETS, TRAIN, VALID, TRAIN_LM, VALID_LM, build_rows, fit_model,
    mesh_ratio, select_and_score,
)
from train_counterfactual_mesh_refiner import rmse_mm, ratio_ape, topology_guard

ROOT = Path(__file__).resolve().parents[1]
MESHES = DATA / "realdenseface-face-studio-meshes.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class GraphRefiner(nn.Module):
    def __init__(self, adjacency: torch.Tensor, hidden: int = 48):
        super().__init__()
        self.register_buffer("adjacency", adjacency)
        self.in_proj = nn.Linear(3, hidden)
        self.mid_proj = nn.Linear(hidden, hidden)
        self.out_proj = nn.Linear(hidden, 3)
        self.norm = nn.LayerNorm(hidden)

    def propagate(self, x):
        return torch.einsum("ij,bjk->bik", self.adjacency, x)

    def forward(self, x):
        h = torch.relu(self.in_proj(x))
        h = self.norm(h + torch.relu(self.mid_proj(self.propagate(h))))
        h = self.propagate(h)
        return self.out_proj(torch.relu(h))


def load_mesh_rows(doc, targets):
    split = "train" if "train" in doc["datasets"] else "validation"
    meshes, residuals, groups, ids = [], [], [], []
    for subject in doc["datasets"][split]["rows"]:
        sid = int(subject["subject"])
        target = np.asarray(targets[str(sid)]["targetPositionsCm"], float).reshape(-1, 3)
        for candidate in subject["predictions"]:
            mesh = np.asarray(candidate["positionsCm"], float).reshape(-1, 3)
            meshes.append(mesh); residuals.append(target - mesh); groups.append(sid); ids.append(candidate["id"])
    return np.asarray(meshes, dtype=np.float32), np.asarray(residuals, dtype=np.float32), np.asarray(groups), ids


def adjacency_from_triangles(triangles, n=468):
    a = np.zeros((n, n), dtype=np.float32)
    for x, y, z in np.asarray(triangles, dtype=np.int64):
        for i, j in ((x, y), (y, z), (z, x)):
            a[i, j] = a[j, i] = 1.0
    a += np.eye(n, dtype=np.float32)
    a /= np.maximum(a.sum(axis=1, keepdims=True), 1.0)
    return torch.from_numpy(a)


def train_model(meshes, residuals, groups, adjacency, epochs=35, seed=20261218):
    torch.manual_seed(seed); np.random.seed(seed)
    model = GraphRefiner(adjacency.to(DEVICE)).to(DEVICE)
    x = torch.from_numpy(meshes).to(DEVICE); y = torch.from_numpy(residuals).to(DEVICE)
    # Subject-balanced sample weights prevent the 31 counterfactuals of one
    # identity from dominating the loss.
    counts = {s: int(np.sum(groups == s)) for s in set(groups)}
    weights = torch.tensor([1.0 / counts[s] for s in groups], dtype=torch.float32, device=DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(x, y, weights), batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    model.train()
    for _ in range(epochs):
        for batch_x, batch_y, batch_w in loader:
            pred = model(batch_x)
            mse = ((pred - batch_y) ** 2).mean(dim=(1, 2))
            # Local smoothness regularizer over the graph; it is topology-aware
            # but uses no reference geometry at inference.
            smooth = ((model.propagate(pred) - pred) ** 2).mean(dim=(1, 2))
            loss = (batch_w * (mse + 0.05 * smooth)).sum() / batch_w.sum()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return model


def predict(model, meshes):
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(meshes.astype(np.float32)).to(DEVICE)).cpu().numpy()


def main():
    target_doc = json.loads(TARGETS.read_text()); tr_targets = {str(r["subject"]): r for r in target_doc["datasets"]["train"]["rows"]}; va_targets = {str(r["subject"]): r for r in target_doc["datasets"]["validation"]["rows"]}
    train_doc = json.loads(TRAIN.read_text()); valid_doc = json.loads(VALID.read_text())
    tr_mesh, tr_res, tr_groups, _ = load_mesh_rows(train_doc, tr_targets); va_mesh, va_res, va_groups, va_ids = load_mesh_rows(valid_doc, va_targets)
    triangles = np.asarray(json.loads(MESHES.read_text())["triangles"], dtype=np.int64).reshape(-1, 3)
    adjacency = adjacency_from_triangles(triangles)
    model = train_model(tr_mesh, tr_res, tr_groups, adjacency)
    checkpoint = DATA / "realdenseface-counterfactual-graph-refiner.pt"
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "hidden": 48, "vertex_count": 468, "triangles": triangles.tolist(),
                "training_subjects": int(len(set(tr_groups))), "epochs": 35,
                "seed": 20261218, "coordinate_unit": "cm"}, checkpoint)

    # Lock the utility selector from the training fold.
    tr_lm = {(int(r["subject"]), int(r["view"])): r for r in json.loads(TRAIN_LM.read_text())["rows"] if r["detected"]}; va_lm = {(int(r["subject"]), int(r["view"])): r for r in json.loads(VALID_LM.read_text())["rows"] if r["detected"]}
    fx, fyr, _, fg, fids, _ = build_rows(train_doc, tr_targets, tr_lm); vx, vyr, _, vg, vids, _ = build_rows(valid_doc, va_targets, va_lm)
    selector = fit_model("extra_trees"); selector.fit(fx, fyr); selected = select_and_score(selector.predict(vx), vyr, vg, vids)
    predicted_residuals = predict(model, va_mesh)
    triangles = np.asarray(triangles)
    rows = []; raw_ratio = []; refined_ratio = []; raw_geom = []; refined_geom = []
    for sid, idx in selected.items():
        base = va_mesh[idx]; target = np.asarray(va_targets[str(sid)]["targetPositionsCm"], float).reshape(-1, 3)
        ref = next(float(r["referenceRatio"]) for r in valid_doc["datasets"]["validation"]["rows"] if int(r["subject"]) == sid)
        proposed = base + predicted_residuals[idx]
        guarded, scale, quality = topology_guard(base, proposed, triangles)
        raw_ratio.append(ratio_ape(base, ref)); refined_ratio.append(ratio_ape(guarded, ref)); raw_geom.append(rmse_mm(base, target)); refined_geom.append(rmse_mm(guarded, target))
        rows.append({"subject": int(sid), "candidate": vids[idx], "rawRatioApePercent": raw_ratio[-1], "refinedRatioApePercent": refined_ratio[-1], "rawGeometryRmseMm": raw_geom[-1], "refinedGeometryRmseMm": refined_geom[-1], "topologyScale": scale, "topology": quality})
    report = {"protocol": "Graph residual refiner trained on 232 identities; locked ExtraTrees view selector; input-only topology guard; 11 unseen validation identities", "device": DEVICE, "epochs": 35, "subjects": len(rows), "rows": rows, "rawRatioApePercent": float(np.mean(raw_ratio)), "refinedRatioApePercent": float(np.mean(refined_ratio)), "ratioGainPp": float(np.mean(raw_ratio) - np.mean(refined_ratio)), "rawGeometryRmseMm": float(np.mean(raw_geom)), "refinedGeometryRmseMm": float(np.mean(refined_geom)), "geometryGainMm": float(np.mean(raw_geom) - np.mean(refined_geom)), "topologyFailures": int(sum(r["topology"]["flips"] for r in rows)), "topologyScaleMin": float(min(r["topologyScale"] for r in rows))}
    report["checkpoint"] = str(checkpoint.relative_to(ROOT))
    out = DATA / "realdenseface-counterfactual-graph-refiner-results.json"; out.write_text(json.dumps(report, indent=2) + "\n"); print(json.dumps(report, indent=2)); print(out); print(checkpoint)


if __name__ == "__main__": main()
