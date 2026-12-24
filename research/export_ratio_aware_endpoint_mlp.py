"""Train/export the frozen five-seed ratio-aware endpoint MLP for app parity."""
import json
from pathlib import Path

import numpy as np
import torch

import score_endpoint_offset_head as endpoint
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_endpoint_mlp_loso import SmallHead
from score_endpoint_set_invariant import set_invariant_base
from score_endpoint_ratio_loss import apply, fit_predict


def train_member(x, y, rows, ratio_weight, seed):
    xmean = x.mean(0)
    xscale = x.std(0)
    xscale[xscale < 1e-8] = 1.0
    ymean = y.mean(0)
    yscale = y.std(0)
    yscale[yscale < 1e-8] = 1.0
    xt = torch.tensor((x - xmean) / xscale, dtype=torch.float32)
    yt = torch.tensor((y - ymean) / yscale, dtype=torch.float32)
    base_points = torch.tensor(np.asarray([row["points"] for row in rows]), dtype=torch.float32)
    eye = torch.tensor(np.asarray([np.linalg.norm(row["points"][2] - row["points"][3]) for row in rows]), dtype=torch.float32)
    truth = torch.tensor(np.asarray([row["truth_ratio"] for row in rows]), dtype=torch.float32)
    torch.manual_seed(seed)
    model = SmallHead(x.shape[1], y.shape[1], 8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1.0)
    for _ in range(160):
        optimizer.zero_grad(set_to_none=True)
        normalized = model(xt)
        endpoint_loss = ((normalized - yt) ** 2).mean()
        delta = (normalized * torch.tensor(yscale, dtype=torch.float32) + torch.tensor(ymean, dtype=torch.float32)).reshape(-1, 4, 3)
        pts = base_points + delta * eye[:, None, None]
        ratio = torch.linalg.vector_norm(pts[:, 0] - pts[:, 1], dim=1) / torch.clamp(
            torch.linalg.vector_norm(pts[:, 2] - pts[:, 3], dim=1), min=1e-6)
        error = torch.log(torch.clamp(ratio, min=1e-6)) - torch.log(torch.clamp(truth, min=1e-6))
        ratio_loss = torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error), beta=0.05)
        loss = endpoint_loss + ratio_weight * ratio_loss
        loss.backward()
        optimizer.step()
    first, last = model.net[0], model.net[2]
    return {
        "featureMean": xmean.tolist(), "featureScale": xscale.tolist(),
        "targetMean": ymean.tolist(), "targetScale": yscale.tolist(),
        "hiddenWeights": first.weight.detach().cpu().numpy().tolist(),
        "hiddenBias": first.bias.detach().cpu().numpy().tolist(),
        "outputWeights": last.weight.detach().cpu().numpy().tolist(),
        "outputBias": last.bias.detach().cpu().numpy().tolist(),
    }


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda *args: set_invariant_base(*args)
    train_rows = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    test_rows = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    x = np.asarray([row["feature"] for row in train_rows])
    y = np.asarray([row["target_delta"] for row in train_rows])
    x_test = np.asarray([row["feature"] for row in test_rows])
    members = [train_member(x, y, train_rows, 10.0, seed) for seed in range(20261227, 20261232)]
    predictions = []
    for seed in range(20261227, 20261232):
        delta = fit_predict(x, y, train_rows, x_test, 8, 1.0, 10.0, seed)
        predictions.append(apply(test_rows, delta))
    mean_prediction = np.mean(np.asarray(predictions), axis=0)
    truth = np.asarray([row["truth_ratio"] for row in test_rows])
    errors = np.abs(mean_prediction / truth - 1.0) * 100.0
    checkpoint = {
        "architecture": "53 -> 8 tanh -> 12; ratio-aware endpoint correction",
        "training_dataset": "Multiface scan-defined endpoint cohort",
        "training_subjects": [row["subject"] for row in train_rows],
        "training_ratio_weight": 10.0,
        "weight_decay": 1.0,
        "learning_rate": 0.01,
        "epochs": 160,
        "seeds": list(range(20261227, 20261232)),
        "members": members,
        "pan_subjects": [row["subject"] for row in test_rows],
        "pan_features": x_test.tolist(),
        "pan_initial_endpoints": [row["points"].tolist() for row in test_rows],
        "pan_predictions_by_seed": np.asarray(predictions).tolist(),
        "pan_mean_prediction": mean_prediction.tolist(),
        "pan_truth": truth.tolist(),
        "pan_mean_prediction_mape_percent": float(errors.mean()),
        "note": "Research-only checkpoint trained on nine scan subjects; not approved as a production model.",
    }
    out = data / "ratio-aware-endpoint-mlp-checkpoint.json"
    out.write_text(json.dumps(checkpoint, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: checkpoint[key] for key in (
        "architecture", "training_subjects", "seeds", "pan_subjects", "pan_mean_prediction_mape_percent")}, indent=2))


if __name__ == "__main__":
    main()
