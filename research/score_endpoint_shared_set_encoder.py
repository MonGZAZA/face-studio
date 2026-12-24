"""Nested subject-held-out test of a shared per-view endpoint set encoder."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import score_endpoint_offset_head as endpoint
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_endpoint_set_invariant import set_invariant_base
from score_endpoint_mlp_loso import fit_predict


class SharedViewSetHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.view_encoder = nn.Sequential(nn.Linear(8, width), nn.Tanh())
        self.decoder = nn.Sequential(nn.Linear(width * 2 + 1, width), nn.Tanh(),
                                     nn.Linear(width, 12))

    def forward(self, views, log_ratio):
        encoded = self.view_encoder(views)
        pooled = torch.cat([encoded.mean(dim=1), encoded.max(dim=1).values, log_ratio], dim=1)
        return self.decoder(pooled)


def fit_predict_set(view_train, raw_train, y_train, view_test, raw_test,
                    width, decay, seed):
    mean = view_train.mean((0, 1))
    scale = view_train.std((0, 1)); scale[scale < 1e-8] = 1.0
    vtr = torch.tensor((view_train - mean) / scale, dtype=torch.float32)
    vte = torch.tensor((view_test - mean) / scale, dtype=torch.float32)
    rmean, rscale = float(np.mean(np.log(raw_train))), float(np.std(np.log(raw_train)))
    if rscale < 1e-8: rscale = 1.0
    rtr = torch.tensor(((np.log(raw_train) - rmean) / rscale).reshape(-1, 1), dtype=torch.float32)
    rte = torch.tensor(((np.log(raw_test) - rmean) / rscale).reshape(-1, 1), dtype=torch.float32)
    ymean, yscale = y_train.mean(0), y_train.std(0); yscale[yscale < 1e-8] = 1.0
    ytr = torch.tensor((y_train - ymean) / yscale, dtype=torch.float32)
    torch.manual_seed(seed)
    model = SharedViewSetHead(width)
    opt = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=decay)
    for _ in range(160):
        opt.zero_grad(set_to_none=True)
        pred = model(vtr, rtr)
        loss = ((pred - ytr) ** 2).mean()
        loss.backward(); opt.step()
    with torch.no_grad():
        out = model(vte, rte).numpy() * yscale + ymean
    # Bound each predicted coordinate correction to half the inter-eye span.
    return np.clip(out, -.5, .5)


def apply(rows, offsets):
    result = []
    for row, delta in zip(rows, offsets, strict=True):
        span = np.linalg.norm(row["points"][2] - row["points"][3])
        pts = row["points"] + delta.reshape(4, 3) * span
        result.append(np.linalg.norm(pts[0] - pts[1]) / np.linalg.norm(pts[2] - pts[3]))
    return np.asarray(result)


def main(root=Path("research-data")):
    data = Path(root); detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda *args: set_invariant_base(*args)
    rows = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    x = np.asarray([r["view_features"] for r in rows]); raw = np.asarray([r["raw"] for r in rows])
    y = np.asarray([r["target_delta"] for r in rows]); truth = np.asarray([r["truth_ratio"] for r in rows])
    candidates = [(w, d) for w in (4, 8) for d in (.1, 1., 10.)]
    # Outer LOOCV; architecture/decay selected using only inner subject folds.
    pred_delta = np.zeros_like(y); selected = []
    for held in range(len(rows)):
        outer = [i for i in range(len(rows)) if i != held]
        scores = {}
        for width, decay in candidates:
            errors = []
            for inner in outer:
                train = [i for i in outer if i != inner]
                delta = fit_predict_set(x[train], raw[train], y[train], x[[inner]], raw[[inner]],
                                        width, decay, 20261224 + held * 100 + inner)[0]
                ratio_hat = apply([rows[inner]], [delta])[0]
                errors.append(abs(ratio_hat / truth[inner] - 1) * 100)
            scores[(width, decay)] = float(np.mean(errors))
        width, decay = min(candidates, key=lambda c: scores[c])
        selected.append({"held_out": rows[held]["subject"], "width": width, "weight_decay": decay})
        pred_delta[held] = fit_predict_set(x[outer], raw[outer], y[outer], x[[held]], raw[[held]],
                                           width, decay, 20261224 + held)[0]
    pred = apply(rows, pred_delta)
    err = np.abs(pred / truth - 1) * 100
    ridge = np.zeros(len(rows))
    for held in range(len(rows)):
        train = [i for i in range(len(rows)) if i != held]
        m = endpoint.ridge_fit(np.asarray([rows[i]["feature"] for i in train]), y[train], .1)
        ridge[held] = endpoint.corrected_ratios(m, [rows[held]])[0]
    ridge_err = np.abs(ridge / truth - 1) * 100
    rng = np.random.default_rng(20261224)
    idx = rng.integers(len(rows), size=(20000, len(rows)))
    boot = (err[idx] - ridge_err[idx]).mean(1)
    pan_rows = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    pan_x = np.asarray([r["view_features"] for r in pan_rows]); pan_raw = np.asarray([r["raw"] for r in pan_rows])
    # Width 4 / decay 1 was the most frequently selected setting in the
    # Multiface-only nested inner folds. Pan Shot is used only for scoring.
    pan_delta = fit_predict_set(x, raw, y, pan_x, pan_raw, 4, 1.0, 20261224)
    pan_pred = apply(pan_rows, pan_delta)
    pan_truth = np.asarray([r["truth_ratio"] for r in pan_rows])
    pan_ridge_model = endpoint.ridge_fit(np.asarray([r["feature"] for r in rows]), y, .1)
    pan_ridge = endpoint.corrected_ratios(pan_ridge_model, pan_rows)
    pan_original_table = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    pan_original = np.asarray([pan_original_table[r["subject"]]["predictions"]["Original Face Studio"] for r in pan_rows])
    pan_preds = {"set_encoder": pan_pred, "ridge": pan_ridge,
                 "original_face_studio": pan_original,
                 "raw_uvfacefusion": np.asarray([r["raw"] for r in pan_rows])}
    pan_errors = {k: np.abs(v / pan_truth - 1) * 100 for k, v in pan_preds.items()}
    out = {"dataset": "Multiface scan-defined endpoint cohort", "n_subjects": len(rows),
           "protocol": "nested leave-one-subject-out; fold-local scaling; shared view encoder; mean/max pooling; bounded offsets",
           "set_encoder_mape_percent": float(err.mean()), "set_encoder_median_percent": float(np.median(err)),
           "set_encoder_p90_percent": float(np.quantile(err, .9)), "ridge_lambda_0.1_mape_percent": float(ridge_err.mean()),
           "set_encoder_minus_ridge_mean_pp": float(np.mean(err-ridge_err)),
           "set_encoder_minus_ridge_bootstrap_ci95_pp": [float(np.quantile(boot,.025)), float(np.quantile(boot,.975))],
           "selected_by_outer_fold": selected, "predictions": pred.tolist(), "truth": truth.tolist(),
           "pan_shot_external": {"subjects": [r["subject"] for r in pan_rows],
               "n": len(pan_rows), "setting": {"width": 4, "weight_decay": 1.0},
               "mape_percent": {k: float(v.mean()) for k, v in pan_errors.items()},
               "median_percent": {k: float(np.median(v)) for k, v in pan_errors.items()},
               "p90_percent": {k: float(np.quantile(v, .9)) for k, v in pan_errors.items()},
               "predictions": {k: v.tolist() for k, v in pan_preds.items()}, "truth": pan_truth.tolist()},
           "ridge_predictions": ridge.tolist(), "caveat": "Nine subjects; no claim of broad generalization."}
    (data / "endpoint-shared-set-encoder-loso.json").write_text(json.dumps(out, indent=2)+"\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__": main()
