"""Compare a shallow nonlinear endpoint head to ridge on the 9 real scan cases.

All preprocessing and target construction reuse the established set-invariant
endpoint protocol. Each outer test subject is excluded from normalization,
training, early stopping and tuning. The small sample is deliberate: this test
asks whether a small nonlinear head can beat the existing linear model without
using held-out identities.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.kernel_ridge import KernelRidge

import score_endpoint_offset_head as endpoint
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_endpoint_set_invariant import set_invariant_base


class SmallHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, width: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, width), nn.Tanh(), nn.Linear(width, out_dim))

    def forward(self, x):
        return self.net(x)


def fit_predict(x_train, y_train, x_test, width, weight_decay, seed):
    mean, scale = x_train.mean(0), x_train.std(0)
    scale[scale < 1e-8] = 1.0
    xtr = torch.tensor((x_train - mean) / scale, dtype=torch.float32)
    xte = torch.tensor((x_test - mean) / scale, dtype=torch.float32)
    target_mean = y_train.mean(0)
    target_scale = y_train.std(0)
    target_scale[target_scale < 1e-8] = 1.0
    ytr = torch.tensor((y_train - target_mean) / target_scale, dtype=torch.float32)
    torch.manual_seed(seed)
    model = SmallHead(x_train.shape[1], y_train.shape[1], width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=weight_decay)
    # Fixed epoch count is selected before outer-fold evaluation; no outer test
    # labels are consulted for stopping or model selection.
    for _ in range(160):
        optimizer.zero_grad(set_to_none=True)
        loss = ((model(xtr) - ytr) ** 2).mean()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return model(xte).numpy() * target_scale + target_mean


def fit_predict_krr(x_train, y_train, x_test, alpha, gamma):
    """RBF kernel ridge with training-fold-only scaling."""
    mean, scale = x_train.mean(0), x_train.std(0)
    scale[scale < 1e-8] = 1.0
    ztr, zte = (x_train - mean) / scale, (x_test - mean) / scale
    ymean, yscale = y_train.mean(0), y_train.std(0)
    yscale[yscale < 1e-8] = 1.0
    model = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma)
    model.fit(ztr, (y_train - ymean) / yscale)
    return model.predict(zte) * yscale + ymean


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda *args: set_invariant_base(*args)
    rows = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    x = np.asarray([row["feature"] for row in rows])
    y = np.asarray([row["target_delta"] for row in rows])
    truth = np.asarray([row["truth_ratio"] for row in rows])
    raw = np.asarray([row["raw"] for row in rows])

    candidates = [(width, decay) for width in (4, 8) for decay in (0.1, 1.0, 10.0)]
    results = {}
    for width, decay in candidates:
        predictions = np.zeros_like(y)
        for held in range(len(rows)):
            train = np.asarray([i for i in range(len(rows)) if i != held])
            predictions[held] = fit_predict(x[train], y[train], x[[held]], width, decay, 20261222 + held)[0]
        ratios = []
        for row, delta in zip(rows, predictions, strict=True):
            scale = np.linalg.norm(row["points"][2] - row["points"][3])
            pts = row["points"] + delta.reshape(4, 3) * scale
            ratios.append(np.linalg.norm(pts[0] - pts[1]) / np.linalg.norm(pts[2] - pts[3]))
        ratios = np.asarray(ratios)
        results[f"width={width},weight_decay={decay}"] = {
            "mape_percent": float(np.mean(np.abs(ratios / truth - 1) * 100)),
            "median_percent": float(np.median(np.abs(ratios / truth - 1) * 100)),
            "p90_percent": float(np.quantile(np.abs(ratios / truth - 1) * 100, .9)),
            "predictions": ratios.tolist(),
        }

    # Nested selection: choose width and decay using only the eight training
    # subjects in each outer fold, then refit on those eight and predict the
    # untouched outer subject. This is the primary estimate for a tuned MLP.
    nested_predictions = np.zeros_like(y)
    selected = []
    for held in range(len(rows)):
        outer_train = [i for i in range(len(rows)) if i != held]
        inner_scores = {}
        for width, decay in candidates:
            errors = []
            for inner in outer_train:
                train = np.asarray([i for i in outer_train if i != inner])
                pred_delta = fit_predict(x[train], y[train], x[[inner]], width, decay,
                                         20261222 + held * 100 + inner)[0]
                scale = np.linalg.norm(rows[inner]["points"][2] - rows[inner]["points"][3])
                pts = rows[inner]["points"] + pred_delta.reshape(4, 3) * scale
                ratio = np.linalg.norm(pts[0] - pts[1]) / np.linalg.norm(pts[2] - pts[3])
                errors.append(abs(ratio / truth[inner] - 1) * 100)
            inner_scores[(width, decay)] = float(np.mean(errors))
        width, decay = min(candidates, key=lambda c: inner_scores[c])
        selected.append({"held_out": str(rows[held]["subject"]), "width": width,
                         "weight_decay": decay, "inner_mape_percent": inner_scores[(width, decay)]})
        nested_predictions[held] = fit_predict(x[outer_train], y[outer_train], x[[held]],
                                               width, decay, 20261222 + held)[0]
    nested_ratios = []
    for row, delta in zip(rows, nested_predictions, strict=True):
        scale = np.linalg.norm(row["points"][2] - row["points"][3])
        pts = row["points"] + delta.reshape(4, 3) * scale
        nested_ratios.append(np.linalg.norm(pts[0] - pts[1]) / np.linalg.norm(pts[2] - pts[3]))
    nested_ratios = np.asarray(nested_ratios)

    # RBF kernel ridge is a compact nonlinear alternative suited to few labels.
    krr_candidates = [(alpha, gamma) for alpha in (0.01, 0.1, 1.0, 10.0)
                      for gamma in (0.001, 0.01, 0.1, 1.0)]
    krr_cv = {}
    krr_oof = {}
    for alpha, gamma in krr_candidates:
        pred = np.zeros_like(y)
        for held in range(len(rows)):
            train = np.asarray([i for i in range(len(rows)) if i != held])
            pred[held] = fit_predict_krr(x[train], y[train], x[[held]], alpha, gamma)[0]
        ratios_for = []
        for row, delta in zip(rows, pred, strict=True):
            scale = np.linalg.norm(row["points"][2] - row["points"][3])
            pts = row["points"] + delta.reshape(4, 3) * scale
            ratios_for.append(np.linalg.norm(pts[0] - pts[1]) / np.linalg.norm(pts[2] - pts[3]))
        ratios_for = np.asarray(ratios_for)
        krr_cv[(alpha, gamma)] = float(np.mean(np.abs(ratios_for / truth - 1) * 100))
        krr_oof[(alpha, gamma)] = ratios_for
    krr_alpha, krr_gamma = min(krr_candidates, key=lambda c: krr_cv[c])
    krr_nested = np.zeros_like(y)
    krr_selected = []
    for held in range(len(rows)):
        outer_train = [i for i in range(len(rows)) if i != held]
        inner_scores = {}
        for alpha, gamma in krr_candidates:
            errors = []
            for inner in outer_train:
                train = np.asarray([i for i in outer_train if i != inner])
                delta = fit_predict_krr(x[train], y[train], x[[inner]], alpha, gamma)[0]
                scale = np.linalg.norm(rows[inner]["points"][2] - rows[inner]["points"][3])
                pts = rows[inner]["points"] + delta.reshape(4, 3) * scale
                ratio = np.linalg.norm(pts[0] - pts[1]) / np.linalg.norm(pts[2] - pts[3])
                errors.append(abs(ratio / truth[inner] - 1) * 100)
            inner_scores[(alpha, gamma)] = float(np.mean(errors))
        alpha, gamma = min(krr_candidates, key=lambda c: inner_scores[c])
        krr_selected.append({"held_out": str(rows[held]["subject"]), "alpha": alpha, "gamma": gamma})
        krr_nested[held] = fit_predict_krr(x[outer_train], y[outer_train], x[[held]], alpha, gamma)[0]
    krr_nested_ratios = []
    for row, delta in zip(rows, krr_nested, strict=True):
        scale = np.linalg.norm(row["points"][2] - row["points"][3])
        pts = row["points"] + delta.reshape(4, 3) * scale
        krr_nested_ratios.append(np.linalg.norm(pts[0] - pts[1]) / np.linalg.norm(pts[2] - pts[3]))
    krr_nested_ratios = np.asarray(krr_nested_ratios)

    # Same leave-one-subject-out folds for ridge. No held-out target enters fit.
    ridge_ratio = np.zeros(len(rows))
    for held in range(len(rows)):
        train = np.asarray([i for i in range(len(rows)) if i != held])
        ridge_model = endpoint.ridge_fit(x[train], y[train], 0.1)
        ridge_ratio[held] = endpoint.corrected_ratios(ridge_model, [rows[held]])[0]
    nested_err = np.abs(nested_ratios / truth - 1) * 100
    ridge_err = np.abs(ridge_ratio / truth - 1) * 100
    raw_err = np.abs(raw / truth - 1) * 100
    blend_alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    blend_scores = {str(a): float(np.mean(np.abs(((1-a)*ridge_ratio + a*nested_ratios) / truth - 1) * 100))
                    for a in blend_alphas}
    chosen_blend_alpha = min(blend_alphas, key=lambda a: blend_scores[str(a)])
    rng = np.random.default_rng(20261222)
    boot_idx = rng.integers(0, len(rows), size=(20000, len(rows)))
    mlp_minus_ridge = (nested_err[boot_idx] - ridge_err[boot_idx]).mean(axis=1)
    mlp_minus_raw = (nested_err[boot_idx] - raw_err[boot_idx]).mean(axis=1)
    krr_err = np.abs(krr_nested_ratios / truth - 1) * 100
    krr_minus_ridge = (krr_err[boot_idx] - ridge_err[boot_idx]).mean(axis=1)
    raw_mape = float(np.mean(np.abs(raw / truth - 1) * 100))
    output = {
        "dataset": "available Multiface scan-defined endpoint cohort",
        "subjects": len(rows),
        "protocol": "leave-one-subject-out; fold-local feature/target scaling; fixed 160 epochs; no outer-fold tuning",
        "raw_uvfacefusion_mape_percent": raw_mape,
        "ridge_lambda_0.1_mape_percent": float(np.mean(np.abs(ridge_ratio / truth - 1) * 100)),
        "ridge_predictions": ridge_ratio.tolist(),
        "nested_mlp_mape_percent": float(np.mean(np.abs(nested_ratios / truth - 1) * 100)),
        "nested_mlp_minus_ridge_mean_pp": float(np.mean(nested_err - ridge_err)),
        "nested_mlp_minus_ridge_bootstrap_ci95_pp": [float(np.quantile(mlp_minus_ridge, .025)), float(np.quantile(mlp_minus_ridge, .975))],
        "nested_mlp_minus_raw_mean_pp": float(np.mean(nested_err - raw_err)),
        "nested_mlp_minus_raw_bootstrap_ci95_pp": [float(np.quantile(mlp_minus_raw, .025)), float(np.quantile(mlp_minus_raw, .975))],
        "nested_mlp_predictions": nested_ratios.tolist(),
        "nested_krr_mape_percent": float(krr_err.mean()),
        "nested_krr_predictions": krr_nested_ratios.tolist(),
        "nested_krr_minus_ridge_mean_pp": float(np.mean(krr_err - ridge_err)),
        "nested_krr_minus_ridge_bootstrap_ci95_pp": [float(np.quantile(krr_minus_ridge, .025)), float(np.quantile(krr_minus_ridge, .975))],
        "krr_best_non_nested_cv": {"alpha": krr_alpha, "gamma": krr_gamma, "mape_percent": krr_cv[(krr_alpha, krr_gamma)]},
        "nested_krr_selected_hyperparameters": krr_selected,
        "krr_candidate_loso_mape_percent": {f"alpha={a},gamma={g}": krr_cv[(a, g)] for a, g in krr_candidates},
        "truth_ratios": truth.tolist(),
        "ridge_mlp_blend_loso_mape_percent": blend_scores,
        "ridge_mlp_blend_selected_alpha": chosen_blend_alpha,
        "nested_selected_hyperparameters": selected,
        "mlp_candidates": results,
        "caveat": "Nine subjects are insufficient to establish broad neural generalization; this is a low-capacity overfit check.",
    }
    path = data / "endpoint-mlp-loso.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
