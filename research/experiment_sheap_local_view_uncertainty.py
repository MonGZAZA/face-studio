"""Gate the SHeaP prior per vertex using cross-view shape disagreement."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from dense_ply_io import read_ply
from experiment_sheap_vertex_blend import error, load_rows
from fit_sheap_shape_calibration import fit_predict
from run_mica_multiface import MICA_CHECKPOINT_SHA256, file_hash
from score_dense_benchmark import measure, reference_anchors


def main() -> None:
    data = Path("research-data")
    rows, faces, anchors, validation_ratios = load_rows()
    shape_data = json.loads((data / "sheap-realdenseface-shape-codes.json").read_text(encoding="utf-8"))
    calibration = json.loads((data / "sheap-realdenseface-shape-calibration.json").read_text(encoding="utf-8"))
    shape_rows = {split: {r["subject"]: r for r in shape_data["splits"][split]}
                  for split in ("train", "validation")}
    train_shape = list(shape_data["splits"]["train"])
    x = np.asarray([r["mean_shape_code"] for r in train_shape], dtype=np.float64)
    y = np.asarray([r["aligned_scan_shape_code"] for r in train_shape], dtype=np.float64)
    alpha_ridge = float(calibration["training"]["selected_alpha_final"])
    transfer = np.load(data / "sheap-uvfacefusion-transfer.npz", allow_pickle=False)
    coarse_ids, bary = transfer["coarse_ids"], transfer["barycentric"]
    affine, offset = transfer["affine"], transfer["offset"]
    asset = data / "UVFaceFusion" / "assets"
    template, _ = read_ply(asset / "canonical_mesh_flame.ply")
    mica_path = data / "dense-weights" / "mica.tar"
    if file_hash(mica_path) != MICA_CHECKPOINT_SHA256:
        raise ValueError("Unexpected MICA FLAME decoder checkpoint")
    allowed = [(np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray,
               np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType,
               np.dtypes.Int64DType, np.dtypes.Int32DType]
    with torch.serialization.safe_globals(allowed):
        flame = torch.load(mica_path, map_location="cpu", weights_only=True)["flameModel"]
    coarse = flame["generator.v_template"].float().numpy()
    basis = flame["generator.shapedirs"][:, :, :300].float().numpy()

    def decoded_prior(code):
        pred = coarse + np.einsum("vcs,s->vc", basis, code)
        base = coarse
        projected = np.einsum("ij,ijk->ik", bary, (pred @ affine + offset)[coarse_ids])
        neutral = np.einsum("ij,ijk->ik", bary, (base @ affine + offset)[coarse_ids])
        return template + projected - neutral

    row_index = {split: {r["subject"]: r for r in rows[split]} for split in rows}
    train_uncertainty, train_prior = {}, {}
    groups = sorted({int(r["subject"]) % 5 for r in train_shape})
    for fold in groups:
        fit_ids = [i for i, r in enumerate(train_shape) if int(r["subject"]) % 5 != fold]
        held = [r for r in train_shape if int(r["subject"]) % 5 == fold]
        for shape_row in held:
            views = np.asarray(shape_row["per_view_shape_codes"], dtype=np.float64)
            pred_codes = fit_predict(x[fit_ids], y[fit_ids], views, alpha_ridge)
            view_priors = np.asarray([decoded_prior(code) for code in pred_codes])
            sid = shape_row["subject"]
            train_prior[sid] = view_priors.mean(axis=0)
            train_uncertainty[sid] = np.linalg.norm(view_priors.std(axis=0), axis=1)
        print(f"built OOF local uncertainty for fold {fold}", flush=True)

    val_uncertainty, val_prior = {}, {}
    for shape_row in shape_data["splits"]["validation"]:
        views = np.asarray(shape_row["per_view_shape_codes"], dtype=np.float64)
        pred_codes = fit_predict(x, y, views, alpha_ridge)
        view_priors = np.asarray([decoded_prior(code) for code in pred_codes])
        sid = shape_row["subject"]
        val_prior[sid] = view_priors.mean(axis=0)
        val_uncertainty[sid] = np.linalg.norm(view_priors.std(axis=0), axis=1)

    scale = np.median(np.stack(list(train_uncertainty.values())), axis=0)
    scale = np.maximum(scale, 1e-8)
    train_u = {sid: u / scale for sid, u in train_uncertainty.items()}
    val_u = {sid: u / scale for sid, u in val_uncertainty.items()}
    lambdas = (0., .05, .1, .2, .4, .8, 1.6)
    cv = []
    for lam in lambdas:
        errors = []
        flips = 0
        for row in rows["train"]:
            sid = row["subject"]
            alpha_v = .25 * np.exp(-lam * train_u[sid])
            pred = row["fusion"] + alpha_v[:, None] * (train_prior[sid] - row["fusion"])
            errors.append(error(pred, row["target"]))
        cv.append({"lambda": lam, "mean_surface_mm": float(np.mean(errors))})
    selected = min(cv, key=lambda r: r["mean_surface_mm"])["lambda"]
    validation = []
    for row in rows["validation"]:
        sid = row["subject"]
        alpha_v = .25 * np.exp(-selected * val_u[sid])
        gated = row["fusion"] + alpha_v[:, None] * (val_prior[sid] - row["fusion"])
        global_mesh = row["fusion"] + .25 * (row["prior"] - row["fusion"])
        truth = float(validation_ratios[sid]["ratio"])
        gated_ratio = float(measure(gated, anchors)[0])
        global_ratio = float(measure(global_mesh, anchors)[0])
        validation.append({"subject": sid, "gate_surface_mm": error(gated, row["target"]),
                           "global_surface_mm": error(global_mesh, row["target"]),
                           "gate_ratio_mape_percent": abs(gated_ratio / truth - 1) * 100,
                           "global_ratio_mape_percent": abs(global_ratio / truth - 1) * 100,
                           "mean_gate_alpha": float(alpha_v.mean()),
                           "max_gate_alpha": float(alpha_v.max())})
    surface_delta = np.asarray([r["gate_surface_mm"] - r["global_surface_mm"] for r in validation])
    ratio_delta = np.asarray([r["gate_ratio_mape_percent"] - r["global_ratio_mape_percent"] for r in validation])
    rng = np.random.default_rng(20271231)
    indices = rng.integers(0, len(validation), size=(20000, len(validation)))
    report = {"method": "per-vertex exp gate on global alpha 0.25 using cross-view dispersion of per-view scan-calibrated shape priors",
              "uncertainty_scale": "per-vertex median training OOF RMS displacement disagreement across subjects",
              "training_cv": cv, "selected_lambda": selected,
              "validation": {"gate_surface_mean_mm": float(np.mean([r["gate_surface_mm"] for r in validation])),
                             "global_surface_mean_mm": float(np.mean([r["global_surface_mm"] for r in validation])),
                             "surface_delta_mm": float(surface_delta.mean()),
                             "surface_delta_ci_mm": np.quantile(surface_delta[indices].mean(axis=1), [.025, .975]).tolist(),
                             "subjects_surface_improved": int((surface_delta < 0).sum()),
                             "gate_ratio_mape_percent": float(np.mean([r["gate_ratio_mape_percent"] for r in validation])),
                             "global_ratio_mape_percent": float(np.mean([r["global_ratio_mape_percent"] for r in validation])),
                             "ratio_delta_pp": float(ratio_delta.mean()),
                             "ratio_delta_ci_pp": np.quantile(ratio_delta[indices].mean(axis=1), [.025, .975]).tolist(),
                             "per_subject": validation}}
    output = data / "sheap-local-view-uncertainty-gate.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "validation"} |
                     {"validation": {k: v for k, v in report["validation"].items() if k != "per_subject"}}, indent=2))


if __name__ == "__main__":
    main()
