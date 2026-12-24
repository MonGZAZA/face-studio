"""Subject-held-out test of a smooth per-vertex SHeaP/UVFaceFusion blend."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from dense_ply_io import read_ply
from run_mica_multiface import MICA_CHECKPOINT_SHA256, file_hash
from score_dense_benchmark import reference_anchors
from score_dense_benchmark import measure


def align_transform(prediction: np.ndarray, target: np.ndarray):
    x, y = np.asarray(prediction, dtype=np.float64), np.asarray(target, dtype=np.float64)
    xc, yc = x.mean(0), y.mean(0)
    xx, yy = x - xc, y - yc
    u, singular, vt = np.linalg.svd(xx.T @ yy)
    sign = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        sign[-1] = -1
    rotation = u @ np.diag(sign) @ vt
    scale = float(np.sum(singular * sign) / np.sum(xx * xx))
    translation = yc - scale * xc @ rotation
    return scale, rotation, translation


def apply_transform(points: np.ndarray, transform) -> np.ndarray:
    scale, rotation, translation = transform
    return scale * np.asarray(points) @ rotation + translation


def error(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.linalg.norm(apply_transform(prediction, align_transform(prediction, target)) - target, axis=1).mean())


def graph_smooth(values: np.ndarray, faces: np.ndarray, amount: float, steps: int) -> np.ndarray:
    if not amount or not steps:
        return values
    neighbors = [set() for _ in range(len(values))]
    for a, b, c in faces:
        neighbors[a].update((int(b), int(c)))
        neighbors[b].update((int(a), int(c)))
        neighbors[c].update((int(a), int(b)))
    idx = [np.asarray(sorted(n), dtype=np.int64) for n in neighbors]
    result = values.copy()
    for _ in range(steps):
        mean = np.asarray([result[n].mean() if len(n) else result[i] for i, n in enumerate(idx)])
        result = (1 - amount) * result + amount * mean
    return result


def fit_alpha(rows, shrink: float, smooth: float, steps: int, faces: np.ndarray) -> np.ndarray:
    numerator = np.zeros(rows[0]["fusion"].shape[0], dtype=np.float64)
    denominator = np.zeros_like(numerator)
    for row in rows:
        transform = align_transform(row["fusion"], row["target"])
        fusion = apply_transform(row["fusion"], transform)
        prior = apply_transform(row["prior"], transform)
        delta = prior - fusion
        residual = row["target"] - fusion
        numerator += np.einsum("ij,ij->i", delta, residual)
        denominator += np.einsum("ij,ij->i", delta, delta)
    raw = np.divide(numerator, denominator, out=np.full_like(numerator, .25), where=denominator > 1e-12)
    alpha = .25 + (raw - .25) / (1 + shrink)
    return np.clip(graph_smooth(alpha, faces, smooth, steps), 0, 1)


def load_rows():
    data = Path("research-data")
    asset = data / "UVFaceFusion" / "assets"
    template, faces = read_ply(asset / "canonical_mesh_flame.ply")
    uv = np.load(asset / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uv)
    # The frozen Pixel3DMM-UV transfer is the same map used by the global-alpha ablation.
    transfer = np.load(data / "sheap-uvfacefusion-transfer.npz", allow_pickle=False)
    coarse_ids, bary = transfer["coarse_ids"], transfer["barycentric"]
    affine, offset = transfer["affine"], transfer["offset"]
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

    shape_data = json.loads((data / "sheap-realdenseface-shape-codes.json").read_text(encoding="utf-8"))
    calibration = json.loads((data / "sheap-realdenseface-shape-calibration.json").read_text(encoding="utf-8"))
    codes = {"train": calibration["training"]["ridge_oof_shape_codes"],
             "validation": {sid: val["ridge_shape_code"]
                            for sid, val in calibration["official_validation"]["predictions"].items()}}
    rows = {"train": [], "validation": []}
    for split in rows:
        uvroot = data / "dense-benchmark" / "uvfacefusion" / f"realdenseface-av256-{split}-all" / "subjects"
        for code_row in shape_data["splits"][split]:
            sid = code_row["subject"]
            shape_code = np.asarray(codes[split][sid], dtype=np.float64)
            coarse_pred = coarse + np.einsum("vcs,s->vc", basis, shape_code)
            projected = np.einsum("ij,ijk->ik", bary, (coarse_pred @ affine + offset)[coarse_ids])
            neutral = np.einsum("ij,ijk->ik", bary, (coarse @ affine + offset)[coarse_ids])
            prior = template + projected - neutral
            fusion, pred_faces = read_ply(uvroot / sid / "result.ply")
            if not np.array_equal(pred_faces, faces):
                raise ValueError(f"Unexpected UVFaceFusion topology for {split}/{sid}")
            source_path = data / "RealDenseFace-Ava256" / "registrations" / f"{code_row['source_subject']}.npz"
            with np.load(source_path) as reg:
                frame_ids = np.asarray(reg["frame_ids"]).astype(str)
                match = np.flatnonzero(frame_ids == str(code_row["source_frame"]))
                if len(match) != 1:
                    raise ValueError(f"Expected unique scan frame for {split}/{sid}")
                scan = np.asarray(reg["vertices_world"][int(match[0])], dtype=np.float64)
            scan_target = np.einsum("ij,ijk->ik", bary, scan[coarse_ids])
            rows[split].append({"subject": sid, "fusion": fusion, "prior": prior, "target": scan_target})
    ratio_rows = json.loads((data / "realdenseface-av256-validation" / "reference-ratios.json").read_text(encoding="utf-8"))["subjects"]
    return rows, faces, anchors, ratio_rows


def main():
    rows, faces, anchors, ratio_rows = load_rows()
    folds = sorted({int(r["subject"]) % 5 for r in rows["train"]})
    settings = [(shrink, smooth, steps) for shrink in (0., 1., 4., 16., 64.)
                for smooth, steps in ((0., 0), (.25, 1), (.25, 3), (.5, 3))]
    results = []
    for setting in settings:
        scores, global_scores = [], []
        for fold in folds:
            fit = [r for r in rows["train"] if int(r["subject"]) % 5 != fold]
            held = [r for r in rows["train"] if int(r["subject"]) % 5 == fold]
            alpha = fit_alpha(fit, *setting, faces)
            for row in held:
                prediction = row["fusion"] + alpha[:, None] * (row["prior"] - row["fusion"])
                scores.append(error(prediction, row["target"]))
                global_prediction = row["fusion"] + .25 * (row["prior"] - row["fusion"])
                global_scores.append(error(global_prediction, row["target"]))
        results.append({"setting": setting, "train_oof_mean_mm": float(np.mean(scores)),
                        "train_oof_subject_errors_mm": scores,
                        "global_alpha_0_25_train_oof_mean_mm": float(np.mean(global_scores))})
        print(f"scored setting {setting}: {np.mean(scores):.4f} mm", flush=True)
    selected = min(results, key=lambda r: r["train_oof_mean_mm"])["setting"]
    fold_alphas = []
    for fold in folds:
        fit = [r for r in rows["train"] if int(r["subject"]) % 5 != fold]
        fold_alphas.append(fit_alpha(fit, *selected, faces))
    pairwise_correlations = [float(np.corrcoef(fold_alphas[i], fold_alphas[j])[0, 1])
                             for i in range(len(fold_alphas)) for j in range(i + 1, len(fold_alphas))]
    per_vertex_fold_std = np.std(np.stack(fold_alphas), axis=0)
    alpha = fit_alpha(rows["train"], *selected, faces)
    validation = []
    global_validation = []
    for row in rows["validation"]:
        baseline = error(row["fusion"], row["target"])
        prediction = row["fusion"] + alpha[:, None] * (row["prior"] - row["fusion"])
        candidate = error(prediction, row["target"])
        global_prediction = row["fusion"] + .25 * (row["prior"] - row["fusion"])
        global_error = error(global_prediction, row["target"])
        truth_ratio = float(ratio_rows[row["subject"]]["ratio"])
        baseline_ratio = float(measure(row["fusion"], anchors)[0])
        candidate_ratio = float(measure(prediction, anchors)[0])
        global_ratio = float(measure(global_prediction, anchors)[0])
        validation.append({"subject": row["subject"], "baseline_mm": baseline, "candidate_mm": candidate,
                           "delta_mm": candidate - baseline, "global_alpha_0_25_mm": global_error,
                           "candidate_ratio_mape_percent": abs(candidate_ratio / truth_ratio - 1) * 100,
                           "global_alpha_0_25_ratio_mape_percent": abs(global_ratio / truth_ratio - 1) * 100,
                           "baseline_ratio_mape_percent": abs(baseline_ratio / truth_ratio - 1) * 100})
        print(f"validation {row['subject']}: {baseline:.4f} -> {candidate:.4f} mm", flush=True)
    values = np.asarray([r["delta_mm"] for r in validation])
    global_values = np.asarray([r["global_alpha_0_25_mm"] - r["baseline_mm"] for r in validation])
    vertex_minus_global = np.asarray([r["candidate_mm"] - r["global_alpha_0_25_mm"] for r in validation])
    vertex_rng = np.random.default_rng(20271224)
    vertex_draw = vertex_minus_global[vertex_rng.integers(0, len(validation), size=(20000, len(validation)))].mean(axis=1)
    candidate_ratio = np.asarray([r["candidate_ratio_mape_percent"] for r in validation])
    global_ratio = np.asarray([r["global_alpha_0_25_ratio_mape_percent"] for r in validation])
    baseline_ratio = np.asarray([r["baseline_ratio_mape_percent"] for r in validation])
    ratio_rng = np.random.default_rng(20271223)
    ratio_draw = (candidate_ratio - global_ratio)[ratio_rng.integers(0, len(validation), size=(20000, len(validation)))].mean(axis=1)
    rng = np.random.default_rng(20271222)
    draw = values[rng.integers(0, len(values), size=(20000, len(values)))].mean(axis=1)
    report = {"method": "train-learned canonical per-vertex SHeaP prior blend; coefficient field shrunk toward global 0.25 and graph-smoothed",
              "training_subjects": len(rows["train"]), "validation_subjects": len(rows["validation"]),
              "selection": "five-fold subject-held-out scan-aligned mean surface error on training identities",
              "settings": [{"shrinkage": a, "smoothing": b, "steps": c, "mean_mm": v["train_oof_mean_mm"]}
                           for v in results for a, b, c in [v["setting"]]],
              "global_alpha_0_25_train_oof_mean_mm": results[0]["global_alpha_0_25_train_oof_mean_mm"],
              "selected_setting": selected, "alpha_summary": {"mean": float(alpha.mean()), "std": float(alpha.std()),
                  "min": float(alpha.min()), "max": float(alpha.max()),
                  "quantiles_10_25_50_75_90": np.quantile(alpha, [.1, .25, .5, .75, .9]).tolist()},
              "five_fold_alpha_field_stability": {
                  "pairwise_pearson_correlations": pairwise_correlations,
                  "pairwise_correlation_mean": float(np.mean(pairwise_correlations)),
                  "per_vertex_fold_sd_mean": float(per_vertex_fold_std.mean()),
                  "per_vertex_fold_sd_median": float(np.median(per_vertex_fold_std)),
                  "per_vertex_fold_sd_p90": float(np.quantile(per_vertex_fold_std, .9))},
              "canonical_vertex_alpha": alpha.tolist(),
              "validation": {"baseline_mean_mm": float(np.mean([r["baseline_mm"] for r in validation])),
                  "candidate_mean_mm": float(np.mean([r["candidate_mm"] for r in validation])),
                  "paired_delta_mm": float(values.mean()),
                  "subject_bootstrap_95_ci_mm": [float(np.quantile(draw, .025)), float(np.quantile(draw, .975))],
                  "subjects_improved": int((values < 0).sum()), "subjects_worsened": int((values > 0).sum()),
                  "global_alpha_0_25_mean_mm": float(np.mean([r["global_alpha_0_25_mm"] for r in validation])),
                  "global_alpha_0_25_delta_vs_baseline_mm": float(global_values.mean()),
                  "vertex_minus_global_delta_mm": float(vertex_minus_global.mean()),
                  "vertex_minus_global_bootstrap_95_ci_mm": [float(np.quantile(vertex_draw, .025)), float(np.quantile(vertex_draw, .975))],
                  "candidate_ratio_mape_percent": float(candidate_ratio.mean()),
                  "global_alpha_0_25_ratio_mape_percent": float(global_ratio.mean()),
                  "candidate_minus_global_ratio_delta_pp": float((candidate_ratio - global_ratio).mean()),
                  "candidate_minus_global_ratio_bootstrap_95_ci_pp": [float(np.quantile(ratio_draw, .025)), float(np.quantile(ratio_draw, .975))],
                  "baseline_ratio_mape_percent": float(baseline_ratio.mean()), "per_subject": validation},
              "limitation": "Single 13-subject studio validation split; no phone dense-surface result."}
    output = Path("research-data/sheap-uvfacefusion-vertex-blend.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "selected_setting": selected,
                      "alpha_summary": report["alpha_summary"], "validation": report["validation"]}, indent=2))


if __name__ == "__main__":
    main()
