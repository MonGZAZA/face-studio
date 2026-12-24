"""Benchmark RealDenseFace's released dense UV/depth prior at four endpoints.

This is deliberately an endpoint-readout benchmark, not the paper's full FLAME
Gauss--Newton reconstruction: the licensed FLAME shape model is unavailable.
The raw output uses only the released predictor's image-coordinate and relative
depth maps at the Face Studio UV locations. A training-fold scalar calibration
is reported separately and never uses held-out labels.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml


UV_IDS = (129, 358, 133, 362)


def canonical_uvs(path: Path) -> np.ndarray:
    text = path.read_text(encoding="utf-8")
    start = text.index("CANONICAL_UVS")
    start = text.index("[", start) + 1
    end = text.index("]);", start)
    values = np.array([float(v) for v in text[start:end].split(",") if v.strip()], dtype=np.float32)
    return values.reshape(-1, 2)


def crop(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    side = min(w, h) * 0.9
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    x0, y0 = int(round(cx - side * 0.5)), int(round(cy - side * 0.5))
    x1, y1 = int(round(cx + side * 0.5)), int(round(cy + side * 0.5))
    out = np.zeros((max(1, y1 - y0), max(1, x1 - x0), 3), dtype=np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image[sy0:sy1, sx0:sx1]
    return cv2.resize(out, (512, 512), interpolation=cv2.INTER_LINEAR)


def read_reference(data: Path) -> dict[int, float]:
    registration = json.loads((data / "ast-face/registration.json").read_text())
    registered = np.fromfile(data / "ast-face/registered.f32", dtype="<f4").reshape(-1, 468, 3)
    by_id = {int(re.search(r"\d+", str(row["id"])).group()): i for i, row in enumerate(registration["rows"])}
    out = {}
    for subject, index in by_id.items():
        p = registered[index]
        nose = np.linalg.norm(p[129] - p[358])
        eyes = np.linalg.norm(p[133] - p[362])
        out[subject] = float(nose / eyes)
    return out


def load_model(repo: Path, weights: Path, device: torch.device):
    sys.path.insert(0, str(repo.resolve()))
    from models.realdenseface import RealDenseFace  # type: ignore
    config = yaml.safe_load((repo / "configs/model/vits.yaml").read_text(encoding="utf-8"))
    config["dino_pretrained"] = False
    model = RealDenseFace(**config).to(device).eval()
    model.load_state_dict(torch.load(weights, map_location=device))
    model.build_inference_cache()
    return model, float(config.get("scale_coord", 1.0)), float(config.get("scale_depth", 8.0))


def predict(model, image_paths: list[Path], uv: np.ndarray, device: torch.device,
            scale_coord: float, scale_depth: float) -> np.ndarray:
    images = []
    for path in image_paths:
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(path)
        images.append(crop(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    x = torch.from_numpy(np.stack(images)).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    grid = torch.from_numpy(uv[list(UV_IDS)] * 2.0 - 1.0).to(device=device, dtype=torch.float32)
    grid = grid.view(1, len(UV_IDS), 1, 2).expand(len(image_paths), -1, -1, -1)
    with torch.inference_mode():
        raw_coord, _, raw_depth, _ = model((x - mean) / std)
        coord = raw_coord / scale_coord * 0.5 + 0.5
        depth = raw_depth / scale_depth
        xy = F.grid_sample(coord, grid, mode="bilinear", align_corners=False).squeeze(-1).permute(0, 2, 1)
        z = F.grid_sample(depth, grid, mode="bilinear", align_corners=False).squeeze(-1).permute(0, 2, 1)
    points = torch.cat((xy, z), dim=-1).detach().cpu().numpy()
    return points


def mape(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(pred / truth - 1.0)) * 100.0)


def fit_ridge(x: np.ndarray, y: np.ndarray, lam: float, mean: np.ndarray, scale: np.ndarray,
              weights: np.ndarray | None = None) -> np.ndarray:
    z = (x - mean) / scale
    design = np.column_stack((z, np.ones(len(z))))
    target = np.log(np.maximum(y, 1e-6))
    if weights is None:
        gram = design.T @ design
        rhs = design.T @ target
    else:
        gram = design.T @ (design * weights[:, None])
        rhs = design.T @ (target * weights)
    penalty = np.eye(design.shape[1], dtype=np.float64)
    penalty[-1, -1] = 0.0
    return np.linalg.solve(gram + lam * penalty, rhs)


def predict_ridge(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, lam: float) -> np.ndarray:
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale < 1e-6] = 1.0
    beta = fit_ridge(x_train, y_train, lam, mean, scale)
    z = (x_test - mean) / scale
    return np.exp(np.column_stack((z, np.ones(len(z)))) @ beta)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("research-data"))
    parser.add_argument("--repo", type=Path, default=Path("research-data/RealDenseFace"))
    parser.add_argument("--weights", type=Path, default=Path("research-data/RealDenseFace/weights/realdenseface/vits.pth"))
    parser.add_argument("--output", type=Path, default=Path("research-data/realdenseface-endpoint-benchmark.json"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model, scale_coord, scale_depth = load_model(args.repo, args.weights, device)
    uv = canonical_uvs(Path("src/data/canonicalFace.ts"))
    truth_map = read_reference(args.data)
    manifest = json.loads((args.data / "dense-benchmark/uvfacefusion/all/inputs.json").read_text())
    subjects = [int(s) for s in manifest["subjects"] if int(s) in truth_map]
    input_dir = args.data / "dense-benchmark/uvfacefusion/all/input"
    rows = []
    for subject in subjects:
        # View 0 is the fixed near-frontal image; this evaluates a single image,
        # not an invalid average of camera-dependent image coordinates.
        points = predict(model, [input_dir / f"{subject:03d}_0.png"], uv, device, scale_coord, scale_depth)[0]
        nose = float(np.linalg.norm(points[0] - points[1]))
        eyes = float(np.linalg.norm(points[2] - points[3]))
        rows.append({"subject": subject, "prediction": nose / eyes, "reference": truth_map[subject],
                     "points": points.tolist()})
    pred = np.array([r["prediction"] for r in rows], dtype=np.float64)
    truth = np.array([r["reference"] for r in rows], dtype=np.float64)
    dense_features = np.array([np.asarray(r["points"], dtype=np.float64).reshape(-1).tolist() + [r["prediction"]]
                              for r in rows], dtype=np.float64)
    # Seven deterministic subject folds, matching the primary AST protocol.
    fold_ids = np.array([int(r["subject"]) % 7 for r in rows])
    calibrated = np.zeros_like(pred)
    for fold in range(7):
        train = fold_ids != fold
        multiplier = float(np.median(truth[train] / pred[train]))
        calibrated[~train] = pred[~train] * multiplier
    learned = np.zeros_like(pred)
    chosen_lambdas = []
    for fold in range(7):
        train = fold_ids != fold
        # Select lambda only inside the training identities using three deterministic inner folds.
        train_ids = np.flatnonzero(train)
        inner_ids = np.array([i % 3 for i in range(len(train_ids))])
        candidates = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
        scores = []
        for lam in candidates:
            errors = []
            for inner in range(3):
                inner_train = train_ids[inner_ids != inner]
                inner_test = train_ids[inner_ids == inner]
                guess = predict_ridge(dense_features[inner_train], truth[inner_train], dense_features[inner_test], lam)
                errors.extend(np.abs(guess / truth[inner_test] - 1.0).tolist())
            scores.append(float(np.mean(errors)))
        lam = candidates[int(np.argmin(scores))]
        chosen_lambdas.append(lam)
        learned[~train] = predict_ridge(dense_features[train], truth[train], dense_features[~train], lam)
    result = {
        "method": "RealDenseFace ViT-S endpoint readout (not FLAME fit)",
        "subjects": len(rows), "device": str(device), "view": 0,
        "raw_mape_percent": mape(pred, truth),
        "fold_calibrated_mape_percent": mape(calibrated, truth),
        "learned_feature_correction_mape_percent": mape(learned, truth),
        "learned_feature_correction_median_percent": float(np.median(np.abs(learned / truth - 1.0)) * 100.0),
        "learned_feature_correction_p90_percent": float(np.quantile(np.abs(learned / truth - 1.0), 0.9) * 100.0),
        "learned_feature_correction_lambdas": chosen_lambdas,
        "raw_median_percent": float(np.median(np.abs(pred / truth - 1.0)) * 100.0),
        "raw_p90_percent": float(np.quantile(np.abs(pred / truth - 1.0), 0.9) * 100.0),
        "calibrated_median_percent": float(np.median(np.abs(calibrated / truth - 1.0)) * 100.0),
        "calibrated_p90_percent": float(np.quantile(np.abs(calibrated / truth - 1.0), 0.9) * 100.0),
        "rows": rows,
        "note": "Endpoint coordinates/depths are sampled from the released dense prior; licensed flame2023.pkl and Gauss-Newton fitting were not available.",
    }
    raw_error = np.abs(pred / truth - 1.0) * 100.0
    calibrated_error = np.abs(calibrated / truth - 1.0) * 100.0
    learned_error = np.abs(learned / truth - 1.0) * 100.0
    rng = np.random.default_rng(20261222)
    draws = rng.integers(0, len(rows), size=(10000, len(rows)))
    deltas = (calibrated_error[draws].mean(axis=1) - raw_error[draws].mean(axis=1))
    result["paired_bootstrap_delta_calibrated_minus_raw_pp"] = float(calibrated_error.mean() - raw_error.mean())
    result["paired_bootstrap_ci95_pp"] = [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))]
    learned_deltas = learned_error[draws].mean(axis=1) - raw_error[draws].mean(axis=1)
    result["paired_bootstrap_learned_minus_raw_pp"] = float(learned_error.mean() - raw_error.mean())
    result["paired_bootstrap_learned_ci95_pp"] = [float(np.quantile(learned_deltas, 0.025)), float(np.quantile(learned_deltas, 0.975))]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("method", "subjects", "raw_mape_percent", "fold_calibrated_mape_percent", "learned_feature_correction_mape_percent")}, indent=2))


if __name__ == "__main__":
    main()

