"""Evaluate a per-vertex residual shrinkage field learned from cross-fitted errors.

The topology-regularized corrector is trained on 186 subjects and early-stopped
on 46 disjoint subjects. Its predictions on those early-stop identities are
out-of-fit. A per-vertex least-squares shrinkage field is estimated from other
early-stop identities and applied to held-out early-stop folds. The field is
then fit on the full early-stop set and checked on the 11 repeatedly inspected
validation identities. Scan surfaces are used only for scoring.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import experiment_normal_guided_local_alar_correction as alar
from train_realdenseface_generic_dinov2_camera_normal_predictor import FEATURES
from train_realdenseface_topology_regularized_corrector import (
    BASE_REPORT, CHECKPOINT, FS_PATH, OUT_DIR, TARGETS_PATH, ProjectedSubjects, SCALE_MM,
    VertexViewCorrector, load_records, mesh_metrics, predict_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS_PATH = DATA / "realdenseface-shape-correction-targets.json"
OUTPUT = OUT_DIR / "crossfitted-vertex-shrinkage.json"


def fit_alpha(entries: dict[int, dict], ids: list[int], faces: np.ndarray,
              smoothing_steps: int = 12, retain: float = .65) -> np.ndarray:
    numerator = np.zeros(468, dtype=np.float64)
    denominator = np.zeros(468, dtype=np.float64)
    for subject in ids:
        entry = entries[subject]
        delta = entry["candidate"] - entry["baseline"]
        error = entry["baseline"] - entry["target"]
        numerator += -np.einsum("ij,ij->i", error, delta)
        denominator += np.einsum("ij,ij->i", delta, delta)
    alpha = np.clip(numerator / np.maximum(denominator, 1e-10), 0., 1.)
    edges = np.unique(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]],
                                      faces[:, [2, 0]]), axis=0), axis=0)
    sums = np.zeros_like(alpha)
    counts = np.zeros_like(alpha)
    for a, b in edges:
        sums[a] += alpha[b]; counts[a] += 1
        sums[b] += alpha[a]; counts[b] += 1
    neighbor = sums / np.maximum(counts, 1.)
    for _ in range(smoothing_steps):
        sums.fill(0.); counts.fill(0.)
        for a, b in edges:
            sums[a] += alpha[b]; counts[a] += 1
            sums[b] += alpha[a]; counts[b] += 1
        neighbor = sums / np.maximum(counts, 1.)
        alpha = retain * alpha + (1. - retain) * neighbor
    return alpha.astype(np.float32)


def apply_alpha(entry: dict[int, dict], subject: int, alpha: np.ndarray) -> np.ndarray:
    row = entry[subject]
    return row["baseline"] + alpha[:, None] * (row["candidate"] - row["baseline"])


def surface_summary(subjects: list[int], candidates: dict[int, np.ndarray],
                    baselines: dict[int, np.ndarray], report_map: dict[int, dict],
                    target_map: dict[int, dict], faces: np.ndarray,
                    region_faces: np.ndarray, seed: int) -> dict:
    rows = [report_map[s] for s in subjects]
    targets = {s: target_map[s] for s in subjects}
    surfaces = alar.load_surfaces(rows, targets, faces, region_faces)
    candidate_world, baseline_world = {}, {}
    for subject in subjects:
        target_anchors = np.asarray(target_map[subject]["referencePointsWorld"], dtype=np.float64)
        rot, scale, trans = alar.similarity_transform(candidates[subject][alar.ANCHORS], target_anchors)
        candidate_world[subject] = scale * candidates[subject] @ rot + trans
        baseline_world[subject] = np.asarray(report_map[subject]["faceStudioPositionsMm"], dtype=np.float64).reshape(468, 3)
    cand_rows = alar.score_surfaces(rows, candidate_world, faces, surfaces)
    base_rows = alar.score_surfaces(rows, baseline_world, faces, surfaces)
    result = {}
    for key, name in (("wholeSurface", "whole"), ("faceRegionSurface", "faceRegion")):
        delta = np.asarray([c[key]["mean_mm"] - b[key]["mean_mm"]
                            for c, b in zip(cand_rows, base_rows, strict=True)])
        draws = np.random.default_rng(seed).choice(delta, (50_000, len(delta)), replace=True).mean(1)
        result[name] = {"candidateMeanMm": float(np.mean([r[key]["mean_mm"] for r in cand_rows])),
                        "baselineMeanMm": float(np.mean([r[key]["mean_mm"] for r in base_rows])),
                        "deltaMm": float(delta.mean()),
                        "ci95Mm": [float(v) for v in np.quantile(draws, [.025, .975])],
                        "subjectsImproved": int((delta < 0).sum()), "subjectsWorsened": int((delta > 0).sum())}
    return result


def metrics_summary(subjects: list[int], entries: dict[int, dict], candidates: dict[int, np.ndarray],
                    targets: dict[int, dict], faces: np.ndarray) -> dict:
    deltas = {k: [] for k in ("correspondingVertexMeanMm", "alarWidthMaeMm", "noseLengthMaeMm",
                              "nasalHeightMaeMm", "tipProjectionMaeMm", "ratioApePercent")}
    flips = tiny = 0
    for subject in subjects:
        pred = candidates[subject]
        target = entries[subject]["target"]
        m = mesh_metrics(pred, target, float(targets[subject]["referenceRatio"]))
        base = entries[subject]["baselineMetrics"]
        for key in deltas:
            deltas[key].append(m[key] - base[key])
        quality = alar.mesh_quality(entries[subject]["baseline"], pred, faces)
        flips += quality["orientationFlips"]
        tiny += quality["areaRatioBelow0_1"]
    out = {}
    for i, (key, values) in enumerate(deltas.items()):
        values = np.asarray(values)
        draws = np.random.default_rng(20281250 + i).choice(values, (50_000, len(values)), replace=True).mean(1)
        out[key] = {"delta": float(values.mean()),
                    "ci95": [float(v) for v in np.quantile(draws, [.025, .975])],
                    "subjectsImproved": int((values < 0).sum()), "subjectsWorsened": int((values > 0).sum())}
    out["meshQuality"] = {"orientationFlips": flips, "areaRatioBelow0_1": tiny}
    return out


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA required")
    records, _, _, _ = load_records()
    features = np.load(FEATURES, mmap_mode="r")
    train_idx = np.asarray([i for i, r in enumerate(records) if r["split"] == "train"], dtype=np.int64)
    val_idx = np.asarray([i for i, r in enumerate(records) if r["split"] == "validation"], dtype=np.int64)
    early_idx = np.asarray([i for i in train_idx if records[i]["subject"] % 5 == 0], dtype=np.int64)
    loaders = {
        "early": DataLoader(ProjectedSubjects(records, features, early_idx), batch_size=2,
                             shuffle=False, num_workers=0),
        "validation": DataLoader(ProjectedSubjects(records, features, val_idx), batch_size=2,
                                  shuffle=False, num_workers=0),
    }
    model = VertexViewCorrector().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    entries_by_split = {}
    for label, loader, indices in (("early", loaders["early"], early_idx),
                                   ("validation", loaders["validation"], val_idx)):
        prediction = predict_metrics(model, loader, device, records, indices)
        rec_map = {r["subject"]: r for r in records if r["split"] == ("train" if label == "early" else "validation")}
        entries_by_split[label] = {
            subject: {**value, "target": rec_map[subject]["target_mm"]}
            for subject, value in prediction.items()
        }
    early_entries = entries_by_split["early"]
    val_entries = entries_by_split["validation"]
    early_subjects = sorted(early_entries)
    val_subjects = sorted(val_entries)
    fs = json.loads(FS_PATH.read_text(encoding="utf-8"))
    faces = np.asarray(fs["triangles"], dtype=np.int64).reshape(-1, 3)
    topology_faces = np.load(alar.ASSETS, allow_pickle=False)["key_region_faces"].astype(np.int64)
    target_sets = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))["datasets"]
    target_train = {int(r["subject"]): r for r in target_sets["train"]["rows"]}
    target_val = {int(r["subject"]): r for r in target_sets["validation"]["rows"]}
    train_report = json.loads((OUT_DIR / "normal-guided-mesh-train-finalproj-area.json").read_text(encoding="utf-8"))
    val_report = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    train_report_map = {int(r["subject"]): r for r in train_report["rows"]}
    val_report_map = {int(r["subject"]): r for r in val_report["rows"]}
    scored_early = sorted(set(early_subjects).intersection(train_report_map))
    scored_val = sorted(set(val_subjects).intersection(val_report_map))
    folds = [x.tolist() for x in np.array_split(np.asarray(scored_early), 4)]
    fold_rows = []
    crossfit_candidate = {}
    for fold_id, heldout in enumerate(folds):
        heldout = [int(x) for x in heldout]
        fit_ids = [s for s in scored_early if s not in heldout]
        alpha = fit_alpha(early_entries, fit_ids, faces)
        candidates = {s: apply_alpha(early_entries, s, alpha) for s in heldout}
        crossfit_candidate.update(candidates)
        metrics = metrics_summary(heldout, early_entries, candidates, target_train, faces)
        surface = surface_summary(heldout, candidates,
            {s: np.asarray(train_report_map[s]["faceStudioPositionsMm"], dtype=np.float64).reshape(468, 3)
             for s in heldout}, train_report_map, target_train, faces, topology_faces, 20281300 + fold_id)
        fold_rows.append({"fold": fold_id, "fitSubjects": len(fit_ids), "heldoutSubjects": len(heldout),
                          "heldoutIds": heldout, "metrics": metrics, "surface": surface})

    full_alpha = fit_alpha(early_entries, scored_early, faces)
    validation_candidates = {s: apply_alpha(val_entries, s, full_alpha) for s in scored_val}
    validation_metrics = metrics_summary(scored_val, val_entries, validation_candidates, target_val, faces)
    validation_surface = surface_summary(scored_val, validation_candidates,
        {s: np.asarray(val_report_map[s]["faceStudioPositionsMm"], dtype=np.float64).reshape(468, 3)
         for s in scored_val}, val_report_map, target_val, faces, topology_faces, 20281350)
    output = {
        "method": "per-vertex least-squares residual shrinkage learned from out-of-fit early-stop predictions, then mesh-edge smoothed",
        "modelTraining": {"fitSubjects": 186, "earlyStopSubjects": len(early_subjects),
                          "scoredEarlyStopSubjects": len(scored_early), "validationSubjects": len(scored_val)},
        "shrinkage": {"estimator": "clip(-mean((base-target) dot delta)/mean(||delta||^2), 0, 1)",
                      "edgeSmoothingSteps": 12, "selfWeight": .65,
                      "fullTrainingAlpha": full_alpha.tolist()},
        "crossFittedEarlyStop": fold_rows,
        "validationPostHocCheck": {"metrics": validation_metrics, "surface": validation_surface,
                                   "limitations": ["The 11 validation subjects have been inspected in earlier experiments.",
                                                   "The alpha field is fitted on early-stop subjects used to select the model epoch.",
                                                   "External two-view transfer remains negative for the projected corrector."]},
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "crossFittedEarlyStop": fold_rows,
                      "validationPostHocCheck": output["validationPostHocCheck"]}, indent=2))


if __name__ == "__main__":
    main()
