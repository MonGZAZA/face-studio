"""Select a residual shrinkage factor on early-stop identities, then evaluate it frozen.

The AST cohort is never used to select the factor. This is an exploratory
diagnostic of correction magnitude, not an independently trained model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluate_realdenseface_corrector_on_ast import score
from dense_ply_io import read_ply
from train_realdenseface_generic_dinov2_camera_normal_predictor import FEATURES
from train_realdenseface_topology_regularized_corrector import (
    BASE_REPORT, FS_PATH, ProjectedSubjects, SCALE_MM, VertexViewCorrector,
    balanced_score, load_records, mesh_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
CHECKPOINT = DATA / "skullptor-normal-estimator" / "surface-aware-projected-corrector-area-guard5-best.pt"
AST_REPORT = DATA / "dense-benchmark" / "surface-aware-corrector-ast-transfer.json"
OUT = DATA / "dense-benchmark" / "surface-aware-corrector-shrinkage-audit.json"
AST_TRUTH = np.fromfile(DATA / "ast-face" / "registered.f32", "<f4").reshape(-1, 468, 3)
ALPHAS = np.linspace(0, 1, 21)


@torch.inference_mode()
def predict(model, records, features, indices, device):
    loader = DataLoader(ProjectedSubjects(records, features, indices), batch_size=2,
                        shuffle=False, num_workers=0)
    result = {}
    for feat, grid, visible, directions, positions, base, target, subjects in loader:
        delta = model(feat.to(device), grid.to(device), visible.to(device),
                      directions.to(device), positions.to(device)).cpu().numpy() * SCALE_MM
        for i, subject in enumerate(subjects):
            sid = int(subject)
            result[sid] = (base[i].numpy(), delta[i], target[i].numpy(),
                           float(records[int(indices[len(result)])]["reference_ratio"]))
    return result


def metric_rows(predictions, alpha):
    output = {}
    for sid, (base, delta, target, ratio) in predictions.items():
        output[sid] = mesh_metrics(base + alpha * delta, target, ratio)
    return output


def correction_summary(predictions):
    rms = np.asarray([np.sqrt(np.mean(np.sum(delta * delta, axis=1)))
                      for _, delta, _, _ in predictions.values()])
    return {"meanMm": float(rms.mean()), "medianMm": float(np.median(rms)),
            "p90Mm": float(np.quantile(rms, .9))}


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the frozen corrector inference")
    torch.set_num_threads(4)
    device = torch.device("cuda")
    records, _, _, _ = load_records()
    features = np.load(FEATURES, mmap_mode="r")
    fit_indices = np.asarray([i for i, r in enumerate(records)
                              if r["split"] == "train" and int(r["subject"]) % 5 != 0], dtype=np.int64)
    early_indices = np.asarray([i for i, r in enumerate(records)
                                if r["split"] == "train" and int(r["subject"]) % 5 == 0], dtype=np.int64)
    val_indices = np.asarray([i for i, r in enumerate(records) if r["split"] == "validation"], dtype=np.int64)
    model = VertexViewCorrector().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    model.eval()
    early = predict(model, records, features, early_indices, device)
    validation = predict(model, records, features, val_indices, device)
    early_scores = {}
    for alpha in ALPHAS:
        rows = [{"subject": sid, **m} for sid, m in metric_rows(early, float(alpha)).items()]
        baseline = [{"subject": sid, **m} for sid, m in metric_rows(early, 0.).items()]
        early_scores[str(round(float(alpha), 2))] = balanced_score(rows, baseline)
    selected = min(ALPHAS, key=lambda a: early_scores[str(round(float(a), 2))])

    val_out = {}
    for alpha in (0., float(selected), 1.):
        val_out[str(round(alpha, 2))] = metric_rows(validation, alpha)
    val_summary = {}
    for key in next(iter(next(iter(val_out.values())).values())).keys():
        val_summary[key] = {str(a): float(np.mean([m[key] for m in val_out[str(a)].values()]))
                            for a in val_out}

    ast = json.loads(AST_REPORT.read_text(encoding="utf-8"))
    ast_base = json.loads((DATA / "five-view-mesh-predictions.json").read_text(encoding="utf-8"))
    baselines = {int(r["subject"]): np.asarray(r["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
                 for r in ast_base["rows"]}
    ast_rows = []
    for row in ast["rows"]:
        sid = int(row["subject"])
        candidate, _ = read_ply(DATA / row["candidateMesh"])
        delta = candidate - baselines[sid]
        base = baselines[sid]
        truth = AST_TRUTH[sid]
        scores = {str(round(float(a), 2)): score(base + float(a) * delta, truth) for a in ALPHAS}
        ast_rows.append({"subject": sid, "correctionRmsMm": float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))) * 10),
                         "scores": {a: {k: v for k, v in m.items() if k in (
                             "whole468MeanErrorMm", "nose12MeanErrorMm", "widthIwdRatioApePercent",
                             "noseLengthMaeMm", "noseHeightMaeMm")} for a, m in scores.items()}})
    ast_summary = {str(round(float(a), 2)): {
        k: float(np.mean([r["scores"][str(round(float(a), 2))][k] for r in ast_rows]))
        for k in ("whole468MeanErrorMm", "nose12MeanErrorMm", "widthIwdRatioApePercent",
                  "noseLengthMaeMm", "noseHeightMaeMm")} for a in ALPHAS}

    result = {
        "method": "linear blend baseline + alpha * frozen surface-aware correction",
        "selection": "alpha selected by equal-weight relative vertex, width, length, height, tip and width/IOD errors on RealDenseFace early-stop identities only; AST not used for selection",
        "alphaGrid": [round(float(a), 2) for a in ALPHAS],
        "selectedAlpha": float(selected),
        "earlyStopBalancedRelativeScore": early_scores,
        "realDenseFaceEarlyStopCorrectionRmsMm": correction_summary(early),
        "realDenseFaceValidationCorrectionRmsMm": correction_summary(validation),
        "realDenseFaceValidationSubjects": len(validation),
        "realDenseFaceValidationMetricMeans": val_summary,
        "astSubjects": len(ast_rows),
        "astCorrectionRmsMm": {"mean": float(np.mean([r["correctionRmsMm"] for r in ast_rows])),
                               "median": float(np.median([r["correctionRmsMm"] for r in ast_rows]))},
        "astMetricMeansByAlpha": ast_summary,
        "astPerSubject": ast_rows,
        "limitations": ["The RealDenseFace validation cohort was already part of the corrector's original checkpoint report; treat its shrinkage comparison as diagnostic, not as a fresh final test.",
                        "AST is controlled-render and has been used in other project experiments; this remains exploratory cross-dataset evidence.",
                        "Linear residual shrinkage tests correction magnitude only and does not address registration or camera-domain mismatch."],
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "astPerSubject"}, indent=2))


if __name__ == "__main__":
    main()
