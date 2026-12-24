"""Evaluate AST-trained scalar ratio calibration behind the existing capture router."""
from __future__ import annotations

import json
import io
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from score_app_native_ratio_head import load_replay, mape, pan_truths, training_truths
from score_app_native_phone_transfer import main as score_phone_transfer


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
ROUTE_THRESHOLD = 0.5


def load_probabilities(path: Path) -> dict[str, float]:
    rows = json.loads(path.read_text())["rows"]
    return {str(row["subject"]): float(row["captureDomainPhoneProbability"])
            for row in rows if row.get("captureDomainPhoneProbability") is not None}


def multiplier(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.exp(np.median(np.log(truth / prediction))))


def main() -> None:
    phone_output = io.StringIO()
    with redirect_stdout(phone_output):
        score_phone_transfer(DATA)
    phone_transfer = json.loads(phone_output.getvalue())
    phone_predictions = {
        (row["dataset"], str(row["subject"])): row["intercept_offset_interval_tuned"]
        for group in phone_transfer["cross_capture_adaptation"].values()
        for row in group["held_out_rows"]
    }
    ast_rows = json.loads((DATA / "ast-face-five-photo-ratio-baseline.json").read_text())["rows"]
    ast_probs = load_probabilities(DATA / "ast-face-five-photo-ratio-production-router-parity.json")
    ast_pred = np.asarray([row["predicted"]["ratio"] for row in ast_rows])
    ast_truth = np.asarray([row["reference"]["ratio"] for row in ast_rows])
    ast_ids = [str(row["subject"]) for row in ast_rows]
    ast_routed = np.asarray([subject in ast_probs and ast_probs[subject] < ROUTE_THRESHOLD
                             for subject in ast_ids])

    ast_oof = ast_pred.copy()
    for held in range(len(ast_rows)):
        if not ast_routed[held]:
            continue
        keep = np.arange(len(ast_rows)) != held
        ast_oof[held] *= multiplier(ast_pred[keep], ast_truth[keep])

    ast_multiplier = multiplier(ast_pred, ast_truth)
    rd_dir = DATA / "realdenseface-av256-validation"
    rd_refs = json.loads((rd_dir / "reference-ratios.json").read_text())["subjects"]
    rd_app = json.loads((rd_dir / "face-studio-production-app-native.json").read_text())["rows"]
    rd_probs = load_probabilities(rd_dir / "face-studio-production-router-selection.json")
    rd_pred, rd_truth, rd_routed = [], [], []
    for row in rd_app:
        subject = str(row["subject"])
        estimate = row.get("estimates", {}).get("Five views, scan settings", {})
        if estimate.get("ratio") is None or subject not in rd_refs:
            continue
        is_studio = subject in rd_probs and rd_probs[subject] < ROUTE_THRESHOLD
        rd_pred.append(float(estimate["ratio"]) * (ast_multiplier if is_studio else 1.0))
        rd_truth.append(float(rd_refs[subject]["ratio"]))
        rd_routed.append(is_studio)
    rd_pred, rd_truth = np.asarray(rd_pred), np.asarray(rd_truth)

    phone_refs = pan_truths(DATA)
    scan_truths = training_truths(DATA)
    phone_rows = []
    for dataset in ("pan-shot-final", "pan-shot-fresh"):
        replay = load_replay(DATA, dataset)
        route_path = DATA / dataset / "face-studio-production-router-selection.json"
        probabilities = load_probabilities(route_path)
        for subject, row in replay.items():
            ref = phone_refs.get((dataset, str(subject)))
            if ref is None:
                continue
            is_studio = str(subject) in probabilities and probabilities[str(subject)] < ROUTE_THRESHOLD
            if is_studio:
                prediction = row["ratio"] * ast_multiplier
                applied, expert = True, "ast-scalar"
            elif probabilities.get(str(subject), -1) >= ROUTE_THRESHOLD:
                phone_prediction = phone_predictions.get((dataset, str(subject)))
                prediction = phone_prediction if phone_prediction is not None else row["ratio"]
                applied = phone_prediction is not None
                expert = "phone-intercept" if applied else "raw"
            else:
                prediction = row["ratio"]
                applied, expert = False, "raw"
            phone_rows.append({"dataset": dataset, "subject": str(subject),
                               "raw": row["ratio"], "prediction": prediction,
                               "truth": ref["truth"], "interval": ref["interval"],
                               "phone_probability": probabilities.get(str(subject)),
                               "calibration_applied": applied, "expert": expert})

    multiface_rows = []
    for dataset in ("multiface-holdout", "multiface-expansion", "multiface-fresh-v1",
                    "multiface-fresh-v2"):
        for subject, row in load_replay(DATA, dataset).items():
            truth = scan_truths.get((dataset, str(subject)))
            if truth is None:
                continue
            # No browser router prediction is available for these cohorts, so
            # abstain from applying the AST scalar and retain Face Studio raw.
            multiface_rows.append({"dataset": dataset, "subject": str(subject),
                                   "raw": row["ratio"], "prediction": row["ratio"],
                                   "truth": truth, "calibration_applied": False})

    candidate_sets = [
        ("AST-Face", ast_pred, ast_truth, ast_oof, ast_routed),
        ("RealDenseFace validation", np.asarray([
            row.get("estimates", {}).get("Five views, scan settings", {}).get("ratio")
            for row in rd_app if row.get("estimates", {}).get("Five views, scan settings", {}).get("ratio") is not None
        ]), rd_truth, rd_pred, np.asarray(rd_routed)),
        ("Pan Shot", np.asarray([row["raw"] for row in phone_rows]),
         np.asarray([row["truth"] for row in phone_rows]),
         np.asarray([row["prediction"] for row in phone_rows]),
         np.asarray([row["calibration_applied"] for row in phone_rows])),
        ("Multiface", np.asarray([row["raw"] for row in multiface_rows]),
         np.asarray([row["truth"] for row in multiface_rows]),
         np.asarray([row["prediction"] for row in multiface_rows]),
         np.asarray([row["calibration_applied"] for row in multiface_rows])),
    ]
    groups = {}
    all_baseline, all_candidate, all_truth = [], [], []
    for name, baseline, truth, candidate, applied in candidate_sets:
        if not (len(baseline) == len(truth) == len(candidate) == len(applied)):
            raise ValueError(f"{name}: mismatched subjects {len(baseline)}, {len(truth)}, {len(candidate)}, {len(applied)}")
        groups[name] = {"subjects": len(truth), "expert_applied": int(applied.sum()),
                        "face_studio_mape_percent": mape(baseline, truth),
                        "routed_expert_mape_percent": mape(candidate, truth)}
        all_baseline.append(baseline)
        all_candidate.append(candidate)
        all_truth.append(truth)
    baseline = np.concatenate(all_baseline)
    candidate = np.concatenate(all_candidate)
    truth = np.concatenate(all_truth)
    delta = (np.abs(candidate / truth - 1) - np.abs(baseline / truth - 1)) * 100
    rng = np.random.default_rng(20261224)
    bootstrap = delta[rng.integers(0, len(delta), (50000, len(delta)))].mean(axis=1)
    result = {
        "method": "AST-only scalar for routed non-phone inputs; source-session cross-capture phone expert for routed phone inputs; raw on unrecognized captures",
        "route_threshold_phone_probability": ROUTE_THRESHOLD,
        "ast_trained_multiplier": ast_multiplier,
        "phone_expert": "balanced scan/phone intercept correction with blend weight selected from source-session interval-sampled OOF predictions",
        "groups": groups,
        "pooled_subjects": int(len(truth)),
        "pooled_face_studio_mape_percent": mape(baseline, truth),
        "pooled_routed_expert_mape_percent": mape(candidate, truth),
        "paired_subject_bootstrap_delta_ci95_pp": [
            float(np.quantile(bootstrap, .025)), float(np.quantile(bootstrap, .975))],
        "unrecognized_capture_rows": multiface_rows,
        "phone_rows": phone_rows,
    }
    output = DATA / "capture-router-ratio-experts.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("phone_rows", "unrecognized_capture_rows")}, indent=2))


if __name__ == "__main__":
    main()
