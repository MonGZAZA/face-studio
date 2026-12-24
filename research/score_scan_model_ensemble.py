"""Blend scan-trained endpoint correction and SHeaP using scan-only OOF predictions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def mape(pred, truth):
    return float(np.mean(np.abs(np.asarray(pred) / np.asarray(truth) - 1)) * 100)


def paired_delta(candidate, baseline, truth, seed, draws=20000):
    delta = (np.abs(np.asarray(candidate) / truth - 1) -
             np.abs(np.asarray(baseline) / truth - 1)) * 100
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(draws, len(delta)))
    samples = delta[idx].mean(axis=1)
    return {"mean_delta_pp": float(delta.mean()),
            "subject_bootstrap_95_ci_pp": [float(np.quantile(samples, .025)),
                                            float(np.quantile(samples, .975))]}


def interval_delta(candidate, baseline, intervals, seed, draws=20000):
    bounds = np.asarray(intervals, dtype=float)
    if bounds.shape != (len(candidate), 2) or not np.isfinite(bounds).all():
        return None
    rng = np.random.default_rng(seed)
    ref = rng.uniform(bounds[:, 0], bounds[:, 1], size=(draws, len(candidate)))
    err = (np.abs(np.asarray(candidate)[None] / ref - 1) -
           np.abs(np.asarray(baseline)[None] / ref - 1)) * 100
    avg = err.mean(axis=1)
    return {"sampling_assumption": "uniform within each phone reference interval",
            "mean_delta_pp": float(avg.mean()),
            "central_95_percent_interval_pp": [float(np.quantile(avg, .025)),
                                                 float(np.quantile(avg, .975))]}


def main(data=Path("research-data")):
    data = Path(data)
    model_doc = json.loads((data / "realdenseface-243-train-model-selection.json").read_text())
    sheap_doc = json.loads((data / "sheap-realdenseface-scan-transfer.json").read_text())
    cache = np.load(data / "realdenseface-243-train-pan-transfer-features-full.npz")

    train_manifest = json.loads((data / "realdenseface-av256-train/input-manifest.json").read_text())
    train_ids = [str(row["subject"]) for row in train_manifest["rows"]]
    if train_ids != [str(i) for i in cache["train_subject"]]:
        raise ValueError("Training feature-cache order differs from the frozen manifest")
    sheap_train = sheap_doc["training"]["oof_predictions"]
    if set(train_ids) != set(sheap_train) or len(train_ids) != model_doc["training_subjects"]:
        raise ValueError("SHeaP OOF subjects do not match the scan training manifest")
    selected = model_doc["mlp_selection"]["selected"]
    mlp_train = np.asarray(model_doc["mlp_selection"]["candidate_scores"][selected]["predictions"])
    if mlp_train.shape != (len(train_ids),):
        raise ValueError("Endpoint MLP OOF vector does not match the scan training manifest")
    sheap_train_oof = np.asarray([sheap_train[i]["corrected"] for i in train_ids])
    train_truth = np.asarray([sheap_train[i]["truth"] for i in train_ids])
    if not np.allclose(train_truth, np.asarray(cache["train_truth"]), atol=1e-10):
        raise ValueError("SHeaP and endpoint scan references differ")
    grid = np.linspace(0, 1, 101)
    scores = [mape((1 - w) * mlp_train + w * sheap_train_oof, train_truth) for w in grid]
    weight = float(grid[int(np.argmin(scores))])
    cv_blend = (1 - weight) * mlp_train + weight * sheap_train_oof

    validation_ids = [str(i) for i in cache["val_subject"]]
    mlp_val = np.asarray(model_doc["validation"]["ratio_aware_mlp_5_seed_mean"]["predictions"])
    val_sheap_map = sheap_doc["official_scan_validation"]["predictions"]
    val_sheap = np.asarray([val_sheap_map[i]["corrected"] for i in validation_ids])
    val_truth = np.asarray([val_sheap_map[i]["truth"] for i in validation_ids])
    if not np.allclose(val_truth, cache["val_truth"], atol=1e-10):
        raise ValueError("SHeaP and endpoint validation references differ")
    val_blend = (1 - weight) * mlp_val + weight * val_sheap

    pan_ids = [str(i) for i in cache["pan_subject"]]
    pan_datasets = [str(i) for i in cache["pan_dataset"]]
    mlp_pan = np.asarray(model_doc["pan_shot"]["ratio_aware_mlp_5_seed_mean"]["predictions"])
    phone_map = sheap_doc["phone_external"]["predictions"]
    pan_sheap = np.asarray([phone_map[i]["corrected"] for i in pan_ids])
    pan_fs = np.asarray([phone_map[i]["face_studio"] for i in pan_ids])
    pan_truth = np.asarray([phone_map[i]["truth"] for i in pan_ids])
    pan_interval = [phone_map[i]["ratio_interval"] for i in pan_ids]
    pan_blend = (1 - weight) * mlp_pan + weight * pan_sheap

    output = {
        "method": "linear convex blend of scan-trained endpoint MLP and SHeaP scan-corrected ratio",
        "weight_selection": {"source": "243 official RealDenseFace train subjects only",
             "endpoint_mlp": selected, "grid": grid.tolist(), "sheap_weight": weight,
             "scan_training_oof_mape_percent": mape(cv_blend, train_truth),
             "endpoint_mlp_oof_mape_percent": mape(mlp_train, train_truth),
             "sheap_correction_oof_mape_percent": mape(sheap_train_oof, train_truth)},
        "official_scan_validation": {"n_subjects": len(validation_ids),
             "blend_mape_percent": mape(val_blend, val_truth),
             "endpoint_mlp_mape_percent": mape(mlp_val, val_truth),
             "sheap_correction_mape_percent": mape(val_sheap, val_truth),
             "paired_blend_vs_mlp": paired_delta(val_blend, mlp_val, val_truth, 20261232)},
        "pan_shot_external": {"n_subjects": len(pan_ids),
             "subjects": [{"dataset": d, "subject": i} for d, i in zip(pan_datasets, pan_ids, strict=True)],
             "blend_mape_percent": mape(pan_blend, pan_truth),
             "endpoint_mlp_mape_percent": mape(mlp_pan, pan_truth),
             "sheap_correction_mape_percent": mape(pan_sheap, pan_truth),
             "face_studio_mape_percent": mape(pan_fs, pan_truth),
             "paired_blend_vs_mlp": paired_delta(pan_blend, mlp_pan, pan_truth, 20261233),
             "paired_blend_vs_face_studio": paired_delta(pan_blend, pan_fs, pan_truth, 20261234),
             "reference_interval_sampled_vs_face_studio": interval_delta(
                 pan_blend, pan_fs, pan_interval, 20261235)},
        "caveats": ["Pan Shot is a small previously inspected external cohort.",
                    "Its anatomical reference intervals are broad.",
                    "The endpoint MLP candidate was selected using the same training folds used for its stored OOF predictions.",
                    "The blend weight itself uses scan-training OOF predictions only."],
    }
    destination = data / "realdenseface-scan-model-ensemble.json"
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"weight": weight, "train_oof": output["weight_selection"],
                      "validation": output["official_scan_validation"],
                      "pan_shot": output["pan_shot_external"]}, indent=2))


if __name__ == "__main__":
    main()
