"""Test a scan-trained SHeaP multi-view ratio correction on held-out scans and phones."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from score_sheap_ratio import load_predictions


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def features(row):
    values = np.asarray(row["per_photo_ratios"], dtype=float)
    if values.shape != (5,) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("SHeaP row must contain five finite positive per-view ratios")
    z = np.log(values)
    return np.asarray([z.mean(), z[0], z.std(), z.max() - z.min(),
                       np.mean(np.abs(z - z.mean()))], dtype=float)


def mape(prediction, truth):
    return float(np.mean(np.abs(np.asarray(prediction) / np.asarray(truth) - 1)) * 100)


def paired_bootstrap(candidate, baseline, truth, seed, draws=20000):
    candidate = np.abs(np.asarray(candidate) / truth - 1) * 100
    baseline = np.abs(np.asarray(baseline) / truth - 1) * 100
    delta = candidate - baseline
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(draws, len(delta)))
    sampled = delta[indices].mean(axis=1)
    return {"candidate_minus_baseline_pp": float(delta.mean()),
            "subject_bootstrap_95_ci_pp": [float(np.quantile(sampled, .025)),
                                            float(np.quantile(sampled, .975))]}


def interval_sampled_delta(candidate, baseline, intervals, seed, draws=20000):
    bounds = np.asarray(intervals, dtype=float)
    if bounds.shape != (len(candidate), 2) or not np.isfinite(bounds).all():
        return None
    rng = np.random.default_rng(seed)
    reference = rng.uniform(bounds[:, 0], bounds[:, 1], size=(draws, len(candidate)))
    delta = (np.abs(np.asarray(candidate)[None, :] / reference - 1) -
             np.abs(np.asarray(baseline)[None, :] / reference - 1)) * 100
    subject_mean = delta.mean(axis=1)
    return {"sampling_assumption": "uniform within each subject reference interval",
            "mean_delta_pp": float(subject_mean.mean()),
            "central_95_percent_interval_pp": [float(np.quantile(subject_mean, .025)),
                                                 float(np.quantile(subject_mean, .975))]}


def cv_predictions(x, y, seed=20261222):
    outer = KFold(n_splits=5, shuffle=True, random_state=seed)
    predictions = np.full(len(y), np.nan)
    selected = []
    for fold, (train, test) in enumerate(outer.split(x)):
        inner = KFold(n_splits=5, shuffle=True, random_state=seed + fold + 1)
        model = GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                             {"ridge__alpha": [.01, .1, 1, 10, 100]},
                             scoring="neg_mean_absolute_percentage_error", cv=inner)
        model.fit(x[train], y[train])
        predictions[test] = model.predict(x[test])
        selected.append(float(model.best_params_["ridge__alpha"]))
    return predictions, selected


def load_capture(path):
    path = Path(path)
    pred = read(path / "sheap-ratio-predictions.json")["subjects"]
    refs = read(path / "shrinkage-results.json")["subjects"]
    app, truth, rows, intervals = {}, {}, {}, {}
    for subject, prediction in pred.items():
        reference = refs.get(subject)
        if reference is None or "ratio" not in prediction:
            continue
        if "ratio" not in reference["reference"]:
            continue
        rows[subject] = prediction
        truth[subject] = float(reference["reference"]["ratio"])
        intervals[subject] = reference["reference"].get("ratio_interval")
        app[subject] = float(reference["predictions"]["Original Face Studio"])
    return rows, truth, app, intervals


def main(data=Path("research-data")):
    data = Path(data)
    train_ref = read(data / "realdenseface-av256-train/reference-ratios.json")["subjects"]
    train_pred = read(data / "realdenseface-av256-train/sheap-ratio-predictions.json")["subjects"]
    train_ids = sorted(set(train_ref) & set(train_pred), key=int)
    train_x = np.stack([features(train_pred[i]) for i in train_ids])
    train_y = np.asarray([float(train_ref[i]["ratio"]) for i in train_ids])
    train_raw = np.asarray([float(train_pred[i]["ratio"]) for i in train_ids])
    cv_pred, cv_alpha = cv_predictions(train_x, train_y)
    final = GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                         {"ridge__alpha": [.01, .1, 1, 10, 100]},
                         scoring="neg_mean_absolute_percentage_error", cv=5)
    final.fit(train_x, train_y)

    validation_ref = read(data / "realdenseface-av256-validation/reference-ratios.json")["subjects"]
    validation_pred = read(data / "realdenseface-av256-validation/sheap-ratio-predictions.json")["subjects"]
    validation_ids = sorted(set(validation_ref) & set(validation_pred), key=int)
    validation_x = np.stack([features(validation_pred[i]) for i in validation_ids])
    validation_y = np.asarray([float(validation_ref[i]["ratio"]) for i in validation_ids])
    validation_raw = np.asarray([float(validation_pred[i]["ratio"]) for i in validation_ids])
    validation_corrected = final.predict(validation_x)

    phone_rows, phone_truth, phone_app, phone_intervals, phone_groups = {}, {}, {}, {}, {}
    for capture in ("pan-shot", "pan-shot-fresh", "pan-shot-final"):
        rows, truth, app, intervals = load_capture(data / capture)
        overlap = set(phone_rows) & set(rows)
        if overlap:
            raise ValueError(f"Phone subjects repeat across capture sets: {sorted(overlap)}")
        phone_rows.update(rows); phone_truth.update(truth); phone_app.update(app); phone_intervals.update(intervals)
        phone_groups[capture] = list(rows)
    phone_ids = sorted(phone_rows, key=int)
    phone_x = np.stack([features(phone_rows[i]) for i in phone_ids])
    phone_y = np.asarray([phone_truth[i] for i in phone_ids])
    phone_raw = np.asarray([float(phone_rows[i]["ratio"]) for i in phone_ids])
    phone_corrected = final.predict(phone_x)
    phone_fs = np.asarray([phone_app[i] for i in phone_ids])
    phone_intervals_ordered = [phone_intervals[i] for i in phone_ids]
    phone_position = {subject: index for index, subject in enumerate(phone_ids)}
    per_capture = {}
    for capture, subjects in phone_groups.items():
        idx = np.asarray([phone_position[i] for i in subjects], dtype=int)
        per_capture[capture] = {"n_subjects": len(idx),
            "raw_sheap_mape_percent": mape(phone_raw[idx], phone_y[idx]),
            "corrected_mape_percent": mape(phone_corrected[idx], phone_y[idx]),
            "face_studio_mape_percent": mape(phone_fs[idx], phone_y[idx]),
            "paired_vs_face_studio": paired_bootstrap(phone_corrected[idx], phone_fs[idx], phone_y[idx],
                                                         20261227 + len(idx))}

    native = read(data / "native-multiface-all-frozen-results.json")["subjects"]
    multiface_rows, multiface_truth, multiface_fs, multiface_groups = {}, {}, {}, {}
    for capture in ("multiface-holdout", "multiface-expansion", "multiface-fresh-v1", "multiface-fresh-v2"):
        rows = load_predictions(data, data / capture)
        multiface_groups[capture] = []
        for subject, row in rows.items():
            if ("ratio" not in row or subject not in native or
                    "Original Face Studio" not in native[subject]["predictions"]):
                continue
            if subject in multiface_rows:
                raise ValueError(f"MultiFace subject repeated across capture groups: {subject}")
            multiface_rows[subject] = row
            multiface_truth[subject] = float(native[subject]["reference"]["ratio"])
            multiface_fs[subject] = float(native[subject]["predictions"]["Original Face Studio"])
            multiface_groups[capture].append(subject)
    multiface_ids = sorted(multiface_rows, key=int)
    multiface_x = np.stack([features(multiface_rows[i]) for i in multiface_ids])
    multiface_y = np.asarray([multiface_truth[i] for i in multiface_ids])
    multiface_raw = np.asarray([float(multiface_rows[i]["ratio"]) for i in multiface_ids])
    multiface_corrected = final.predict(multiface_x)
    multiface_app = np.asarray([multiface_fs[i] for i in multiface_ids])
    multiface_position = {subject: index for index, subject in enumerate(multiface_ids)}
    multiface_by_capture = {}
    for capture, subjects in multiface_groups.items():
        idx = np.asarray([multiface_position[i] for i in subjects], dtype=int)
        if not len(idx):
            continue
        multiface_by_capture[capture] = {"n_subjects": len(idx),
            "raw_sheap_mape_percent": mape(multiface_raw[idx], multiface_y[idx]),
            "corrected_mape_percent": mape(multiface_corrected[idx], multiface_y[idx]),
            "face_studio_mape_percent": mape(multiface_app[idx], multiface_y[idx])}
    blend_oof = np.full(len(multiface_ids), np.nan)
    blend_weights = {}
    weight_grid = np.linspace(0, 1, 21)
    for heldout, subjects in multiface_groups.items():
        test = np.asarray([multiface_position[i] for i in subjects if i in multiface_position], dtype=int)
        if not len(test):
            continue
        train = np.asarray([j for j, subject in enumerate(multiface_ids)
                            if subject not in set(subjects)], dtype=int)
        candidate_scores = []
        for weight in weight_grid:
            blended = np.exp((1 - weight) * np.log(multiface_app[train]) +
                             weight * np.log(multiface_corrected[train]))
            candidate_scores.append(mape(blended, multiface_y[train]))
        weight = float(weight_grid[int(np.argmin(candidate_scores))])
        blend_weights[heldout] = weight
        blend_oof[test] = np.exp((1 - weight) * np.log(multiface_app[test]) +
                                 weight * np.log(multiface_corrected[test]))
    transfer_weight = float(np.mean(list(blend_weights.values())))
    phone_blend = np.exp((1 - transfer_weight) * np.log(phone_fs) +
                         transfer_weight * np.log(phone_corrected))

    output = {
        "method": "SHeaP five-view per-photo ratio features with scan-trained ridge correction",
        "training": {"dataset": "RealDenseFace-Ava256 official train", "n_subjects": len(train_ids),
                     "nested_subject_cv_mape_percent": mape(cv_pred, train_y),
                     "raw_sheap_nested_cv_mape_percent": mape(train_raw, train_y),
                     "selected_alpha_by_outer_fold": cv_alpha,
                     "final_alpha": float(final.best_params_["ridge__alpha"]),
                     "oof_predictions": {i: {"truth": float(train_y[j]),
                                               "raw_sheap": float(train_raw[j]),
                                               "corrected": float(cv_pred[j])}
                                         for j, i in enumerate(train_ids)}},
        "official_scan_validation": {"n_subjects": len(validation_ids),
             "raw_sheap_mape_percent": mape(validation_raw, validation_y),
             "corrected_mape_percent": mape(validation_corrected, validation_y),
             "paired_vs_raw": paired_bootstrap(validation_corrected, validation_raw, validation_y, 20261223),
             "predictions": {i: {"truth": float(validation_y[j]), "raw_sheap": float(validation_raw[j]),
                                  "corrected": float(validation_corrected[j])}
                             for j, i in enumerate(validation_ids)}},
        "phone_external": {"n_subjects": len(phone_ids), "subjects": phone_ids,
             "raw_sheap_mape_percent": mape(phone_raw, phone_y),
             "corrected_mape_percent": mape(phone_corrected, phone_y),
             "face_studio_mape_percent": mape(phone_fs, phone_y),
             "paired_vs_raw": paired_bootstrap(phone_corrected, phone_raw, phone_y, 20261224),
             "paired_vs_face_studio": paired_bootstrap(phone_corrected, phone_fs, phone_y, 20261225),
             "reference_interval_sampled_vs_face_studio": interval_sampled_delta(
                 phone_corrected, phone_fs, phone_intervals_ordered, 20261226),
             "multiface_blend_weight_phone_transfer": {
                 "sheap_weight_selected_as_mean_of_multiface_leave_one_cohort_out_weights": transfer_weight,
                 "blended_mape_percent": mape(phone_blend, phone_y),
                 "face_studio_mape_percent": mape(phone_fs, phone_y),
                 "sheap_correction_mape_percent": mape(phone_corrected, phone_y),
                 "paired_vs_face_studio": paired_bootstrap(phone_blend, phone_fs, phone_y, 20261230),
                 "reference_interval_sampled_vs_face_studio": interval_sampled_delta(
                     phone_blend, phone_fs, phone_intervals_ordered, 20261231)},
             "by_capture": per_capture,
             "predictions": {i: {"truth": float(phone_y[j]), "sheap": float(phone_raw[j]),
                                  "corrected": float(phone_corrected[j]), "face_studio": float(phone_fs[j]),
                                  "ratio_interval": phone_intervals[i]}
                             for j, i in enumerate(phone_ids)}},
        "multiface_scan_external": {"n_subjects": len(multiface_ids), "subjects": multiface_ids,
             "raw_sheap_mape_percent": mape(multiface_raw, multiface_y),
             "corrected_mape_percent": mape(multiface_corrected, multiface_y),
             "face_studio_mape_percent": mape(multiface_app, multiface_y),
             "paired_vs_face_studio": paired_bootstrap(multiface_corrected, multiface_app,
                                                        multiface_y, 20261228),
             "by_capture": multiface_by_capture,
             "leave_one_cohort_out_blend": {
                 "method": "log-space blend of Face Studio and scan-trained SHeaP correction",
                 "weight_grid": weight_grid.tolist(), "selected_sheap_weight_by_heldout_cohort": blend_weights,
                 "mape_percent": mape(blend_oof, multiface_y),
                 "face_studio_mape_percent": mape(multiface_app, multiface_y),
                 "paired_vs_face_studio": paired_bootstrap(blend_oof, multiface_app,
                                                            multiface_y, 20261229)},
             "predictions": {i: {"truth": float(multiface_y[j]), "sheap": float(multiface_raw[j]),
                                  "corrected": float(multiface_corrected[j]),
                                  "face_studio": float(multiface_app[j]),
                                  "blend_oof": float(blend_oof[j])}
                             for j, i in enumerate(multiface_ids)}},
        "caveats": ["Pan Shot anatomical references have wide subject-specific intervals.",
                    "RealDenseFace endpoint labels are UV-transferred from registered scans.",
                    "This evaluates ratio correction, not dense surface reconstruction."],
    }
    destination = data / "sheap-realdenseface-scan-transfer.json"
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
