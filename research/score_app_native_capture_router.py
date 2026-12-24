"""Combine the app-native ratio correction with an appearance-based domain gate."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from score_app_native_ratio_head import load_replay, mape, pan_truths
from score_capture_appearance_router import fit_domain_classifier, subject_appearance


def main(root=Path("research-data"), c=0.1):
    data = Path(root)
    train_manifest = json.loads((data / "realdenseface-av256-train/input-manifest.json").read_text())
    val_manifest = json.loads((data / "realdenseface-av256-validation/input-manifest.json").read_text())
    scan_ids = [str(row["subject"]) for row in train_manifest["rows"]]
    val_ids = [str(row["subject"]) for row in val_manifest["rows"]]
    scan = np.asarray([subject_appearance(data, "realdenseface-av256-train", subject)
                       for subject in scan_ids])
    validation = np.asarray([subject_appearance(data, "realdenseface-av256-validation", subject)
                             for subject in val_ids])

    cache_path = data / "realdenseface-243-train-pan-transfer-features-full.npz"
    with np.load(cache_path, allow_pickle=False) as archive:
        phone_sets = archive["pan_dataset"].astype(str)
        phone_ids = archive["pan_subject"].astype(str)
    phone = np.asarray([subject_appearance(data, dataset, subject)
                        for dataset, subject in zip(phone_sets, phone_ids, strict=True)])

    phone_oof_probability = np.zeros(len(phone), dtype=float)
    for held_out in range(len(phone)):
        keep = np.arange(len(phone)) != held_out
        domain_model = fit_domain_classifier(scan, phone[keep], c)
        phone_oof_probability[held_out] = domain_model.predict_proba(phone[held_out:held_out + 1])[0, 1]
    final_model = fit_domain_classifier(scan, phone, c)
    validation_phone_probability = final_model.predict_proba(validation)[:, 1]

    pan_truth = pan_truths(data)
    pan_rows = []
    for dataset in ("pan-shot-final", "pan-shot-fresh"):
        for subject, row in load_replay(data, dataset).items():
            ref = pan_truth.get((dataset, subject))
            if ref is not None:
                pan_rows.append({"dataset": dataset, "subject": subject,
                                 "app": row["ratio"], "corrected": row["correctedRatio"],
                                 "truth": ref["truth"], "interval": ref["interval"]})
    app = np.asarray([row["app"] for row in pan_rows])
    corrected = np.asarray([row["corrected"] for row in pan_rows])
    truth = np.asarray([row["truth"] for row in pan_rows])
    pan_intervals = np.asarray([row["interval"] for row in pan_rows])
    phone_is_phone = phone_oof_probability >= 0.5
    routed = np.where(phone_is_phone, corrected, app)

    val_outputs = json.loads((data / "realdenseface-av256-validation/face-studio-production-app-native.json").read_text())["rows"]
    val_by_subject = {str(row["subject"]): row for row in val_outputs}
    val_refs = json.loads((data / "realdenseface-av256-validation/reference-ratios.json").read_text())["subjects"]
    val_pairs = []
    for index, subject in enumerate(val_ids):
        row = val_by_subject.get(subject)
        if not row or not row.get("fusionFeatures") or subject not in val_refs:
            continue
        estimate = row["estimates"].get("Five views, scan settings")
        if estimate is None or estimate.get("correctedRatio") is None:
            continue
        val_pairs.append((subject, float(estimate["ratio"]), float(estimate["correctedRatio"]),
                          float(val_refs[subject]["ratio"]), float(validation_phone_probability[index])))
    val_app = np.asarray([row[1] for row in val_pairs])
    val_corrected = np.asarray([row[2] for row in val_pairs])
    val_truth = np.asarray([row[3] for row in val_pairs])
    val_is_phone = np.asarray([row[4] >= 0.5 for row in val_pairs])
    val_routed = np.where(val_is_phone, val_corrected, val_app)

    pooled_app = np.r_[app, val_app]
    pooled_correction = np.r_[corrected, val_corrected]
    pooled_route = np.r_[routed, val_routed]
    pooled_truth = np.r_[truth, val_truth]
    rng = np.random.default_rng(20261225)
    sampled_pan_truth = rng.uniform(pan_intervals[:, 0], pan_intervals[:, 1],
                                    size=(50000, len(pan_rows)))
    baseline_pan_errors = np.abs(app[None, :] / sampled_pan_truth - 1) * 100
    routed_pan_errors = np.abs(routed[None, :] / sampled_pan_truth - 1) * 100
    studio_baseline_errors = np.abs(val_app / val_truth - 1) * 100
    pooled_interval_delta = ((routed_pan_errors - baseline_pan_errors).sum(axis=1) +
                             np.sum(studio_baseline_errors - studio_baseline_errors)) / len(pooled_truth)
    midpoint_delta = np.abs(pooled_route / pooled_truth - 1) - np.abs(pooled_app / pooled_truth - 1)
    subject_indices = rng.integers(0, len(midpoint_delta), size=(50000, len(midpoint_delta)))
    subject_bootstrap_delta = midpoint_delta[subject_indices].mean(axis=1) * 100
    output = {
        "protocol": "Phone subjects are classified out of fold; RealDenseFace validation is classified by a domain model trained on RealDenseFace train and all phone images. The ratio correction uses only eight Multiface training labels.",
        "classifier_C": c,
        "phone_oof_classification": {"phone_subjects": len(phone),
                                     "flagged_phone": int(phone_is_phone.sum()),
                                     "probabilities": phone_oof_probability.tolist()},
        "studio_validation_classification": {"usable_subjects": len(val_pairs),
                                             "flagged_phone": int(val_is_phone.sum()),
                                             "probabilities": [row[4] for row in val_pairs]},
        "pan_shot_phone": {"subjects": len(pan_rows), "baseline_mape_percent": mape(app, truth),
                           "corrected_mape_percent": mape(corrected, truth),
                           "routed_mape_percent": mape(routed, truth)},
        "realdenseface_studio_validation": {"subjects": len(val_pairs),
                                            "baseline_mape_percent": mape(val_app, val_truth),
                                            "corrected_mape_percent": mape(val_corrected, val_truth),
                                            "routed_mape_percent": mape(val_routed, val_truth)},
        "pooled_domains": {"subjects": len(pooled_truth),
                           "baseline_mape_percent": mape(pooled_app, pooled_truth),
                           "always_corrected_mape_percent": mape(pooled_correction, pooled_truth),
                           "routed_mape_percent": mape(pooled_route, pooled_truth),
                           "routed_minus_baseline_reference_interval_delta_ci95_pp": [
                               float(np.quantile(pooled_interval_delta, .025)),
                               float(np.quantile(pooled_interval_delta, .975))],
                           "routed_minus_baseline_midpoint_subject_bootstrap_ci95_pp": [
                               float(np.quantile(subject_bootstrap_delta, .025)),
                               float(np.quantile(subject_bootstrap_delta, .975))]},
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
