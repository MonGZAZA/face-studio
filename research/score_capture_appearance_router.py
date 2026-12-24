"""Measure a label-free capture-style router for studio MLP vs Face Studio."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def subject_appearance(data: Path, dataset: str, subject: str) -> np.ndarray:
    """Summarize five original frames with dimensions, tone, saturation and sharpness."""
    per_view = []
    for view in range(5):
        path = data / dataset / "captures" / str(subject) / f"{view}.png"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        height, width = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        quantiles = np.percentile(gray, [5, 50, 95])
        laplacian_variance = cv2.Laplacian(gray, cv2.CV_64F).var()
        edge_fraction = float((cv2.Canny(gray, 70, 140) > 0).mean())
        per_view.append([np.log(width), np.log(height), width / height,
                         gray.mean(), gray.std(), *quantiles,
                         hsv[:, :, 1].mean(), hsv[:, :, 1].std(),
                         np.log1p(laplacian_variance), edge_fraction])
    values = np.asarray(per_view, dtype=float)
    return np.r_[values.mean(axis=0), values.std(axis=0)]


def fit_domain_classifier(scan: np.ndarray, phone: np.ndarray, c: float):
    features = np.concatenate((scan, phone), axis=0)
    labels = np.r_[np.zeros(len(scan), dtype=int), np.ones(len(phone), dtype=int)]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced",
                                                               max_iter=2000, random_state=20261230))
    return model.fit(features, labels)


def mape(prediction, truth) -> float:
    return float(np.mean(np.abs(np.asarray(prediction) / np.asarray(truth) - 1) * 100))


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
    if not cache_path.is_file():
        raise FileNotFoundError("Run the full RealDenseFace scorer to create its feature cache first")
    with np.load(cache_path, allow_pickle=True) as cache:
        phone_sets = cache["pan_dataset"].astype(str)
        phone_ids = cache["pan_subject"].astype(str)
        app = cache["pan_app"].astype(float)
        phone_truth = cache["pan_truth"].astype(float)
    phone = np.asarray([subject_appearance(data, dataset, subject)
                        for dataset, subject in zip(phone_sets, phone_ids, strict=True)])

    model_selection = json.loads((data / "realdenseface-243-train-model-selection.json").read_text())
    phone_mlp = np.asarray(model_selection["pan_shot"]["ratio_aware_mlp_5_seed_mean"]["predictions"], dtype=float)
    validation_mlp = np.asarray(model_selection["validation"]["ratio_aware_mlp_5_seed_mean"]["predictions"], dtype=float)
    validation_truth = np.asarray(model_selection["validation"]["ratio_aware_mlp_5_seed_mean"]["truth"], dtype=float)
    app_rows = json.loads((data / "realdenseface-av256-validation/face-studio-replay.json").read_text())["rows"]
    app_by_subject = {str(row["subject"]): float(row["ratio"]) for row in app_rows
                      if row.get("ratio") is not None}
    validation_app = np.asarray([app_by_subject.get(subject, np.nan) for subject in val_ids])
    app_mask = np.isfinite(validation_app)

    # Each phone subject is classified by a model that has not seen its five images.
    phone_oof_probability = np.zeros(len(phone), dtype=float)
    for held_out in range(len(phone)):
        keep = np.asarray([index for index in range(len(phone)) if index != held_out], dtype=int)
        model = fit_domain_classifier(scan, phone[keep], c)
        phone_oof_probability[held_out] = model.predict_proba(phone[held_out:held_out + 1])[0, 1]
    final_model = fit_domain_classifier(scan, phone, c)
    validation_phone_probability = final_model.predict_proba(validation)[:, 1]

    phone_is_mobile = phone_oof_probability >= 0.5
    validation_is_mobile = validation_phone_probability >= 0.5
    routed_phone = np.where(phone_is_mobile, app, phone_mlp)
    routed_validation = np.where(validation_is_mobile[app_mask], validation_app[app_mask],
                                 validation_mlp[app_mask])

    output = {
        "protocol": "Balanced logistic capture classifier on five-view image appearance; each phone subject classified out of fold; Face Studio used for predicted phone input and scan-trained MLP otherwise.",
        "features": "per-view log dimensions, aspect ratio, grayscale mean/std/quantiles, HSV saturation mean/std, log Laplacian variance and edge fraction; mean and standard deviation across five views",
        "classifier": {"C": c, "scan_training_subjects": len(scan), "phone_training_subjects": len(phone),
                       "validation_studio_subjects": len(validation)},
        "phone_subject_oof_detection": {"detected_phone": int(phone_is_mobile.sum()), "phone_subjects": len(phone),
                                        "balanced_accuracy": float(balanced_accuracy_score(
                                            np.ones(len(phone), dtype=int), phone_is_mobile.astype(int))),
                                        "probability_threshold": 0.5,
                                        "probabilities": phone_oof_probability.tolist()},
        "held_out_validation_studio": {"flagged_as_phone": int(validation_is_mobile.sum()),
                                       "validation_subjects": len(validation),
                                       "exact_frame_subjects_with_face_studio": int(app_mask.sum()),
                                       "face_studio_mape_percent": mape(validation_app[app_mask],
                                                                        validation_truth[app_mask]),
                                       "mlp_mape_percent": mape(validation_mlp[app_mask],
                                                                validation_truth[app_mask]),
                                       "routed_mape_percent": mape(routed_validation,
                                                                  validation_truth[app_mask])},
        "phone_subject_oof_routing": {"face_studio_mape_percent": mape(app, phone_truth),
                                      "mlp_mape_percent": mape(phone_mlp, phone_truth),
                                      "routed_mape_percent": mape(routed_phone, phone_truth)},
        "capture_sets": {name: int(np.sum(phone_sets == name)) for name in sorted(set(phone_sets))},
        "caveats": ["Only 15 eligible Pan Shot subjects provide the phone class.",
                    "The validation cohort is one controlled studio dataset, not arbitrary phone capture.",
                    "This measures routing feasibility and is not a production deployment result."],
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c", type=float, default=0.1)
    args = parser.parse_args()
    main(c=args.c)
