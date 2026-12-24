"""Evaluate a Face Studio-native ratio correction trained on AST-Face.

AST results use fixed-lambda subject-held-out predictions. Pan Shot and
RealDenseFace are external transfer cohorts and do not select the model.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from score_app_native_phone_transfer import main as phone_transfer_main
from score_app_native_ratio_head import fit, load_replay, mape, pan_truths, predict


def paired_delta(candidate, baseline, truth, seed=20261227):
    delta = (np.abs(candidate / truth - 1) - np.abs(baseline / truth - 1)) * 100
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(50_000, len(delta)))
    bootstrap = delta[indices].mean(axis=1)
    return {
        "mean_delta_pp": float(delta.mean()),
        "subject_bootstrap_ci95_pp": [float(np.quantile(bootstrap, .025)),
                                       float(np.quantile(bootstrap, .975))],
        "candidate_wins": int(np.sum(delta < 0)),
        "subjects": int(len(delta)),
    }


def appearance_features(folder):
    views = []
    for index in range(5):
        image = cv2.imread(str(folder / f"{index}.png"), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(folder / f"{index}.png")
        blue, green, red = cv2.split(image)
        height, width = image.shape[:2]
        gray = np.floor(.299 * red + .587 * green + .114 * blue + .5).astype(np.uint8)
        maximum = np.maximum(np.maximum(red, green), blue).astype(float)
        minimum = np.minimum(np.minimum(red, green), blue).astype(float)
        saturation = np.floor(np.where(maximum > 0,
                                       (maximum - minimum) * 255 / np.maximum(maximum, 1), 0) + .5)
        quantiles = np.percentile(gray, [5, 50, 95])
        gray_float = gray.astype(np.float64)
        laplacian = cv2.filter2D(gray_float, -1,
                                 np.asarray([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=float),
                                 borderType=cv2.BORDER_REFLECT_101)
        sobel_x = cv2.filter2D(gray_float, -1,
                               np.asarray([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float),
                               borderType=cv2.BORDER_REFLECT_101)
        sobel_y = cv2.filter2D(gray_float, -1,
                               np.asarray([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=float),
                               borderType=cv2.BORDER_REFLECT_101)
        sharpness = float(laplacian.var())
        edges = float((sobel_x * sobel_x + sobel_y * sobel_y > 360 ** 2).mean())
        views.append([np.log(width), np.log(height), width / height,
                      gray_float.mean(), gray_float.std(), *quantiles,
                      saturation.mean(), saturation.std(),
                      np.log1p(sharpness), edges])
    values = np.asarray(views, dtype=float)
    return np.r_[values.mean(axis=0), values.std(axis=0)]


def fit_capture_classifier(studio, phone):
    x = np.concatenate((studio, phone), axis=0)
    y = np.r_[np.zeros(len(studio), dtype=int), np.ones(len(phone), dtype=int)]
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=.1, class_weight="balanced", max_iter=2000,
                           random_state=20261230),
    )
    return model.fit(x, y)


def main(root=Path("research-data"), ridge_lambda=1000.0, router_model_output=None):
    data = Path(root)
    replay = json.loads((data / "ast-face-five-photo-ratio-production-app-native.json").read_text())["rows"]
    references = json.loads((data / "ast-face-five-photo-ratio-baseline.json").read_text())["rows"]
    truth_by_subject = {str(row["subject"]): float(row["reference"]["ratio"])
                        for row in references}
    rows = [row for row in replay
            if row.get("fusionFeatures") and
            "Five views, scan settings" in row.get("estimates", {}) and
            str(row["subject"]) in truth_by_subject]
    x = np.asarray([row["fusionFeatures"] for row in rows], dtype=float)
    app = np.asarray([row["estimates"]["Five views, scan settings"]["ratio"]
                      for row in rows], dtype=float)
    truth = np.asarray([truth_by_subject[str(row["subject"])] for row in rows])
    target = np.log(truth / app)

    ast_oof = np.empty(len(rows))
    for held in range(len(rows)):
        keep = np.arange(len(rows)) != held
        model = fit(x[keep], target[keep], ridge_lambda)
        ast_oof[held] = app[held] * np.exp(predict(model, x[held:held + 1])[0])
    full_model = fit(x, target, ridge_lambda)
    uv_results = json.loads((data / "dense-benchmark/all/results.json").read_text())["uvfacefusion"]
    uv_by_subject = {str(subject): float(prediction)
                     for subject, prediction in zip(uv_results["subjects"],
                                                   uv_results["predictions"], strict=True)}
    paired_ids = [str(row["subject"]) for row in rows if str(row["subject"]) in uv_by_subject]
    app_by_subject = {str(row["subject"]): float(row["estimates"]["Five views, scan settings"]["ratio"])
                      for row in rows}
    ast_truth_by_subject = truth_by_subject
    uv_matched_mape = mape(
        np.asarray([uv_by_subject[subject] for subject in paired_ids]),
        np.asarray([ast_truth_by_subject[subject] for subject in paired_ids]))
    app_matched_mape = mape(
        np.asarray([app_by_subject[subject] for subject in paired_ids]),
        np.asarray([ast_truth_by_subject[subject] for subject in paired_ids]))

    pan_truth_map = pan_truths(data)
    pan_rows = []
    for dataset in ("pan-shot-final", "pan-shot-fresh"):
        for subject, row in load_replay(data, dataset).items():
            reference = pan_truth_map.get((dataset, subject))
            if reference is not None:
                pan_rows.append((row, reference["truth"]))
    pan_app = np.asarray([row["ratio"] for row, _ in pan_rows])
    pan_truth = np.asarray([label for _, label in pan_rows])
    pan_x = np.asarray([row["fusionFeatures"] for row, _ in pan_rows])
    pan_ast = pan_app * np.exp(predict(full_model, pan_x))

    validation = data / "realdenseface-av256-validation"
    studio_replay = json.loads((validation / "face-studio-production-app-native.json").read_text())["rows"]
    studio_refs = json.loads((validation / "reference-ratios.json").read_text())["subjects"]
    studio_rows = [row for row in studio_replay
                   if row.get("fusionFeatures") and
                   "Five views, scan settings" in row.get("estimates", {}) and
                   str(row["subject"]) in studio_refs]
    studio_app = np.asarray([row["estimates"]["Five views, scan settings"]["ratio"]
                             for row in studio_rows])
    studio_truth = np.asarray([studio_refs[str(row["subject"])]["ratio"]
                               for row in studio_rows])
    studio_x = np.asarray([row["fusionFeatures"] for row in studio_rows])
    studio_ast = studio_app * np.exp(predict(full_model, studio_x))

    phone_buffer = io.StringIO()
    with contextlib.redirect_stdout(phone_buffer):
        phone_transfer_main(data)
    phone_transfer = json.loads(phone_buffer.getvalue())
    phone_rows = [row for result in phone_transfer["cross_capture_adaptation"].values()
                  for row in result["held_out_rows"]]
    phone_app = np.asarray([row["app"] for row in phone_rows])
    phone_candidate = np.asarray([row["blended"] for row in phone_rows])
    phone_truth = np.asarray([row["truth"] for row in phone_rows])

    # Train an image-only studio-vs-phone router with AST-Face included in the
    # studio class. Each AST and phone subject gets an out-of-fold probability.
    scan_manifest = json.loads((data / "realdenseface-av256-train/input-manifest.json").read_text())["rows"]
    scan_features = np.asarray([
        appearance_features(data / "realdenseface-av256-train/captures" / str(row["subject"]))
        for row in scan_manifest
    ])
    ast_features_by_subject = {
        str(row["subject"]): appearance_features(data / "ratio-original-frames" / str(row["subject"]))
        for row in replay
    }
    browser_appearance = json.loads(
        (data / "ast-face-five-photo-ratio-production-browser-appearance.json").read_text())["rows"]
    browser_features = {str(row["subject"]): np.asarray(row["appearanceFeatures"], dtype=float)
                        for row in browser_appearance if row.get("appearanceFeatures")}
    browser_python_deltas = [
        np.max(np.abs(ast_features_by_subject[subject] - browser_features[subject]))
        for subject in browser_features
    ]
    ast_appearance = np.asarray([ast_features_by_subject[str(row["subject"])] for row in rows])
    phone_keyed = {}
    for dataset in ("pan-shot-final", "pan-shot-fresh"):
        for subject in load_replay(data, dataset):
            if (dataset, subject) in pan_truth_map:
                phone_keyed[(dataset, subject)] = appearance_features(
                    data / dataset / "captures" / subject)
    phone_x = np.asarray(list(phone_keyed.values()))
    phone_keys = list(phone_keyed)

    ast_phone_probability = np.empty(len(rows))
    for held in range(len(rows)):
        keep_ast = np.arange(len(rows)) != held
        classifier = fit_capture_classifier(
            np.concatenate((scan_features, ast_appearance[keep_ast])), phone_x)
        ast_phone_probability[held] = classifier.predict_proba(
            ast_appearance[held:held + 1])[0, 1]
    phone_phone_probability = np.empty(len(phone_keys))
    for held in range(len(phone_keys)):
        keep_phone = np.arange(len(phone_keys)) != held
        classifier = fit_capture_classifier(
            np.concatenate((scan_features, np.asarray(list(ast_features_by_subject.values())))),
            phone_x[keep_phone])
        phone_phone_probability[held] = classifier.predict_proba(
            phone_x[held:held + 1])[0, 1]
    final_router = fit_capture_classifier(
        np.concatenate((scan_features, np.asarray(list(ast_features_by_subject.values())))),
        phone_x)
    if router_model_output is not None:
        scaler = final_router.named_steps["standardscaler"]
        logistic = final_router.named_steps["logisticregression"]
        model_source = (
            "/** Research-only image appearance classifier for studio vs phone capture routing. */\n"
            "export const captureDomainRouterModel = {\n"
            f"  trainingStudioSubjects: {len(scan_features) + len(ast_features_by_subject)},\n"
            f"  trainingPhoneSubjects: {len(phone_x)},\n"
            f"  featureMean: {json.dumps(scaler.mean_.tolist())},\n"
            f"  featureScale: {json.dumps(scaler.scale_.tolist())},\n"
            f"  intercept: {float(logistic.intercept_[0])!r},\n"
            f"  weights: {json.dumps(logistic.coef_[0].tolist())},\n"
            "} as const;\n"
        )
        Path(router_model_output).write_text(model_source, encoding="utf-8")
    phone_probability_by_key = dict(zip(phone_keys, phone_phone_probability, strict=True))
    # Use the AST expert for a studio classification and the cross-capture
    # phone expert for a phone classification. AST rows remain held out above.
    phone_prob_for_rows = np.asarray([
        phone_probability_by_key[(row["dataset"], row["subject"])] for row in phone_rows])
    ast_selection_rows = json.loads(
        (data / "ast-face-five-photo-ratio-production-router-selection.json").read_text())["rows"]
    ast_selection = {str(row["subject"]): "selectedYaws" in row.get("captureRouterSelection", {})
        for row in ast_selection_rows}
    phone_selection = {}
    for dataset in ("pan-shot-final", "pan-shot-fresh"):
        selection_rows = json.loads(
            (data / dataset / "face-studio-production-router-selection.json").read_text())["rows"]
        for row in selection_rows:
            phone_selection[(dataset, str(row["subject"]))] = (
                "selectedYaws" in row.get("captureRouterSelection", {}))
    phone_selected = np.asarray([
        phone_selection.get((row["dataset"], row["subject"]), False) for row in phone_rows])
    routed_phone = np.where((phone_prob_for_rows >= .5) & phone_selected,
                            phone_candidate, phone_app)
    ast_selected = np.asarray([ast_selection.get(str(row["subject"]), False) for row in rows])
    routed_ast = np.where((ast_phone_probability < .5) & ast_selected, ast_oof, app)

    val_manifest = json.loads((data / "realdenseface-av256-validation/input-manifest.json").read_text())["rows"]
    val_subjects = [str(row["subject"]) for row in val_manifest]
    val_x = np.asarray([
        appearance_features(data / "realdenseface-av256-validation/captures" / subject)
        for subject in val_subjects
    ])
    val_probability = final_router.predict_proba(val_x)[:, 1]
    val_probability_by_subject = dict(zip(val_subjects, val_probability, strict=True))
    studio_appearance_probability = np.asarray([
        val_probability_by_subject[str(row["subject"])] for row in studio_rows])
    validation_selection_rows = json.loads(
        (validation / "face-studio-production-router-selection.json").read_text())["rows"]
    validation_selection = {str(row["subject"]): "selectedYaws" in row.get("captureRouterSelection", {})
        for row in validation_selection_rows}
    studio_selected = np.asarray([
        validation_selection.get(str(row["subject"]), False) for row in studio_rows])
    routed_studio = np.where((studio_appearance_probability < .5) & studio_selected,
                             studio_ast, studio_app)

    router_app = np.r_[app, phone_app, studio_app]
    router_candidate = np.r_[routed_ast, routed_phone, routed_studio]
    router_truth = np.r_[truth, phone_truth, studio_truth]
    phone_intervals = np.asarray([row["interval"] for row in phone_rows], dtype=float)
    interval_rng = np.random.default_rng(20261231)
    sampled_phone_truth = interval_rng.uniform(
        phone_intervals[:, 0], phone_intervals[:, 1], size=(50_000, len(phone_rows)))
    phone_interval_delta = (
        np.abs(routed_phone[None, :] / sampled_phone_truth - 1) -
        np.abs(phone_app[None, :] / sampled_phone_truth - 1)) * 100
    fixed_delta = np.r_[
        (np.abs(routed_ast / truth - 1) - np.abs(app / truth - 1)) * 100,
        (np.abs(routed_studio / studio_truth - 1) -
         np.abs(studio_app / studio_truth - 1)) * 100,
    ]
    interval_mean_delta = (phone_interval_delta.sum(axis=1) + fixed_delta.sum()) / len(router_truth)

    pooled_app = np.r_[phone_app, studio_app]
    pooled_candidate = np.r_[phone_candidate, studio_ast]
    pooled_truth = np.r_[phone_truth, studio_truth]
    return {
        "protocol": ("AST ratio correction uses fixed lambda=1000 and leave-one-subject-out predictions. "
                     "Pan Shot phone predictions use reciprocal capture-group adaptation. The capture "
                     "router is balanced logistic regression on five-view image appearance; AST and "
                     "Pan Shot router probabilities are subject-held-out, and RealDenseFace validation "
                     "uses a router trained on the RealDenseFace train, AST-Face, and Pan Shot captures."),
        "ridge_lambda": ridge_lambda,
        "ast_subjects": len(rows),
        "ast_face_studio_mape_percent": mape(app, truth),
        "ast_corrected_loso_mape_percent": mape(ast_oof, truth),
        "ast_corrected_loso_comparison": paired_delta(ast_oof, app, truth),
        "uvfacefusion_ast_matched_subject_mape_percent": uv_matched_mape,
        "ast_face_studio_matched_subject_mape_percent": app_matched_mape,
        "ast_subjects_matched_to_uvfacefusion": len(paired_ids),
        "pan_shot_external": {
            "face_studio_mape_percent": mape(pan_app, pan_truth),
            "ast_corrected_mape_percent": mape(pan_ast, pan_truth),
            "comparison": paired_delta(pan_ast, pan_app, pan_truth, 20261228),
        },
        "realdenseface_external": {
            "subjects": len(studio_rows),
            "face_studio_mape_percent": mape(studio_app, studio_truth),
            "ast_corrected_mape_percent": mape(studio_ast, studio_truth),
            "comparison": paired_delta(studio_ast, studio_app, studio_truth, 20261229),
        },
        "phone_studio_specialist_pool": {
            "subjects": len(pooled_truth),
            "face_studio_mape_percent": mape(pooled_app, pooled_truth),
            "cohort_selected_specialists_mape_percent": mape(pooled_candidate, pooled_truth),
            "comparison": paired_delta(pooled_candidate, pooled_app, pooled_truth, 20261230),
        },
        "appearance_router_with_ast_studio_training": {
            "classifier": "standardized balanced logistic regression, C=0.1, threshold=0.5",
            "features": "per-view log dimensions, aspect ratio, grayscale mean/std/quantiles, saturation mean/std, log Laplacian variance, and Sobel edge fraction; mean and standard deviation over five views",
            "python_browser_descriptor_max_abs_error": float(max(browser_python_deltas)),
            "threshold": .5,
            "ast_subject_heldout_flagged_phone": int(np.sum(ast_phone_probability >= .5)),
            "ast_subjects": len(ast_phone_probability),
            "ast_subjects_with_five_view_coverage": int(ast_selected.sum()),
            "pan_subject_heldout_flagged_phone": int(np.sum(phone_phone_probability >= .5)),
            "pan_subjects": len(phone_phone_probability),
            "pan_subjects_with_five_view_coverage": int(phone_selected.sum()),
            "realdenseface_validation_flagged_phone": int(np.sum(studio_appearance_probability >= .5)),
            "realdenseface_validation_subjects": len(studio_appearance_probability),
            "realdenseface_validation_with_five_view_coverage": int(studio_selected.sum()),
            "pooled_subjects": len(router_truth),
            "pooled_face_studio_mape_percent": mape(router_app, router_truth),
            "pooled_routed_mape_percent": mape(router_candidate, router_truth),
            "pooled_comparison": paired_delta(router_candidate, router_app, router_truth, 20261231),
            "pooled_reference_interval_delta_ci95_pp": [
                float(np.quantile(interval_mean_delta, .025)),
                float(np.quantile(interval_mean_delta, .975)),
            ],
        },
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-router-ts", type=Path)
    args = parser.parse_args()
    print(json.dumps(main(router_model_output=args.export_router_ts), indent=2))
