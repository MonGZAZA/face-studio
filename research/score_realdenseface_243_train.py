"""Train five-view endpoint heads on 243 scan identities; test official val and Pan Shot."""
from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold

import score_endpoint_offset_head as endpoint
import score_endpoint_ratio_loss as ratio_loss
import score_endpoint_set_invariant as feature_builder
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors


def case_rows(data, dataset, manifest_path, reference_path, detector, template, faces, uvs, anchors, cameras=None,
              subjects=None, skipped=None, allow_missing_views=False):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if subjects is not None:
        subjects = {str(subject) for subject in subjects}
        manifest["rows"] = [row for row in manifest["rows"] if str(row["subject"]) in subjects]
    references = json.loads(reference_path.read_text(encoding="utf-8"))
    reference_map = references.get("subjects", {})
    output = []
    total = len(manifest["rows"])
    for index, item in enumerate(manifest["rows"], start=1):
        subject = str(item["subject"])
        reference = item.get("reference") or reference_map[subject]
        camera_photos = item.get("photos", [])
        if camera_photos and isinstance(camera_photos[0], str):
            source_subject = reference["source_subject"]
            camera_rows = reference.get("camera_views", [])
            camera_ids = [str(row["camera_id"]) for row in camera_rows]
            if not camera_ids:
                camera_ids = [str(camera_id) for camera_id in reference["camera_ids"]]
            camera_photos = []
            for view, camera_id in enumerate(camera_ids):
                camera = cameras[source_subject][camera_id]
                extrinsics = np.column_stack((np.asarray(camera["R"], dtype=float), np.asarray(camera["t"], dtype=float))).tolist()
                camera_photos.append({"view": view, "intrinsics": camera["K"], "extrinsics": extrinsics})
        try:
            base = feature_builder.set_invariant_base(data, dataset, subject, detector, template, faces, uvs, anchors,
                                                       allow_missing_views=allow_missing_views)
            row = {**item, "dataset": dataset, "subject": subject, "uvs": uvs, "photos": camera_photos}
            points = endpoint.registered_reference(data, row, base, reference["reference_points_world"], template)
        except (FileNotFoundError, ValueError) as error:
            if skipped is None:
                raise
            skipped.append({"subject": subject, "reason": str(error)})
            continue
        eye = np.linalg.norm(base["points"][2] - base["points"][3])
        truth_ratio = float(reference["ratio"])
        target_delta = (points - base["points"]) / eye
        output.append({**base, "target_delta": target_delta.reshape(-1), "truth_ratio": truth_ratio,
                       "reference_points": points, "source_subject": reference.get("source_subject", subject)})
        if index == 1 or index % 25 == 0 or index == total:
            print(f"{dataset}: prepared {index}/{total} subject rows", flush=True)
    return output


def ratio_predictions(rows, offsets):
    return ratio_loss.apply(rows, offsets)


def score(rows, predictions):
    truth = np.asarray([row["truth_ratio"] for row in rows])
    errors = np.abs(predictions / truth - 1) * 100
    return {"mape_percent": float(errors.mean()), "median_percent": float(np.median(errors)),
            "p90_percent": float(np.quantile(errors, .9)), "predictions": predictions.tolist(),
            "truth": truth.tolist(), "errors_percent": errors.tolist()}


def paired_bootstrap(candidate, baseline, truth, seed=20261230):
    candidate_error = np.abs(np.asarray(candidate) / truth - 1) * 100
    baseline_error = np.abs(np.asarray(baseline) / truth - 1) * 100
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(truth), size=(20000, len(truth)))
    delta = (candidate_error[indices] - baseline_error[indices]).mean(axis=1)
    return {"mean_delta_pp": float(np.mean(candidate_error - baseline_error)),
            "bootstrap_ci95_pp": [float(np.quantile(delta, .025)), float(np.quantile(delta, .975))]}


def main(root=Path("research-data"), completed_train_only=False, save_feature_cache=False):
    # Pin CPU training scheduling; torch.manual_seed alone left small
    # fold-to-fold variation under the host's default MKL thread pool.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    dataset = "realdenseface-av256-train"
    train_manifest = data / dataset / "input-manifest.json"
    train_refs = data / dataset / "reference-ratios.json"
    train_subjects = None
    train_skipped = []
    if completed_train_only:
        output_root = data / "dense-benchmark" / "uvfacefusion" / f"{dataset}-all" / "subjects"
        train_subjects = [path.name for path in output_root.iterdir()
                          if path.is_dir() and (path / "result.ply").is_file()]
        if len(train_subjects) < 25:
            raise ValueError(f"Only {len(train_subjects)} completed training meshes; refusing an unstable preview")
    train = case_rows(data, dataset, train_manifest, train_refs, detector, template, faces, uvs, anchors,
                      subjects=train_subjects, skipped=train_skipped, allow_missing_views=True)

    val_dataset = "realdenseface-av256-validation"
    val_root = data / val_dataset
    validation_manifest = json.loads((val_root / "input-manifest.json").read_text(encoding="utf-8"))
    validation_refs = json.loads((val_root / "reference-ratios.json").read_text(encoding="utf-8"))
    cameras = json.loads((data / "RealDenseFace-Ava256/metadata/cameras.json").read_text(encoding="utf-8"))
    validation = case_rows(data, val_dataset, val_root / "input-manifest.json", val_root / "reference-ratios.json",
                           detector, template, faces, uvs, anchors, cameras, allow_missing_views=True)
    validation_app_rows = json.loads((val_root / "face-studio-replay.json").read_text(encoding="utf-8"))["rows"]
    validation_app = {str(row["subject"]): row.get("ratio") for row in validation_app_rows}
    validation_app_hashes = {str(row["subject"]): row["sha256"] for row in validation_app_rows}
    for item in validation_manifest["rows"]:
        subject = str(item["subject"])
        actual_hashes = [hashlib.sha256((val_root / "captures" / subject / photo).read_bytes()).hexdigest()
                         for photo in item["photos"]]
        if validation_app_hashes.get(subject) != actual_hashes:
            raise ValueError(f"Face Studio replay frame hashes differ for validation subject {subject}")
    endpoint.base_case = lambda *args: feature_builder.set_invariant_base(*args, allow_missing_views=True)
    pan_final = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    pan_final_refs = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    for row in pan_final:
        reference = pan_final_refs[str(row["subject"])]
        row["truth_ratio"] = float(reference["reference"]["ratio"])
        row["reference_interval"] = reference["reference"]["ratio_interval"]
        row["face_studio_ratio"] = float(reference["predictions"]["Original Face Studio"])
    pan_fresh_refs = json.loads((data / "pan-shot-fresh/reference-results.json").read_text())["subjects"]
    pan_fresh_app = {str(row["subject"]): float(row["ratio"]) for row in
                     json.loads((data / "pan-shot-fresh/face-studio-replay.json").read_text())["rows"]}
    pan_fresh = []
    for subject, reference in pan_fresh_refs.items():
        if reference.get("ratio") is None or subject not in pan_fresh_app:
            continue
        try:
            row = feature_builder.set_invariant_base(data, "pan-shot-fresh", subject,
                                                       detector, template, faces, uvs, anchors,
                                                       allow_missing_views=True)
        except (FileNotFoundError, ValueError):
            continue
        row["truth_ratio"] = float(reference["ratio"])
        row["reference_interval"] = reference["ratio_interval"]
        row["face_studio_ratio"] = pan_fresh_app[subject]
        pan_fresh.append(row)
    pan = pan_final + pan_fresh

    if save_feature_cache or not completed_train_only:
        suffix = f"-preview-{len(train)}" if completed_train_only else "-full"
        np.savez_compressed(
            data / f"realdenseface-243-train-pan-transfer-features{suffix}.npz",
            train_x=np.asarray([row["feature"] for row in train]),
            train_y=np.asarray([row["target_delta"] for row in train]),
            train_raw=np.asarray([row["raw"] for row in train]),
            train_truth=np.asarray([row["truth_ratio"] for row in train]),
            train_subject=np.asarray([row["subject"] for row in train]),
            val_x=np.asarray([row["feature"] for row in validation]),
            val_raw=np.asarray([row["raw"] for row in validation]),
            val_truth=np.asarray([row["truth_ratio"] for row in validation]),
            val_subject=np.asarray([row["subject"] for row in validation]),
            val_app=np.asarray([validation_app.get(str(row["subject"]), np.nan) for row in validation]),
            pan_x=np.asarray([row["feature"] for row in pan]),
            pan_raw=np.asarray([row["raw"] for row in pan]),
            pan_truth=np.asarray([row["truth_ratio"] for row in pan]),
            pan_app=np.asarray([row["face_studio_ratio"] for row in pan]),
            pan_subject=np.asarray([row["subject"] for row in pan]),
            pan_dataset=np.asarray([row["dataset"] for row in pan]),
        )

    x = np.asarray([row["feature"] for row in train])
    y = np.asarray([row["target_delta"] for row in train])
    truth = np.asarray([row["truth_ratio"] for row in train])
    folds = list(KFold(n_splits=5, shuffle=True, random_state=20261222).split(x))

    ridge_scores = {}
    ridge_oof = {}
    for lam in (0.01, 0.1, 1.0, 10.0, 100.0):
        pred = np.zeros(len(train))
        for fit_ids, test_ids in folds:
            model = endpoint.ridge_fit(x[fit_ids], y[fit_ids], lam)
            pred[test_ids] = endpoint.corrected_ratios(model, [train[i] for i in test_ids])[...]
        ridge_scores[str(lam)] = float(np.mean(np.abs(pred / truth - 1) * 100))
        ridge_oof[str(lam)] = pred.tolist()
    ridge_lambda = min((float(key) for key in ridge_scores), key=lambda key: ridge_scores[str(key)])
    ridge_model = endpoint.ridge_fit(x, y, ridge_lambda)

    candidates = [(width, decay, ratio_weight) for width in (8, 16)
                  for decay in (0.1, 1.0, 10.0) for ratio_weight in (0.0, 0.1, 1.0, 10.0)]
    mlp_results = {}
    for candidate_index, (width, decay, ratio_weight) in enumerate(candidates, start=1):
        pred = np.zeros(len(train))
        for fold_index, (fit_ids, test_ids) in enumerate(folds):
            delta = ratio_loss.fit_predict(x[fit_ids], y[fit_ids], [train[i] for i in fit_ids],
                                           x[test_ids], width, decay, ratio_weight,
                                           20261230 + fold_index)
            pred[test_ids] = ratio_predictions([train[i] for i in test_ids], delta)
        error = np.abs(pred / truth - 1) * 100
        key = f"width={width},decay={decay},ratio_weight={ratio_weight}"
        mlp_results[key] = {"mape_percent": float(error.mean()), "median_percent": float(np.median(error)),
                            "p90_percent": float(np.quantile(error, .9)), "predictions": pred.tolist()}
        print(f"train CV {candidate_index}/{len(candidates)} {key}: {error.mean():.4f}%", flush=True)
    best_key = min(mlp_results, key=lambda key: mlp_results[key]["mape_percent"])
    fields = {piece.split("=")[0]: float(piece.split("=")[1]) for piece in best_key.split(",")}
    width, decay, ratio_weight = int(fields["width"]), fields["decay"], fields["ratio_weight"]

    x_val = np.asarray([row["feature"] for row in validation])
    x_pan = np.asarray([row["feature"] for row in pan])
    seeds = list(range(20261227, 20261232))
    val_ratio_runs, pan_ratio_runs = [], []
    for seed_index, seed in enumerate(seeds, start=1):
        delta_val = ratio_loss.fit_predict(x, y, train, x_val, width, decay, ratio_weight, seed)
        delta_pan = ratio_loss.fit_predict(x, y, train, x_pan, width, decay, ratio_weight, seed)
        val_ratio_runs.append(ratio_predictions(validation, delta_val))
        pan_ratio_runs.append(ratio_predictions(pan, delta_pan))
        print(f"held-out inference seed {seed_index}/{len(seeds)} complete", flush=True)
    val_ratio_mlp = np.mean(val_ratio_runs, axis=0)
    pan_ratio_mlp = np.mean(pan_ratio_runs, axis=0)
    val_raw = np.asarray([row["raw"] for row in validation])
    pan_raw = np.asarray([row["raw"] for row in pan])
    val_ridge = endpoint.corrected_ratios(ridge_model, validation)
    pan_ridge = endpoint.corrected_ratios(ridge_model, pan)
    val_ids = np.asarray([row["subject"] for row in validation])
    val_app_mask = np.asarray([validation_app.get(subject) is not None for subject in val_ids])
    val_app_prediction = np.asarray([validation_app[subject] for subject in val_ids[val_app_mask]], dtype=float)
    val_app_truth = np.asarray([row["truth_ratio"] for row, keep in zip(validation, val_app_mask, strict=True) if keep])
    val_app_mlp = val_ratio_mlp[val_app_mask]
    train_raw = np.asarray([row["raw"] for row in train])
    calibration = float(np.exp(np.median(np.log(truth / train_raw))))
    pan_original = np.asarray([row["face_studio_ratio"] for row in pan])
    pan_interval = np.asarray([row["reference_interval"] for row in pan])
    rng = np.random.default_rng(20261230)
    sampled = rng.uniform(pan_interval[:, 0], pan_interval[:, 1], size=(20000, len(pan)))
    err_model = np.abs(pan_ratio_mlp[None] / sampled - 1) * 100
    err_original = np.abs(pan_original[None] / sampled - 1) * 100
    err_raw = np.abs(pan_raw[None] / sampled - 1) * 100
    err_cal = np.abs((pan_raw * calibration)[None] / sampled - 1) * 100
    err_ridge = np.abs(pan_ridge[None] / sampled - 1) * 100
    delta = (err_model - err_original).mean(axis=1)
    output = {
        "training_dataset": "RealDenseFace-Ava256 official train split",
        "training_subjects": len(train), "official_validation_subjects": len(validation),
        "training_skipped_subjects": train_skipped,
        "external_pan_subjects": len(pan), "external_pan_capture_sets": {"final": len(pan_final), "fresh": len(pan_fresh)},
        "views_per_subject": 5, "folds": "5-fold subject-disjoint CV, random_state=20261222; validation and Pan untouched for selection",
        "training_runtime": {"pytorch_deterministic_algorithms": True, "pytorch_cpu_threads": 1},
        "reference": "FLAME registered scan; UV-transferred nasal and inner-eye endpoints",
        "ridge": {"lambda_scores": ridge_scores, "selected_lambda": ridge_lambda,
                  "validation": score(validation, endpoint.corrected_ratios(ridge_model, validation)),
                  "pan_shot": score(pan, endpoint.corrected_ratios(ridge_model, pan))},
        "mlp_selection": {"candidate_scores": mlp_results, "selected": best_key,
                          "selected_cv_mape_percent": mlp_results[best_key]["mape_percent"],
                          "seeds": seeds},
        "validation": {"raw_uvfacefusion": score(validation, val_raw),
                       "training_fold_calibration": score(validation, val_raw * calibration),
                       "ridge_endpoint_head": score(validation, val_ridge),
                       "ratio_aware_mlp_5_seed_mean": score(validation, val_ratio_mlp),
                       "paired_bootstrap_vs_raw_uvfacefusion": paired_bootstrap(val_ratio_mlp, val_raw,
                           np.asarray([row["truth_ratio"] for row in validation])),
                       "paired_bootstrap_vs_training_fold_calibration": paired_bootstrap(val_ratio_mlp,
                           val_raw * calibration, np.asarray([row["truth_ratio"] for row in validation]), 20261231),
                       "paired_bootstrap_vs_ridge_endpoint_head": paired_bootstrap(val_ratio_mlp, val_ridge,
                           np.asarray([row["truth_ratio"] for row in validation]), 20270101),
                       "face_studio_same_frame_intersection": {"subjects": int(val_app_mask.sum()),
                           "face_studio": score([{"truth_ratio": truth_value} for truth_value in val_app_truth], val_app_prediction),
                           "ratio_aware_mlp_5_seed_mean": score([{"truth_ratio": truth_value} for truth_value in val_app_truth], val_app_mlp),
                           "mlp_minus_face_studio_paired_bootstrap": paired_bootstrap(val_app_mlp,
                               val_app_prediction, val_app_truth, 20270102)}},
        "pan_shot": {"raw_uvfacefusion": score(pan, pan_raw),
                     "training_fold_calibration": score(pan, pan_raw * calibration),
                     "ridge_endpoint_head": score(pan, pan_ridge),
                     "original_face_studio": score(pan, pan_original),
                     "ratio_aware_mlp_5_seed_mean": score(pan, pan_ratio_mlp),
                     "mlp_minus_original_reference_interval_mean_pp": float(delta.mean()),
                     "mlp_minus_original_reference_interval_ci95_pp": [float(np.quantile(delta, .025)), float(np.quantile(delta, .975))],
                     "mlp_minus_raw_reference_interval_mean_pp": float((err_model - err_raw).mean()),
                     "mlp_minus_raw_reference_interval_ci95_pp": [float(np.quantile((err_model - err_raw).mean(axis=1), .025)),
                                                                  float(np.quantile((err_model - err_raw).mean(axis=1), .975))],
                     "mlp_minus_calibration_reference_interval_mean_pp": float((err_model - err_cal).mean()),
                     "mlp_minus_calibration_reference_interval_ci95_pp": [float(np.quantile((err_model - err_cal).mean(axis=1), .025)),
                                                                          float(np.quantile((err_model - err_cal).mean(axis=1), .975))],
                     "mlp_minus_ridge_reference_interval_mean_pp": float((err_model - err_ridge).mean()),
                     "mlp_minus_ridge_reference_interval_ci95_pp": [float(np.quantile((err_model - err_ridge).mean(axis=1), .025)),
                                                                    float(np.quantile((err_model - err_ridge).mean(axis=1), .975))]},
        "calibration_multiplier_from_training_only": calibration,
        "caveats": ["RealDenseFace registrations are automatically fitted and may contain errors.",
                    "Ava-256 is a calibrated studio multi-camera capture, not casual phone capture.",
                    *(["Training identities with too few non-target UV observations are excluded and listed in training_skipped_subjects."]
                      if train_skipped else []),
                    *(["Partial-cohort preview: training subjects are the currently completed inference outputs; do not treat this as the final 243-subject result."]
                      if completed_train_only else [])],
    }
    suffix = f"-preview-{len(train)}" if completed_train_only else ""
    path = data / f"realdenseface-243-train-model-selection{suffix}.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"training_subjects": len(train), "selected_mlp": best_key,
                      "validation_raw_mape": output["validation"]["raw_uvfacefusion"]["mape_percent"],
                      "validation_mlp_mape": output["validation"]["ratio_aware_mlp_5_seed_mean"]["mape_percent"],
                      "pan_raw_mape": output["pan_shot"]["raw_uvfacefusion"]["mape_percent"],
                      "pan_mlp_mape": output["pan_shot"]["ratio_aware_mlp_5_seed_mean"]["mape_percent"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completed-train-only", action="store_true",
                        help="Score an explicitly preliminary preview from already completed train meshes")
    parser.add_argument("--save-feature-cache", action="store_true",
                        help="Save the extracted scan, validation and phone-domain arrays for transfer experiments")
    args = parser.parse_args()
    main(completed_train_only=args.completed_train_only, save_feature_cache=args.save_feature_cache)
