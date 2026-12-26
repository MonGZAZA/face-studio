"""Run cached-proxy, frozen-checkpoint, and fold-isolated fuseShape studies.

All errors are evaluated against the held-out 468-point registered target. The
exact fold-isolated CGF/E3 fuseShape analysis is run after these complementary
proxy and locked-checkpoint diagnostics.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
import subprocess
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = ROOT / "artifacts" / "paper_studies"
CACHE = DATA / "cgf-geometric-cache.npz"


def _similarity_aligned_anchor_rmse(pred: np.ndarray, target: np.ndarray) -> float:
    """Four-anchor 3D RMSE after a proper least-squares similarity alignment, in mm."""
    src = np.asarray(pred, dtype=np.float64)
    dst = np.asarray(target, dtype=np.float64)
    sm, dm = src.mean(axis=0), dst.mean(axis=0)
    u, singular, vt = np.linalg.svd((src - sm).T @ (dst - dm))
    correction = np.eye(3)
    correction[2, 2] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    scale = float(np.sum(singular * np.diag(correction)) / max(np.sum((src - sm) ** 2), 1e-12))
    aligned = scale * (src - sm) @ rotation + dm
    return float(np.sqrt(np.mean(np.sum((aligned - dst) ** 2, axis=1))))


def _paired_subject_bootstrap_delta(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int) -> dict:
    """Paired bootstrap interval for mean(a-b), resampling subjects as units."""
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    boot = delta[samples].mean(axis=1)
    return {"meanDelta": float(delta.mean()), "ci95": np.quantile(boot, [.025, .975]).tolist(),
            "subjects": int(len(delta)), "deltaDefinition": "candidate minus uniform"}


def run_mica_v5_utility_transfer(bootstrap: int = 10_000) -> None:
    """Exact five-photo MICA transfer using frozen v5 utilities and production fuseShape."""
    import torch
    sys.path.insert(0, str(ROOT / "scripts"))
    import study_active_nbv as active

    base = DATA / "realdenseface-av256-validation"
    manifest = json.loads((DATA / "realdenseface-av256-validation-24" / "input-manifest.json").read_text(encoding="utf-8"))
    replay_doc = json.loads((base / "face-studio-replay.json").read_text(encoding="utf-8"))
    ref_doc = json.loads((base / "reference-ratios.json").read_text(encoding="utf-8"))
    detections = json.loads((OUT / "realdenseface_candidate_landmarks.json").read_text(encoding="utf-8"))
    manifest_rows = {int(row["subject"]): row for row in manifest["rows"]}
    replay_rows = {int(row["subject"]): row for row in replay_doc["rows"]}
    detection_rows = {int(row["subject"]): row for row in detections["rows"]}
    candidate_payload = []
    mica_rows = []
    map_audit = []
    excluded_rows = []
    recovered_landmarker = None
    for subject in sorted(replay_rows):
        mica = json.loads((base / f"mica-predictions-{subject}.json").read_text(encoding="utf-8"))
        replay = replay_rows[subject]
        if [x.lower() for x in mica["photo_sha256"]] != [x.lower() for x in replay["sha256"]]:
            raise ValueError(f"MICA/replay photo hashes differ for subject {subject}")
        manifest_row = manifest_rows[subject]
        by_hash = {str(photo["stagedSha256"]).lower(): photo for photo in manifest_row["photos"]}
        det_by_view = {int(view["view"]): view for view in detection_rows[subject]["views"]}
        ordered_views = []
        mapped = []
        replay_landmarks = replay.get("landmarks")
        for photo_index, photo_hash in enumerate(mica["photo_sha256"]):
            photo = by_hash.get(str(photo_hash).lower())
            if photo is None:
                raise ValueError(f"No calibrated camera manifest row for MICA photo {subject}:{photo_hash}")
            view_id = int(photo["view"])
            det = det_by_view[view_id]
            source = "face-studio-replay"
            if replay_landmarks is not None:
                pts = np.asarray(replay_landmarks[photo_index], dtype=np.float32).reshape(468, 3)
            elif det["faces"]:
                pts = np.asarray(det["faces"][0]["landmarks"], dtype=np.float32).reshape(-1, 3)[:468]
                source = "hash-matched-candidate-detection"
            else:
                # Recover the two previously missed extreme views with the same
                # frozen MediaPipe task on an expanded manifest face crop.
                import cv2
                import mediapipe as mp
                if recovered_landmarker is None:
                    options = mp.tasks.vision.FaceLandmarkerOptions(
                        base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT / "public/models/face_landmarker.task")),
                        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1)
                    recovered_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
                image_path = DATA / "realdenseface-av256-validation-24" / "captures" / str(subject) / f"{view_id}.png"
                image_bytes = image_path.read_bytes()
                if hashlib.sha256(image_bytes).hexdigest().lower() != str(photo["stagedSha256"]).lower():
                    raise ValueError(f"Recovered crop image hash mismatch for {subject}:{view_id}")
                image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                height, width = image.shape[:2]
                x0, y0, x1, y1 = map(float, photo["bbox_xyxy"])
                padding = .15 * max(x1-x0, y1-y0)
                x0, y0 = max(0, int(x0-padding)), max(0, int(y0-padding))
                x1, y1 = min(width, int(x1+padding)), min(height, int(y1+padding))
                crop = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
                detected = recovered_landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
                if not detected.face_landmarks:
                    raise ValueError(f"Crop recovery failed to detect face for {subject}:{view_id}")
                crop_width = x1-x0
                pts_all = np.asarray([[x*crop_width/width + x0/width,
                                       y*(y1-y0)/height + y0/height,
                                       z*crop_width/width] for x, y, z in
                                      ((p.x, p.y, p.z) for p in detected.face_landmarks[0])], dtype=np.float32)
                pts = pts_all[:468]
                source = "mediapipe-expanded-manifest-bbox-crop-recovery"
            if det["faces"] and replay_landmarks is not None:
                det_pts = np.asarray(det["faces"][0]["landmarks"], dtype=np.float32).reshape(-1, 3)[:468]
                if np.sqrt(np.mean((pts[:, :2] - det_pts[:, :2]) ** 2)) > 2e-3:
                    raise ValueError(f"Hash-matched detector landmarks disagree for {subject}:{view_id}")
            ordered_views.append({"view": view_id, "landmarks": pts.tolist(), "width": float(photo["width"]),
                                  "height": float(photo["height"]), "weight": 1.5 if view_id == 0 else 1.0})
            mapped.append({"view": view_id, "cameraId": photo["camera_id"], "photoSha256": photo_hash,
                           "candidateDetectionPresent": bool(det["faces"]), "landmarkSource": source})
        candidate_payload.append({"subject": subject, "views": ordered_views})
        mica_rows.append({"subject": subject, "mica": mica})
        map_audit.append({"subject": subject, "matchedPhotoCount": len(mapped), "views": mapped})

    if recovered_landmarker is not None:
        recovered_landmarker.close()

    # Reuse the already reviewed exact production runner with task-specific, hashed I/O paths.
    old_input, old_replay = active.INPUT, active.REPLAY
    active.INPUT = OUT / "mica_v5_utility_fuseshape_input.json"
    active.REPLAY = OUT / "mica_v5_utility_fuseshape_replay.f32"
    active.INPUT.write_text(json.dumps({"rows": candidate_payload}, separators=(",", ":")), encoding="utf-8")
    exact = active.run_exact_fuseshape({"rows": candidate_payload})
    active.INPUT, active.REPLAY = old_input, old_replay

    v5, irls, models = active.load_v5_models()
    with np.load(CACHE, allow_pickle=False) as cache:
        region_names = [str(x) for x in cache["region_names"]]
        region_labels = cache["region_labels"].astype(int)
        faces_np = cache["triangles"].astype(np.int64)
    if len(region_names) != 8:
        raise ValueError(f"Expected frozen-v5 eight-region order, received {region_names}")
    # v5 region indices are the same fixed FLAME labels saved with the geometric cache.
    region_indices = [np.flatnonzero(region_labels == i) for i in range(8)]

    result_rows = []
    for i, item in enumerate(mica_rows):
        subject = int(item["subject"])
        record = ref_doc["subjects"][str(subject)]
        reference = np.asarray(record["reference_points_world"], dtype=float)
        if reference.shape != (4, 3):
            raise ValueError(f"Unexpected direct scan anchor shape for subject {subject}: {reference.shape}")
        views = candidate_payload[i]["views"]
        by_model = {}
        for model_name in ("CGF-v5-Stage1", "CGF-v5-Full"):
            replay_out = active.model_replay(v5, irls, models[model_name], views, exact[i], faces_np,
                                             region_indices, np.asarray(models[model_name]["ckpt"]["rigid_idx"], dtype=np.int64))
            by_model[model_name] = replay_out["viewUtilities"]
        per_photo = np.asarray(item["mica"]["per_photo_landmarks_mm"], dtype=float)
        if per_photo.shape != (5, 4, 3):
            raise ValueError(f"Unexpected MICA per-photo shape for subject {subject}: {per_photo.shape}")
        uniform = per_photo.mean(axis=0)
        row = {"subject": subject, "referenceRatio": float(record["ratio"]),
               "uniformRatio": float(np.linalg.norm(uniform[0]-uniform[1]) / np.linalg.norm(uniform[2]-uniform[3])),
               "uniformRatioApePercent": float(abs((np.linalg.norm(uniform[0]-uniform[1]) / np.linalg.norm(uniform[2]-uniform[3])) / record["ratio"] - 1) * 100),
               "uniformAlignedAnchorRmseMm": _similarity_aligned_anchor_rmse(uniform, reference),
               "utility": {}}
        for model_name, utility in by_model.items():
            # Each MICA anchor is fused with the matching frozen v5 anatomical utility:
            # both alare use nose; right/left inner canthus use right_eye/left_eye.
            region_for_anchor = [region_names.index("nose"), region_names.index("nose"),
                                 region_names.index("right_eye"), region_names.index("left_eye")]
            fused = np.empty((4, 3), dtype=float)
            anchor_weights = []
            for anchor, region in enumerate(region_for_anchor):
                scores = np.asarray(utility[:, region], dtype=float)
                positive = np.logaddexp(0.0, scores)
                weights = positive / max(float(positive.sum()), 1e-12)
                fused[anchor] = np.sum(per_photo[:, anchor, :] * weights[:, None], axis=0)
                anchor_weights.append(weights.tolist())
            ratio = float(np.linalg.norm(fused[0]-fused[1]) / np.linalg.norm(fused[2]-fused[3]))
            row["utility"][model_name] = {"ratio": ratio,
                "ratioApePercent": float(abs(ratio / record["ratio"] - 1) * 100),
                "alignedAnchorRmseMm": _similarity_aligned_anchor_rmse(fused, reference),
                "anchorWeightsByPhoto": anchor_weights,
                "meanRegionUtilityByView": np.asarray(utility).mean(axis=1).tolist()}
        result_rows.append(row)

    def metrics(name: str) -> dict:
        vals = {
            "uniformRatioApePercent": np.asarray([r["uniformRatioApePercent"] for r in result_rows]),
            "uniformAlignedAnchorRmseMm": np.asarray([r["uniformAlignedAnchorRmseMm"] for r in result_rows]),
        }
        for model_name in ("CGF-v5-Stage1", "CGF-v5-Full"):
            vals[f"{model_name}.ratioApePercent"] = np.asarray([r["utility"][model_name]["ratioApePercent"] for r in result_rows])
            vals[f"{model_name}.alignedAnchorRmseMm"] = np.asarray([r["utility"][model_name]["alignedAnchorRmseMm"] for r in result_rows])
        return {key: {"mean": float(values.mean()), "ci95": np.quantile(
                    np.random.default_rng(20261226 + i).choice(values, size=(bootstrap, len(values)), replace=True).mean(axis=1),
                    [.025, .975]).tolist()} for i, (key, values) in enumerate(vals.items())}

    contrasts = {}
    rng = np.random.default_rng(20261226)
    indices = rng.integers(0, len(result_rows), size=(bootstrap, len(result_rows)))
    uniform_ape = np.asarray([r["uniformRatioApePercent"] for r in result_rows])
    uniform_rmse = np.asarray([r["uniformAlignedAnchorRmseMm"] for r in result_rows])
    for model_name in ("CGF-v5-Stage1", "CGF-v5-Full"):
        for metric_key, uniform in (("ratioApePercent", uniform_ape), ("alignedAnchorRmseMm", uniform_rmse)):
            candidate = np.asarray([r["utility"][model_name][metric_key] for r in result_rows])
            delta = candidate - uniform
            boot = delta[indices].mean(axis=1)
            contrasts[f"{model_name}.{metric_key}.candidateMinusUniform"] = {
                "meanDelta": float(delta.mean()), "ci95": np.quantile(boot, [.025, .975]).tolist(),
                "improvementIfNegative": True}
    result = {"study": "Exact five-photo RealDenseFace MICA transfer with frozen CGF-v5 regional utilities",
        "protocol": "All five per-photo MICA metric anchor sets are fused directly in their released millimeter coordinate frame. Uniform fusion is the arithmetic mean, matching the existing five-mesh MICA benchmark protocol. Frozen Stage1 and Full utility encoders receive exact production fuseShape five-view and five exact four-view LOO meshes built from hash-matched Face Studio detections and calibrated camera manifest identities. For subjects 3 and 4, the single missing extreme-view detection was recovered with the same frozen MediaPipe task on a manifest bbox crop expanded by 15%; all source images were SHA-256 checked. Per-anchor weights are normalized softplus frozen utility: both alare use nose utility, right inner eye uses right_eye, and left inner eye uses left_eye. Four fused anchors are similarity-aligned to the direct registered scan anchors for landmark RMSE; ratios are computed before alignment. No weights or thresholds are fit on these 13 evaluation subjects.",
        "subjects": len(result_rows), "photos": 5, "anchorsInOrder": ["alar right", "alar left", "inner eye right", "inner eye left"],
        "bootstrapResamples": bootstrap, "cameraPhotoHashAudit": map_audit, "excludedSubjects": excluded_rows,
        "summary": metrics("unused"), "pairedCandidateMinusUniform": contrasts, "rows": result_rows,
        "peakCudaAllocatedMiB": float(torch.cuda.max_memory_allocated(v5.DEVICE)/(1024**2)) if torch.cuda.is_available() else None,
        "limitations": ["For subjects 3 and 4, each one missing extreme-view detection was recovered with the same frozen MediaPipe task on the manifest bbox expanded by 15%; the other four views use matching cached detections. This is a documented detector preprocessing fallback, not a missing-data imputation.",
                        "Similarity-aligned four-anchor RMSE is not a dense surface metric."]}
    path = OUT / "mica_v5_utility_transfer.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path.relative_to(ROOT)}")
    print(json.dumps({"summary": result["summary"], "paired": contrasts}, indent=2))


def rmse_by_region(pred: np.ndarray, truth: np.ndarray, labels: np.ndarray, n_regions: int) -> np.ndarray:
    return np.array([np.sqrt(np.mean(np.sum((pred[labels == r] - truth[labels == r]) ** 2, axis=-1))) * 10 for r in range(n_regions)])


def exact_shapley(values: np.ndarray, n_views: int) -> np.ndarray:
    """Shapley for a coalition-value array indexed by bit mask, shape [32, R]."""
    result = np.zeros((n_views, values.shape[1]))
    factorial = [1, 1, 2, 6, 24, 120]
    for view in range(n_views):
        bit = 1 << view
        for mask in range(1 << n_views):
            if mask & bit:
                continue
            size = mask.bit_count()
            weight = factorial[size] * factorial[n_views - size - 1] / factorial[n_views]
            result[view] += weight * (values[mask | bit] - values[mask])
    return result


def rank_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    x, y = a.ravel(), b.ravel()
    return {"spearman": float(spearmanr(x, y).statistic), "pearson": float(pearsonr(x, y).statistic),
            "signAccuracy": float(np.mean(np.sign(x) == np.sign(y))),
            "pairwiseAccuracy": float(np.mean((x[:, None] - x[None, :]) * (y[:, None] - y[None, :]) > 0))}


def rank_bootstrap_ci(subject_a: np.ndarray, subject_b: np.ndarray, n_boot: int, seed: int) -> dict[str, list[float]]:
    """Paired subject bootstrap for rank agreement between mean view-region scores."""
    if subject_a.shape != subject_b.shape or subject_a.ndim != 3:
        raise ValueError("Expected matched [subject, view, region] score arrays")
    rng = np.random.default_rng(seed)
    names = ("spearman", "pearson", "signAccuracy", "pairwiseAccuracy")
    samples = {name: np.empty(n_boot, dtype=float) for name in names}
    for i in range(n_boot):
        take = rng.integers(0, len(subject_a), len(subject_a))
        measured = rank_metrics(subject_a[take].mean(axis=0), subject_b[take].mean(axis=0))
        for name in names:
            samples[name][i] = measured[name]
    return {name: [float(x) for x in np.quantile(values, [.025, .975])] for name, values in samples.items()}


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int) -> list[float]:
    means = np.empty(n_boot)
    n = len(values)
    for i in range(n_boot):
        means[i] = np.mean(values[rng.integers(0, n, n)])
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def evaluate_frozen_cgf_v3(checkpoint_name: str) -> dict:
    """Exact 31-subset evaluation of a frozen v3 fusion checkpoint on locked validation."""
    sys.path.insert(0, str(ROOT / "research"))
    import torch
    from cgf_net import CounterfactualUtilityEncoder, DiffAnisoCounterfactualFusionV3

    checkpoint_path = ROOT / "artifacts" / "cgf_v3_checkpoints" / f"{checkpoint_name}.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    encoder = CounterfactualUtilityEncoder(in_features=int(checkpoint["in_features"]), n_regions=8, embed_dim=32)
    encoder.load_state_dict(checkpoint["enc_state"]); encoder.eval()
    fusion = DiffAnisoCounterfactualFusionV3(L_cot=torch.from_numpy(checkpoint["L_cot"]), use_coalition=False)
    fusion.load_state_dict(checkpoint["fusion_state"]); fusion.eval()
    d = np.load(CACHE, allow_pickle=False)
    x = torch.from_numpy(d["va_b_X"])
    xv = torch.from_numpy(d["va_b_X_views"])
    rays = torch.from_numpy(d["va_b_d_rays"])
    vis = torch.from_numpy(d["va_b_vis"])
    target = d["va_b_target"]
    labels = d["region_labels"]
    alpha = torch.from_numpy(d["region_alpha"])
    n, views = x.shape[:2]
    losses = np.zeros((n, 1 << views, 8), dtype=np.float64)
    learned_u = np.zeros((n, views, 8), dtype=np.float64)
    with torch.inference_mode():
        _, u = encoder(x)
        learned_u[:] = u.numpy()
        for mask in range(1, 1 << views):
            chosen = [i for i in range(views) if mask & (1 << i)]
            uv, ux, ur, uvis = x[:, chosen], xv[:, chosen], rays[:, chosen], vis[:, chosen]
            base = ux.mean(dim=1)
            uh = encoder(uv)[1]
            pred = fusion(ux, ur, uvis, base, None, uh, alpha)[0].numpy()
            for subject in range(n):
                losses[subject, mask] = rmse_by_region(pred[subject], target[subject], labels, 8)
        template = d["template"]
        for subject in range(n):
            losses[subject, 0] = rmse_by_region(template, target[subject], labels, 8)
    utility = -losses
    shapley_subject = np.stack([exact_shapley(utility[i], views) for i in range(n)])
    shapley_mean = shapley_subject.mean(axis=0)
    loo = np.empty_like(shapley_subject)
    full = losses[:, -1]
    for subject in range(n):
        for view in range(views):
            loo[subject, view] = losses[subject, (1 << views)-1] - losses[subject, ((1 << views)-1) ^ (1 << view)]
    loo_mean = loo.mean(axis=0)
    # Learned utility is a signed score where larger means more useful.
    utility_rank = rank_metrics(shapley_mean, learned_u.mean(axis=0))
    rng = np.random.default_rng(2231)
    ci = np.stack([bootstrap_ci(shapley_subject[:, v, r], rng, 10_000) for v in range(views) for r in range(8)]).reshape(views, 8, 2)
    return {"checkpoint": str(checkpoint_path.relative_to(ROOT)), "subjects": n, "coalitions": 31,
            "protocol": "Frozen checkpoint, locked validation only. For each subset, utility encoder and v3 anisotropic fusion are rerun on only selected cached views. Coalition reference mesh is the mean of selected aligned view meshes. Stage 2 is omitted because its learned correction is conditioned on five-view parallax and was not retrained for subset sizes.",
            "shapleyMeanMm": shapley_mean.tolist(), "shapleyBootstrap95CiMm": ci.tolist(),
            "looMinusShapleyRank": rank_metrics(shapley_mean, loo_mean),
            "looMinusShapleyRankSubjectBootstrap95Ci": rank_bootstrap_ci(shapley_subject, loo, 10_000, 46001),
            "learnedUtilityVsShapleyRank": utility_rank,
            "learnedUtilityVsShapleyRankSubjectBootstrap95Ci": rank_bootstrap_ci(shapley_subject, learned_u, 10_000, 46002),
            "learnedUtilitySpearmanByRegion": [float(spearmanr(shapley_mean[:, r], learned_u.mean(axis=0)[:, r]).statistic) for r in range(8)],
            "meanFullCoalitionRegionRmseMm": losses[:, -1].mean(axis=0).tolist()}


def evaluate_split(d: np.lib.npyio.NpzFile, prefix: str, n_boot: int) -> dict:
    views = d[f"{prefix}_b_X_views"]
    vis = d[f"{prefix}_b_vis"]
    target = d[f"{prefix}_b_target"]
    loo = d[f"{prefix}_b_m_loo"]
    labels = d["region_labels"]
    region_names = [str(x) for x in d["region_names"]]
    n_subjects, n_views = views.shape[:2]
    n_regions = len(region_names)
    coalition_losses = np.zeros((n_subjects, 1 << n_views, n_regions))
    for subject in range(n_subjects):
        coalition_losses[subject, 0] = rmse_by_region(d["template"], target[subject], labels, n_regions)
        for mask in range(1, 1 << n_views):
            selected = [v for v in range(n_views) if mask & (1 << v)]
            weights = np.maximum(vis[subject, selected], 0.03)
            fused = np.sum(views[subject, selected] * weights[:, :, None], axis=0) / np.maximum(weights.sum(axis=0)[:, None], 1e-8)
            coalition_losses[subject, mask] = rmse_by_region(fused, target[subject], labels, n_regions)
    utilities = coalition_losses[:, 0:1] - coalition_losses
    per_subject_shapley = np.stack([exact_shapley(utilities[i], n_views) for i in range(n_subjects)])
    shapley = per_subject_shapley.mean(axis=0)

    # Stored leave-one-out meshes provide exact full-context counterfactual gains.
    loo_utility = np.empty((n_subjects, n_views, n_regions))
    for subject in range(n_subjects):
        full_error = rmse_by_region(d[f"{prefix}_b_m_full"][subject], target[subject], labels, n_regions)
        for view in range(n_views):
            error_without = rmse_by_region(loo[subject, view], target[subject], labels, n_regions)
            loo_utility[subject, view] = error_without - full_error
    mean_loo = loo_utility.mean(axis=0)
    rng = np.random.default_rng(72421)
    ci = np.stack([bootstrap_ci(per_subject_shapley[:, v, r], rng, n_boot) for v in range(n_views) for r in range(n_regions)]).reshape(n_views, n_regions, 2)
    return {"subjects": n_subjects, "regions": region_names, "shapleyMeanMm": shapley.tolist(),
            "shapleyBootstrap95CiMm": ci.tolist(), "looUtilityMeanMm": mean_loo.tolist(),
            "looVsShapleyRanks": rank_metrics(shapley, mean_loo),
            "looVsShapleyRankSubjectBootstrap95Ci": rank_bootstrap_ci(per_subject_shapley, loo_utility, n_boot, 46003),
            "shapleyAdditivityErrorMaxMm": float(np.max(np.abs(shapley.sum(axis=0) - (utilities[:, -1] - utilities[:, 0]).mean(axis=0)))),
            "coalitionCount": (1 << n_views) - 1}


def run_exact_b0_fuseshape(bootstrap: int) -> None:
    """Compute exact B0 fuseShape coalitions for strict OOF and locked subjects."""
    from sklearn.model_selection import GroupKFold
    from sklearn.linear_model import Ridge

    train_doc = json.loads((DATA / "realdenseface-train-face-studio-landmarks.json").read_text(encoding="utf-8"))
    val_doc = json.loads((DATA / "realdenseface-face-studio-landmarks.json").read_text(encoding="utf-8"))
    train_manifest = json.loads((DATA / "realdenseface-av256-train/input-manifest.json").read_text(encoding="utf-8"))
    val_manifest = json.loads((DATA / "realdenseface-av256-validation-24/input-manifest.json").read_text(encoding="utf-8"))
    split_audit = json.loads((OUT / "split_integrity_audit.json").read_text(encoding="utf-8"))
    if split_audit["crossSplitSourceIdentityOverlap"]:
        raise ValueError("Split audit reports source identity overlap")
    train_sources = {int(row["subject"]): str(row["source_subject"]) for row in train_manifest["rows"]}
    val_sources = {int(row["subject"]): str(row["sourceSubject"]) for row in val_manifest["rows"]}
    if set(train_sources.values()) & set(val_sources.values()):
        raise ValueError("Train/validation source identities overlap")
    train_by_subject: dict[int, list[dict]] = {}
    val_by_subject: dict[int, list[dict]] = {}
    for row in train_doc["rows"]:
        if row["detected"]:
            train_by_subject.setdefault(int(row["subject"]), []).append(row)
    for row in val_doc["rows"]:
        if row["detected"]:
            val_by_subject.setdefault(int(row["subject"]), []).append(row)

    cache = np.load(CACHE, allow_pickle=False)
    rows = []
    targets = []
    split_counts = {}
    for split_name, prefix, grouped, sources in (
        ("train_oof", "tr", train_by_subject, train_sources),
        ("locked_validation", "va", val_by_subject, val_sources),
    ):
        ids = cache[f"{prefix}_b_subject"].astype(int)
        for index, subject in enumerate(ids):
            views = sorted(grouped.get(int(subject), []), key=lambda row: int(row["view"]))
            if len(views) != 5 or [int(v["view"]) for v in views] != list(range(5)):
                raise ValueError(f"{split_name}/{subject}: expected five complete exact detector views")
            rows.append({"split": split_name, "subject": int(subject), "sourceIdentity": sources[int(subject)],
                         "views": [{"landmarks": view["landmarks"], "width": view["width"],
                                    "height": view["height"], "weight": 1.5 if int(view["view"]) == 0 else 1.0}
                                   for view in views]})
            targets.append(cache[f"{prefix}_b_target"][index].astype(np.float32))
        split_counts[split_name] = len(ids)
    if split_counts != {"train_oof": 232, "locked_validation": 11}:
        raise ValueError(f"Unexpected OOF/locked cohort size: {split_counts}")

    input_path = OUT / "b0_exact_fuseshape_input.json"
    runner_path = OUT / "b0_exact_fuseshape_runner.mjs"
    output_path = OUT / "b0_exact_fuseshape_coalitions.f32"
    input_path.write_text(json.dumps({"rows": rows}, separators=(",", ":")), encoding="utf-8")
    runner_path.write_text(r'''import { createServer } from 'vite';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
const inputPath = process.argv[2], outputPath = process.argv[3];
const data = JSON.parse(await readFile(inputPath, 'utf8'));
const server = await createServer({configFile: resolve('vite.config.ts'), server:{middlewareMode:true}, appType:'custom', logLevel:'error'});
try {
  const { fuseShape } = await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const { thaiProfilePrior, THIN_PRIOR_DEPTH } = await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const out = new Float32Array(data.rows.length * 32 * 468 * 3);
  for (let si=0; si<data.rows.length; si++) {
    const views = data.rows[si].views.map(v => ({landmarks:Float32Array.from(v.landmarks.flat()), width:v.width, height:v.height, weight:v.weight}));
    for (let mask=1; mask<32; mask++) {
      const chosen = views.filter((_, vi) => mask & (1 << vi));
      const fused = fuseShape(chosen, {perspective:false, priorShape:thaiProfilePrior(), priorDepth:THIN_PRIOR_DEPTH});
      out.set(fused.positions, (si*32+mask)*468*3);
    }
    if ((si+1)%10===0) process.stdout.write(`exact fuseShape ${si+1}/${data.rows.length}\n`);
  }
  await writeFile(outputPath, Buffer.from(out.buffer));
} finally { await server.close(); }
''', encoding="utf-8")
    expected = len(rows) * 32 * 468 * 3
    if not output_path.exists() or output_path.stat().st_size != expected * np.dtype(np.float32).itemsize:
        subprocess.run(["node", str(runner_path), str(input_path), str(output_path)], cwd=ROOT, check=True)
    fused = np.fromfile(output_path, dtype=np.float32)
    if fused.size != expected:
        raise ValueError(f"Exact fusion output length mismatch: {fused.size} != {expected}")
    fused = fused.reshape(len(rows), 32, 468, 3)
    target = np.stack(targets)
    labels = cache["region_labels"].astype(int)
    template = cache["template"].astype(float)
    n_regions = len(cache["region_names"])
    losses = np.zeros((len(rows), 32, n_regions), dtype=np.float64)
    losses[:, 0] = np.asarray([rmse_by_region(template, target[i], labels, n_regions) for i in range(len(rows))])
    for i in range(len(rows)):
        for mask in range(1, 32):
            losses[i, mask] = rmse_by_region(fused[i, mask], target[i], labels, n_regions)
    utilities = losses[:, :1] - losses
    exact_phi = np.stack([exact_shapley(utilities[i], 5) for i in range(len(rows))])
    full_loss = losses[:, 31]
    exact_loo = np.stack([np.stack([losses[i, 31 ^ (1 << view)] - full_loss[i] for view in range(5)]) for i in range(len(rows))])

    n_train = split_counts["train_oof"]
    x_train = cache["tr_b_X"].astype(np.float32)
    x_locked = cache["va_b_X"].astype(np.float32)
    train_utility = exact_loo[:n_train]
    utility_hat = np.zeros_like(exact_loo)
    fold_rows = []
    groups = cache["tr_b_subject"]
    for fold, (fit_ix, test_ix) in enumerate(GroupKFold(n_splits=5).split(x_train, groups=groups)):
        for region in range(n_regions):
            model = Ridge(alpha=1.0)
            model.fit(x_train[fit_ix, :, region, :].reshape(-1, 20), train_utility[fit_ix, :, region].reshape(-1))
            utility_hat[test_ix, :, region] = model.predict(x_train[test_ix, :, region, :].reshape(-1, 20)).reshape(len(test_ix), 5)
        fold_rows.append({"fold": fold, "trainSubjects": len(fit_ix), "heldOutSubjects": len(test_ix)})
    for region in range(n_regions):
        model = Ridge(alpha=1.0)
        model.fit(x_train[:, :, region, :].reshape(-1, 20), train_utility[:, :, region].reshape(-1))
        utility_hat[n_train:, :, region] = model.predict(x_locked[:, :, region, :].reshape(-1, 20)).reshape(len(x_locked), 5)

    def split_summary(start: int, stop: int, seed: int) -> dict:
        phi, loo, learned = exact_phi[start:stop], exact_loo[start:stop], utility_hat[start:stop]
        coal = utilities[start:stop]
        cardinality = {}
        for before_size in range(5):
            marginal = np.zeros((len(phi), 5, n_regions), dtype=np.float64)
            count = math.comb(4, before_size)
            for view in range(5):
                for mask in range(32):
                    if mask & (1 << view) or mask.bit_count() != before_size:
                        continue
                    marginal[:, view] += coal[:, mask | (1 << view)] - coal[:, mask]
            marginal /= count
            cardinality[str(before_size + 1)] = {"addedCoalitionSize": before_size + 1,
                "rankAgreementVsExactFullShapley": rank_metrics(phi.mean(axis=0), marginal.mean(axis=0)),
                "subjectBootstrap95Ci": rank_bootstrap_ci(phi, marginal, bootstrap, seed + before_size)}
        truncated = np.zeros_like(phi)
        for before_size in (2, 3, 4):
            count = math.comb(4, before_size)
            marginal = np.zeros_like(phi)
            for view in range(5):
                for mask in range(32):
                    if mask & (1 << view) or mask.bit_count() != before_size:
                        continue
                    marginal[:, view] += coal[:, mask | (1 << view)] - coal[:, mask]
            truncated += marginal / count
        truncated /= 3
        return {"subjects": stop-start, "coalitionsPerSubject": 31,
                "emptyCoalitionBaseline": "registered canonical template; nonempty coalitions are exact production fuseShape",
                "exactB0LooVsShapley": rank_metrics(phi.mean(axis=0), loo.mean(axis=0)),
                "exactB0LooVsShapleyPairedSubjectBootstrap95Ci": rank_bootstrap_ci(phi, loo, bootstrap, seed+100),
                "foldTrainedRidgeUhatVsExactShapley": rank_metrics(phi.mean(axis=0), learned.mean(axis=0)),
                "foldTrainedRidgeUhatVsExactShapleyPairedSubjectBootstrap95Ci": rank_bootstrap_ci(phi, learned, bootstrap, seed+101),
                "stereoValidTruncatedAddedCoalitionSizes": [3, 4, 5],
                "stereoValidTruncatedVsFull": rank_metrics(phi.mean(axis=0), truncated.mean(axis=0)),
                "stereoValidTruncatedVsFullPairedSubjectBootstrap95Ci": rank_bootstrap_ci(phi, truncated, bootstrap, seed+102),
                "exactB0LooVsStereoValidTruncated": rank_metrics(loo.mean(axis=0), truncated.mean(axis=0)),
                "exactB0LooVsStereoValidTruncatedPairedSubjectBootstrap95Ci": rank_bootstrap_ci(loo, truncated, bootstrap, seed+103),
                "foldTrainedRidgeUhatVsStereoValidTruncated": rank_metrics(learned.mean(axis=0), truncated.mean(axis=0)),
                "foldTrainedRidgeUhatVsStereoValidTruncatedPairedSubjectBootstrap95Ci": rank_bootstrap_ci(learned, truncated, bootstrap, seed+104),
                "cardinalityMarginals": cardinality,
                "shapleyAdditivityErrorMaxMm": float(np.max(np.abs(phi.sum(axis=1) - (utilities[start:stop, 31]-utilities[start:stop, 0])))),
                "subjectsPerFold": fold_rows if start == 0 else None}

    result = {"study": "Exact production fuseShape B0 31-coalition Shapley and OOF-trained utility transfer",
              "protocol": "Every nonempty coalition is fused by src/reconstruct/fusion.ts::fuseShape with the production photo-mode prior and view weights. Exact full-context leave-one-out utilities drop each view and rerun fuseShape. The empty coalition is the canonical template. OOF Uhat uses fixed Ridge(alpha=1) trained on exact B0 LOO targets in four subject-disjoint folds; locked Uhat is fit on all 232 training subjects and evaluated on the 11 locked subjects only.",
              "bootstrapResamples": bootstrap, "splitIdentityAudit": split_audit["crossSplitSourceIdentityOverlap"],
              "train_oof": split_summary(0, n_train, 46000),
              "locked_validation": split_summary(n_train, len(rows), 47000),
              "inputArtifacts": [str(input_path.relative_to(ROOT)), str(runner_path.relative_to(ROOT)), str(output_path.relative_to(ROOT))],
              "limitations": ["This resolves exact B0 operator attribution; it does not establish exact CGF-v5 Stage1 attribution.",
                              "The ridge Uhat is a transparent fold-trained linear predictor of exact B0 LOO utility, not CGF-Net's trained utility encoder.",
                              "The 11 locked identities are evaluated only; no readout, hyperparameter or policy was fit on them."]}
    result_path = OUT / "b0_exact_fuseshape_shapley.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {result_path.relative_to(ROOT)}")


def run_exact_v5_stage1_fuseshape(bootstrap: int) -> None:
    """Train fold-isolated v5 Stage1 and evaluate exact fuseShape coalitions."""
    import torch
    from sklearn.model_selection import GroupKFold
    sys.path.insert(0, str(ROOT / "research"))
    import run_cgf_v5_grand_synthesis as v5

    input_path = OUT / "b0_exact_fuseshape_input.json"
    mesh_path = OUT / "b0_exact_fuseshape_coalitions.f32"
    if not input_path.exists() or not mesh_path.exists():
        raise FileNotFoundError("Run --exact-b0-fuseshape first to create exact coalition inputs")
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    n_train = 232
    if len(payload["rows"]) != 243:
        raise ValueError("Expected the exact 232 OOF + 11 locked coalition input")
    data = np.load(CACHE, allow_pickle=False)
    faces = data["triangles"].astype(np.int64)
    labels = data["region_labels"].astype(np.int64)
    template = data["template"].astype(np.float32)
    regions = [np.flatnonzero(labels == i) for i in range(8)]
    fused = np.fromfile(mesh_path, dtype=np.float32).reshape(243, 32, 468, 3)
    fused[:, 0] = template
    device = v5.DEVICE

    exact_b: dict[str, np.ndarray] = {key: [] for key in ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")}
    views_per_subject = []
    for index, subject_row in enumerate(payload["rows"][:n_train]):
        views_lm = [(np.asarray(view["landmarks"], dtype=np.float64), float(view["width"]), float(view["height"]))
                    for view in subject_row["views"]]
        m_full = fused[index, 31]
        m_loo = np.stack([fused[index, 31 ^ (1 << view)] for view in range(5)])
        xv, rays, vis, _ = v5.compute_view_geometry(views_lm, m_full, faces)
        features = v5.build_view_features_from_lm(views_lm, xv, rays, m_full, m_loo, regions)
        for key, value in (("X", features), ("X_views", xv), ("d_rays", rays), ("vis", vis),
                           ("m_full", m_full), ("m_loo", m_loo),
                           ("target", data["tr_b_target"][index]), ("ref_ratio", data["tr_b_ref_ratio"][index]),
                           ("subject", data["tr_b_subject"][index])):
            exact_b[key].append(value)
        views_per_subject.append(views_lm)
    exact_b = {key: np.asarray(value) for key, value in exact_b.items()}
    if exact_b["X"].shape != (232, 5, 8, 20):
        raise ValueError(f"Unexpected exact Stage1 feature shape {exact_b['X'].shape}")

    L_cot_np = data["L_cot"]
    normals_np = v5.compute_vertex_normals(template.astype(np.float64), faces).astype(np.float32)
    ridge_mask, _, _ = v5.build_fiber_bundle_masks(labels, template, faces)
    H_sr = v5.compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)
    L_cot_t = torch.from_numpy(L_cot_np).to(device)
    normals_t = torch.from_numpy(normals_np).to(device)
    faces_t = torch.from_numpy(faces).to(device)
    edges_t = torch.from_numpy(data["edges"]).to(device)
    adj_t = torch.from_numpy(data["adj_1ring"]).to(device)
    alpha_t = torch.from_numpy(data["region_alpha"]).to(device)
    rigid_t = torch.from_numpy(v5.RIGID_UPPER_FACE).to(device)
    region_idx_t = [torch.from_numpy(ix).to(device) for ix in regions]
    contexts = {key: data[f"tr_c_{key}"] for key in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}
    folds = list(GroupKFold(n_splits=5).split(exact_b["X"], groups=exact_b["subject"]))
    stage1_predictions = np.zeros((243, 32, 468, 3), dtype=np.float32)
    stage1_utility = np.zeros((243, 5, 8), dtype=np.float32)
    fold_records = []

    def evaluate_indices(model: tuple, indices: np.ndarray) -> None:
        enc, fusion, _ = model
        for index in indices:
            views_lm = views_per_subject[index]
            for mask in range(1, 32):
                selected = [view for view in range(5) if mask & (1 << view)]
                m_full = fused[index, mask]
                m_loo = np.stack([fused[index, mask ^ (1 << view)] for view in selected])
                xv, rays, vis, _ = v5.compute_view_geometry([views_lm[v] for v in selected], m_full, faces)
                features = v5.build_view_features_from_lm([views_lm[v] for v in selected], xv, rays, m_full, m_loo, regions)
                with torch.inference_mode():
                    _, utility = enc(torch.from_numpy(features[None]).float().to(device))
                pred, _, flips, _ = v5.infer_single_v5(enc, fusion, None, features, xv, rays, vis,
                    m_full, m_loo, alpha_t, faces_t, adj_t, rigid_t,
                    domain="canonical", use_ood=False)
                if flips:
                    raise AssertionError(f"Stage1 topology flips {flips} at subject {index}, coalition {mask}")
                stage1_predictions[index, mask] = pred.astype(np.float32)
                if mask == 31:
                    stage1_utility[index] = utility[0].cpu().numpy()

    for fold, (train_ix, test_ix) in enumerate(folds):
        train_subjects = set(exact_b["subject"][train_ix].astype(int).tolist())
        context_ix = np.flatnonzero(np.isin(contexts["subject"], list(train_subjects)))
        b_train = {key: value[train_ix] for key, value in exact_b.items()}
        c_train = {key: value[context_ix] for key, value in contexts.items()}
        model = v5.train_v5(False, b_train, c_train, L_cot_np, L_cot_t, normals_np, normals_t,
            ridge_mask, H_sr, alpha_t, faces_t, edges_t, rigid_t, labels, region_idx_t,
            seed=v5.BASE_SEED + fold, use_stage2=False)
        evaluate_indices(model, test_ix)
        fold_records.append({"fold": fold, "trainSubjects": len(train_ix), "heldOutSubjects": len(test_ix),
                             "counterfactualContexts": len(context_ix)})
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"v5 Stage1 exact-input fold {fold+1}/5 complete; held-out {len(test_ix)}", flush=True)

    # The locked evaluation uses one model fit on all 232 training subjects.
    context_ix = np.arange(len(contexts["X"]))
    full_model = v5.train_v5(False, exact_b, contexts, L_cot_np, L_cot_t, normals_np, normals_t,
        ridge_mask, H_sr, alpha_t, faces_t, edges_t, rigid_t, labels, region_idx_t,
        seed=v5.BASE_SEED, use_stage2=False)
    val_features = []
    val_views = []
    for index, subject_row in enumerate(payload["rows"][n_train:], start=n_train):
        views_lm = [(np.asarray(view["landmarks"], dtype=np.float64), float(view["width"]), float(view["height"]))
                    for view in subject_row["views"]]
        val_views.append(views_lm)
        m_full = fused[index, 31]
        m_loo = np.stack([fused[index, 31 ^ (1 << view)] for view in range(5)])
        xv, rays, vis, _ = v5.compute_view_geometry(views_lm, m_full, faces)
        features = v5.build_view_features_from_lm(views_lm, xv, rays, m_full, m_loo, regions)
        val_features.append((xv, rays, vis, features))
    for local_i, (xv, rays, vis, features) in enumerate(val_features):
        index = n_train + local_i
        views_lm = val_views[local_i]
        for mask in range(1, 32):
            selected = [view for view in range(5) if mask & (1 << view)]
            m_full = fused[index, mask]
            m_loo = np.stack([fused[index, mask ^ (1 << view)] for view in selected])
            sub_xv, sub_rays, sub_vis, _ = v5.compute_view_geometry([views_lm[v] for v in selected], m_full, faces)
            sub_features = v5.build_view_features_from_lm([views_lm[v] for v in selected], sub_xv, sub_rays, m_full, m_loo, regions)
            with torch.inference_mode():
                _, utility = full_model[0](torch.from_numpy(sub_features[None]).float().to(device))
            pred, _, flips, _ = v5.infer_single_v5(full_model[0], full_model[1], None, sub_features,
                sub_xv, sub_rays, sub_vis, m_full, m_loo, alpha_t, faces_t,
                adj_t, rigid_t, domain="canonical", use_ood=False)
            if flips:
                raise AssertionError(f"Locked Stage1 topology flips at subject {index}, coalition {mask}")
            stage1_predictions[index, mask] = pred.astype(np.float32)
            if mask == 31:
                stage1_utility[index] = utility[0].cpu().numpy()

    targets = np.concatenate([exact_b["target"], data["va_b_target"]]).astype(np.float32)
    losses = np.zeros((243, 32, 8), dtype=np.float64)
    losses[:, 0] = np.asarray([rmse_by_region(template, targets[i], labels, 8) for i in range(243)])
    for i in range(243):
        for mask in range(1, 32):
            losses[i, mask] = rmse_by_region(stage1_predictions[i, mask], targets[i], labels, 8)
    utilities = losses[:, :1] - losses
    phi = np.stack([exact_shapley(utilities[i], 5) for i in range(243)])
    loo = np.stack([np.stack([losses[i, 31 ^ (1 << view)] - losses[i, 31] for view in range(5)]) for i in range(243)])
    marginal_by_size = np.zeros((243, 5, 5, 8), dtype=np.float64)
    for view in range(5):
        for mask in range(32):
            if mask & (1 << view):
                continue
            before_size = mask.bit_count()
            marginal_by_size[:, view, before_size] += utilities[:, mask | (1 << view)] - utilities[:, mask]
        for before_size in range(5):
            marginal_by_size[:, view, before_size] /= math.comb(4, before_size)
    truncated = marginal_by_size[:, :, 2:5].mean(axis=2)

    def exact_stage1_split(start: int, stop: int, seed: int) -> dict:
        split_phi, split_loo = phi[start:stop], loo[start:stop]
        split_u = stage1_utility[start:stop]
        split_truncated = truncated[start:stop]
        cardinality = {}
        for before_size in range(5):
            value = marginal_by_size[start:stop, :, before_size]
            cardinality[str(before_size + 1)] = {
                "addedCoalitionSize": before_size + 1,
                "rankAgreementVsFullShapley": rank_metrics(split_phi.mean(axis=0), value.mean(axis=0)),
                "subjectBootstrap95Ci": rank_bootstrap_ci(split_phi, value, bootstrap, seed + before_size)}
        return {"subjects": stop-start,
            "looVsExactShapley": rank_metrics(split_phi.mean(axis=0), split_loo.mean(axis=0)),
            "looVsExactShapleyPairedSubjectBootstrap95Ci": rank_bootstrap_ci(split_phi, split_loo, bootstrap, seed+10),
            "uAnisoVsExactShapley": rank_metrics(split_phi.mean(axis=0), split_u.mean(axis=0)),
            "uAnisoVsExactShapleyPairedSubjectBootstrap95Ci": rank_bootstrap_ci(split_phi, split_u, bootstrap, seed+11),
            "stereoValidTruncatedAddedCoalitionSizes": [3, 4, 5],
            "stereoValidTruncatedVsFull": rank_metrics(split_phi.mean(axis=0), split_truncated.mean(axis=0)),
            "stereoValidTruncatedVsFullPairedSubjectBootstrap95Ci": rank_bootstrap_ci(split_phi, split_truncated, bootstrap, seed+12),
            "looVsStereoValidTruncated": rank_metrics(split_loo.mean(axis=0), split_truncated.mean(axis=0)),
            "looVsStereoValidTruncatedPairedSubjectBootstrap95Ci": rank_bootstrap_ci(split_loo, split_truncated, bootstrap, seed+13),
            "uAnisoVsStereoValidTruncated": rank_metrics(split_u.mean(axis=0), split_truncated.mean(axis=0)),
            "uAnisoVsStereoValidTruncatedPairedSubjectBootstrap95Ci": rank_bootstrap_ci(split_u, split_truncated, bootstrap, seed+14),
            "cardinalityMarginals": cardinality,
            "maxShapleyAdditivityErrorMm": float(np.max(np.abs(split_phi.sum(axis=1) - (utilities[start:stop,31]-utilities[start:stop,0])))),
            "subjectResults": [{"shapleyMm": split_phi[i].tolist(), "looUtilityMm": split_loo[i].tolist(),
                                "uAniso": split_u[i].tolist()} for i in range(stop-start)]}

    result = {"study": "Fold-isolated CGF-v5 Stage1 exact-fuseShape coalition Shapley",
              "protocol": "Five-fold GroupKFold models are trained on exact production fuseShape five-view baselines and exact four-view leave-one-out baselines. Every evaluated coalition uses exact production fuseShape for its baseline and each leave-one-out context. The locked model is fit only on the 232 training identities and evaluated on the 11 locked identities.",
              "bootstrapResamples": bootstrap, "folds": fold_records,
              "train_oof": exact_stage1_split(0, 232, 58000),
              "locked_validation": exact_stage1_split(232, 243, 59000),
              "topologyFlips": 0, "peakCudaAllocatedMiB": float(torch.cuda.max_memory_allocated(device)/(1024**2)) if device.type == "cuda" else None,
              "limitations": ["This is a newly trained fold-isolated Stage1 analysis, not the saved Agent 1 v5 checkpoint; exact fuseshape inputs are used throughout.",
                              "The locked cohort contributes evaluation only. No utility model or threshold was tuned on it."]}
    result_path = OUT / "cgf_v5_stage1_exact_fuseshape_shapley.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {result_path.relative_to(ROOT)}")


def run_saved_v5_stage1_exact_locked_shapley(bootstrap: int) -> None:
    """Evaluate Agent 1's frozen Stage1 checkpoint on exact B0 locked coalitions."""
    import torch
    sys.path.insert(0, str(ROOT / "scripts"))
    import study_active_nbv as active

    input_rows = json.loads((OUT / "b0_exact_fuseshape_input.json").read_text(encoding="utf-8"))["rows"]
    coalition_path = OUT / "b0_exact_fuseshape_coalitions.f32"
    n_rows = len(input_rows)
    expected = n_rows * 32 * 468 * 3
    coalition_flat = np.fromfile(coalition_path, dtype=np.float32)
    if coalition_flat.size != expected:
        raise ValueError(f"Expected {expected} exact B0 coalition values, got {coalition_flat.size}")
    coalitions = coalition_flat.reshape(n_rows, 32, 468, 3)
    cache = np.load(CACHE, allow_pickle=False)
    subject_index = {int(subject): i for i, subject in enumerate(cache["va_b_subject"])}
    locked_rows = [(i, row) for i, row in enumerate(input_rows) if row["split"] == "locked_validation"]
    if len(locked_rows) != 11:
        raise ValueError(f"Expected 11 locked coalition subjects, found {len(locked_rows)}")
    v5, irls, models = active.load_v5_models()
    model = models["CGF-v5-Stage1"]
    if v5.DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(v5.DEVICE)
    labels = cache["region_labels"].astype(int)
    region_names = [str(x) for x in cache["region_names"]]
    region_indices = [np.flatnonzero(labels == region) for region in range(8)]
    triangles = cache["triangles"].astype(np.int64)
    all_losses, all_phi, all_loo, all_u = [], [], [], []
    subject_rows = []
    topology_flips = 0
    for cache_row_ix, source in locked_rows:
        subject = int(source["subject"])
        target = cache["va_b_target"][subject_index[subject]].astype(np.float32)
        template = cache["template"].astype(np.float32)
        losses = np.zeros((32, 8), dtype=np.float64)
        losses[0] = rmse_by_region(template, target, labels, 8)
        views = source["views"]
        view_utility = np.zeros((5, 8), dtype=np.float64)
        for mask in range(1, 32):
            selected = [view for view in range(5) if mask & (1 << view)]
            subset_views = [views[view] for view in selected]
            full_mesh = coalitions[cache_row_ix, mask]
            exact_bundle = np.stack([full_mesh, *[
                coalitions[cache_row_ix, mask ^ (1 << view)] for view in selected
            ]]).astype(np.float32)
            replay = active.model_replay(v5, irls, model, subset_views, exact_bundle, triangles,
                                         region_indices, np.asarray(model["ckpt"]["rigid_idx"], dtype=np.int64))
            topology_flips += int(replay["topologyFlips"])
            losses[mask] = rmse_by_region(replay["prediction"], target, labels, 8)
            if mask == 31:
                view_utility = replay["viewUtilities"].astype(np.float64)
        utilities = losses[0:1] - losses
        phi = exact_shapley(utilities, 5)
        loo = np.stack([losses[31 ^ (1 << view)] - losses[31] for view in range(5)])
        all_losses.append(losses)
        all_phi.append(phi)
        all_loo.append(loo)
        all_u.append(view_utility)
        subject_rows.append({"subject": subject, "shapleyMm": phi.tolist(),
                             "looUtilityMm": loo.tolist(), "frozenUAniso": view_utility.tolist(),
                             "maxShapleyAdditivityErrorMm": float(np.max(np.abs(phi.sum(axis=0)-utilities[31])))})
    losses = np.asarray(all_losses)
    phi = np.asarray(all_phi)
    loo = np.asarray(all_loo)
    u_aniso = np.asarray(all_u)
    cardinality_marginals = np.zeros((11, 5, 5, 8), dtype=np.float64)
    factorial = [1, 1, 2, 6, 24, 120]
    for size_before in range(5):
        for mask in range(32):
            if mask.bit_count() != size_before:
                continue
            for view in range(5):
                if mask & (1 << view):
                    continue
                cardinality_marginals[:, view, size_before] += losses[:, mask] - losses[:, mask | (1 << view)]
        cardinality_marginals[:, :, size_before] /= math.comb(4, size_before)
    truncated = cardinality_marginals[:, :, 2:5].mean(axis=2)
    result = {"study": "Saved Agent 1 CGF-v5 Stage1 frozen checkpoint on exact B0 fuseShape locked coalitions",
        "checkpoint": "artifacts/cgf_v5_checkpoints/CGF-v5-Stage1.pt",
        "protocol": "Locked-only evaluation of the saved frozen Agent 1 Stage1 checkpoint. Exact B0 production fuseShape meshes for all 32 coalition masks are reused, and each subset's five-view inputs receive the exact corresponding leave-one-out mesh for every included view. The 11 locked targets are accessed only for coalition loss/attribution scoring. No training, calibration, or threshold selection is performed on locked subjects. OOF is deliberately omitted because this saved checkpoint has seen the training identities.",
        "subjects": 11, "coalitionsPerSubject": 31, "bootstrapResamples": bootstrap,
        "regions": region_names, "topologyFlips": topology_flips,
        "looVsExactShapley": rank_metrics(phi.mean(axis=0), loo.mean(axis=0)),
        "looVsExactShapleyPairedSubjectBootstrap95Ci": rank_bootstrap_ci(phi, loo, bootstrap, 75011),
        "uAnisoVsExactShapley": rank_metrics(phi.mean(axis=0), u_aniso.mean(axis=0)),
        "uAnisoVsExactShapleyPairedSubjectBootstrap95Ci": rank_bootstrap_ci(phi, u_aniso, bootstrap, 75012),
        "stereoValidTruncatedAddedCoalitionSizes": [3, 4, 5],
        "stereoValidTruncatedVsFull": rank_metrics(phi.mean(axis=0), truncated.mean(axis=0)),
        "stereoValidTruncatedVsFullPairedSubjectBootstrap95Ci": rank_bootstrap_ci(phi, truncated, bootstrap, 75013),
        "cardinalityMarginals": {str(k+1): {"addedCoalitionSize": k+1,
            "rankAgreementVsFullShapley": rank_metrics(phi.mean(axis=0), cardinality_marginals[:, :, k].mean(axis=0)),
            "subjectBootstrap95Ci": rank_bootstrap_ci(phi, cardinality_marginals[:, :, k], bootstrap, 75100+k)} for k in range(5)},
        "subjectResults": subject_rows,
        "maxShapleyAdditivityErrorMm": float(max(row["maxShapleyAdditivityErrorMm"] for row in subject_rows)),
        "peakCudaAllocatedMiB": float(torch.cuda.max_memory_allocated(v5.DEVICE)/(1024**2)) if v5.DEVICE.type == "cuda" else None}
    path = OUT / "cgf_v5_saved_stage1_exact_locked_shapley.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path.relative_to(ROOT)}")
    print(json.dumps({k: result[k] for k in ("looVsExactShapley", "uAnisoVsExactShapley", "stereoValidTruncatedVsFull", "peakCudaAllocatedMiB")}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--exact-b0-fuseshape", action="store_true")
    parser.add_argument("--exact-v5-stage1-fuseshape", action="store_true")
    parser.add_argument("--saved-v5-stage1-exact-locked", action="store_true")
    parser.add_argument("--mica-v5-transfer", action="store_true")
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    if args.exact_b0_fuseshape:
        run_exact_b0_fuseshape(args.bootstrap)
        return
    if args.exact_v5_stage1_fuseshape:
        run_exact_v5_stage1_fuseshape(args.bootstrap)
        return
    if args.saved_v5_stage1_exact_locked:
        run_saved_v5_stage1_exact_locked_shapley(args.bootstrap)
        return
    if args.mica_v5_transfer:
        run_mica_v5_utility_transfer(args.bootstrap)
        return
    with np.load(CACHE, allow_pickle=False) as data:
        result = {"study": "Exact five-view regional coalition Shapley attribution", "units": "mm", "cache": str(CACHE.relative_to(ROOT)),
                  "splits": {"train_oof": evaluate_split(data, "tr", args.bootstrap), "locked_validation": evaluate_split(data, "va", args.bootstrap)},
                  "frozenCgfV3LockedValidation": {"full": evaluate_frozen_cgf_v3("CGF-v3-Full"), "e3": evaluate_frozen_cgf_v3("CGF-v3-E3-Control")},
                  "limitations": ["Coalition values use cached per-view 468-point geometry and visibility-weighted averaging, not reruns of fuseShape.",
                                  "No cached learned utility predictions are present in the CGF geometric cache.",
                                  "Cross-backbone transfer requires corresponding per-view mesh arrays and is omitted when absent."]}
    pending = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "artifacts").glob("cgf_v3_*") if p.is_file())
    result["cgfV3ArtifactsDetected"] = pending
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "shapley_attribution.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path.relative_to(ROOT)}")
    for name, split in result["splits"].items():
        print(name, split["subjects"], "subjects", "Shapley/LOO Spearman", split["looVsShapleyRanks"]["spearman"])
    from study_oof_fuseshape_shapley import main as run_fold_isolated_fuseshape
    run_fold_isolated_fuseshape()


if __name__ == "__main__":
    main()
