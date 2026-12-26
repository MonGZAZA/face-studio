"""Robust rank-4 multi-view landmark denoising for staged FaceStudio RGB.

This is a geometry-consistency preprocessor, not a trained accuracy claim. It
uses normalized MediaPipe x/y coordinates and does not use camera calibration.
The rank-4 affine measurement model is weak-perspective; robust IRLS reduces
the influence of isolated landmark outliers. No model/checkpoint files are
modified by this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN_MANIFEST = ROOT / "research-data" / "realdenseface-av256-train" / "input-manifest.json"
VAL_MANIFEST = ROOT / "research-data" / "realdenseface-av256-validation" / "input-manifest.json"
MODEL = ROOT / "public" / "models" / "face_landmarker.task"
OUT = ROOT / "artifacts" / "rnd_signals"


def _rank4_fit(matrix: np.ndarray) -> np.ndarray:
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    return (u[:, :4] * s[:4]) @ vt[:4]


def _normalize_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = points.mean(axis=0)
    distance = np.linalg.norm(points - center, axis=1).mean()
    scale = np.sqrt(2.0) / max(float(distance), 1e-8)
    transform = np.asarray([[scale, 0, -scale * center[0]], [0, scale, -scale * center[1]], [0, 0, 1]], dtype=float)
    homogeneous = np.column_stack((points, np.ones(len(points))))
    normalized = (transform @ homogeneous.T).T[:, :2]
    return normalized, transform


def _enforce_rank2(fundamental: np.ndarray) -> np.ndarray:
    u, s, vt = np.linalg.svd(fundamental)
    s[-1] = 0
    result = (u * s) @ vt
    return result / max(np.linalg.norm(result), 1e-12)


def _fit_fundamental(left: np.ndarray, right: np.ndarray, weights: np.ndarray) -> np.ndarray:
    left_n, t_left = _normalize_points(left)
    right_n, t_right = _normalize_points(right)
    x, y = left_n.T
    xp, yp = right_n.T
    design = np.column_stack((xp*x, xp*y, xp, yp*x, yp*y, yp, x, y, np.ones(len(x))))
    _, _, vt = np.linalg.svd(design * np.sqrt(weights[:, None]), full_matrices=False)
    fn = _enforce_rank2(vt[-1].reshape(3, 3))
    return _enforce_rank2(t_right.T @ fn @ t_left)


def _sampson(left: np.ndarray, right: np.ndarray, fundamental: np.ndarray) -> np.ndarray:
    xl = np.column_stack((left, np.ones(len(left))))
    xr = np.column_stack((right, np.ones(len(right))))
    fxl = (fundamental @ xl.T).T
    ftxr = (fundamental.T @ xr.T).T
    residual = np.sum(xr * fxl, axis=1)
    denom = fxl[:, 0]**2 + fxl[:, 1]**2 + ftxr[:, 0]**2 + ftxr[:, 1]**2
    return residual / np.sqrt(np.maximum(denom, 1e-12))


def robust_fundamental(left: np.ndarray, right: np.ndarray, *, iterations: int = 8) -> tuple[np.ndarray, dict]:
    weights = np.ones(len(left), dtype=float)
    fundamental = _fit_fundamental(left, right, weights)
    for _ in range(iterations):
        residual = np.abs(_sampson(left, right, fundamental))
        scale = max(float(np.median(residual) * 1.4826), 1e-7)
        weights = np.minimum(1.0, (1.5 * scale) / np.maximum(residual, 1e-12))
        fundamental = _fit_fundamental(left, right, weights)
    residual = np.abs(_sampson(left, right, fundamental))
    return fundamental, {"medianSampson": float(np.median(residual)), "p95Sampson": float(np.quantile(residual, .95)),
                         "huberRejectedLandmarks": int((weights < .999).sum())}


def _refine_epipolar(points: np.ndarray, prior: np.ndarray, fundamentals: dict[tuple[int, int], np.ndarray], *,
                     iterations: int = 6, prior_weight: float = 0.2) -> np.ndarray:
    result = points.astype(np.float64).copy()
    # Damped per-view 2x2 normal equations, with a proximal term to retain the
    # low-rank shape prior in the epipolar null direction.
    for _ in range(iterations):
        grad = np.zeros_like(result)
        h00 = np.full((5, 468), prior_weight, dtype=float)
        h01 = np.zeros((5, 468), dtype=float)
        h11 = np.full((5, 468), prior_weight, dtype=float)
        for (i, j), f in fundamentals.items():
            xi = np.column_stack((result[i], np.ones(468)))
            xj = np.column_stack((result[j], np.ones(468)))
            fi = (f @ xi.T).T
            ftj = (f.T @ xj.T).T
            residual = np.sum(xj * fi, axis=1)
            ji = ftj[:, :2]
            jj = fi[:, :2]
            denom = np.sum(ji**2, axis=1) + np.sum(jj**2, axis=1)
            scale = max(float(np.median(np.abs(residual)) * 1.4826), 1e-7)
            robust = np.minimum(1.0, 1.5 * scale / np.maximum(np.abs(residual), 1e-12))
            w = robust / np.maximum(denom, 1e-8)
            for view, jac in ((i, ji), (j, jj)):
                a, b = jac[:, 0], jac[:, 1]
                grad[view, :, 0] += w * a * residual
                grad[view, :, 1] += w * b * residual
                h00[view] += w * a * a
                h01[view] += w * a * b
                h11[view] += w * b * b
        grad += prior_weight * (result - prior)
        det = np.maximum(h00*h11 - h01*h01, 1e-8)
        dx = -(h11*grad[:, :, 0] - h01*grad[:, :, 1]) / det
        dy = -(-h01*grad[:, :, 0] + h00*grad[:, :, 1]) / det
        step = np.stack((dx, dy), axis=-1)
        norm = np.linalg.norm(step, axis=-1, keepdims=True)
        step *= np.minimum(1.0, .01 / np.maximum(norm, 1e-12))
        result += step
    return result.astype(np.float32)


def robust_rank4_denoise(landmarks: np.ndarray, *, iterations: int = 12, huber_delta: float = 1.5) -> tuple[np.ndarray, dict]:
    """Denoise one [5, 468, 2] normalized landmark stack using Huber IRLS."""
    values = np.asarray(landmarks, dtype=np.float64)
    if values.shape != (5, 468, 2):
        raise ValueError(f"Expected [5, 468, 2], got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Landmark stack contains missing or non-finite coordinates")
    matrix = values.transpose(0, 2, 1).reshape(10, 468)
    fit = _rank4_fit(matrix)
    weights = np.ones_like(matrix)
    fundamentals: dict[tuple[int, int], np.ndarray] = {}
    f_metrics: list[dict] = []
    for _ in range(iterations):
        residual = matrix - fit
        # Huber scale is robust to a few displaced points while preserving
        # ordinary detector noise. Threshold is expressed in normalized image
        # coordinates and estimated from this subject only.
        point_residual = np.sqrt((residual[0::2] ** 2 + residual[1::2] ** 2).mean(axis=0))
        scale = max(float(np.median(point_residual) * 1.4826), 1e-6)
        cutoff = huber_delta * scale
        point_weight = np.minimum(1.0, cutoff / np.maximum(point_residual, 1e-12))
        if not fundamentals:
            epi_residual = np.zeros(468, dtype=float)
            for left_view in range(5):
                for right_view in range(left_view + 1, 5):
                    fundamental, metric = robust_fundamental(values[left_view], values[right_view])
                    fundamentals[(left_view, right_view)] = fundamental
                    f_metrics.append(metric)
                    epi_residual += np.abs(_sampson(values[left_view], values[right_view], fundamental))
            epi_residual /= len(fundamentals)
            epi_scale = max(float(np.median(epi_residual) * 1.4826), 1e-7)
            epi_weight = np.minimum(1.0, 1.5 * epi_scale / np.maximum(epi_residual, 1e-12))
            point_weight *= epi_weight
        weights = np.repeat(point_weight[None, :], 10, axis=0)
        root = np.sqrt(weights)
        weighted_fit = _rank4_fit(root * matrix)
        fit = weighted_fit / np.maximum(root, 1e-3)
    output = fit.reshape(5, 2, 468).transpose(0, 2, 1)
    residual = np.linalg.norm(values - output, axis=2)
    raw_view_centered = values - values.mean(axis=1, keepdims=True)
    den_view_centered = output - output.mean(axis=1, keepdims=True)
    detail = {
        "rawRobustResidualMedian": float(np.median(residual)),
        "rawRobustResidualP95": float(np.quantile(residual, .95)),
        "downweightedLandmarks": int((np.median(weights, axis=0) < .999).sum()),
        "rawCrossViewCenteredRms": float(np.sqrt(np.mean((raw_view_centered - raw_view_centered.mean(axis=0)) ** 2))),
        "denoisedCrossViewCenteredRms": float(np.sqrt(np.mean((den_view_centered - den_view_centered.mean(axis=0)) ** 2))),
        "meanPairwiseSampsonP95": float(np.mean([m["p95Sampson"] for m in f_metrics])),
        "meanPairwiseHuberRejectedLandmarks": float(np.mean([m["huberRejectedLandmarks"] for m in f_metrics])),
    }
    return output.astype(np.float32), detail


def detect_manifest(manifest_path: Path, *, max_subjects: int | None = None) -> dict:
    import mediapipe as mp

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = manifest["rows"][:max_subjects]
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
        output_facial_transformation_matrixes=False,
    )
    landmarks, subjects, source_ids, detection_counts = [], [], [], []
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        for row in rows:
            views = []
            # Standard five-view captures use the first five manifest slots.
            # For RDF-11, this is a fixed five-view subset of the 24-view pool.
            selected_photos = row["photos"][:5]
            for photo_index, photo in enumerate(selected_photos):
                view = photo.get("view", photo_index) if isinstance(photo, dict) else photo_index
                image_name = Path(photo).name if isinstance(photo, str) else f"{view}.png"
                image = manifest_path.parent / "captures" / str(row["subject"]) / image_name
                result = landmarker.detect(mp.Image.create_from_file(str(image)))
                if not result.face_landmarks:
                    views.append(None)
                    continue
                points = result.face_landmarks[0]
                if len(points) < 468:
                    views.append(None)
                    continue
                views.append(np.asarray([(p.x, p.y) for p in points[:468]], dtype=np.float32))
            complete = len(views) == 5 and all(view is not None for view in views)
            subjects.append(int(row["subject"]))
            source_ids.append(str(row.get("source_subject", row.get("sourceSubject", row["subject"]))))
            detection_counts.append(sum(view is not None for view in views))
            landmarks.append(np.stack(views) if complete else np.full((5, 468, 2), np.nan, dtype=np.float32))
            print(f"{manifest['dataset']} subject {row['subject']}: {detection_counts[-1]}/{len(views)} views", flush=True)
    return {"dataset": manifest["dataset"], "split": manifest["subject_split"], "subjects": np.asarray(subjects),
            "sourceIds": source_ids, "landmarks": np.stack(landmarks), "detectedViews": np.asarray(detection_counts),
            "manifestSha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "detectorSha256": hashlib.sha256(MODEL.read_bytes()).hexdigest()}


def process(data: dict, *, bootstrap_seed: int = 21031) -> tuple[dict, np.ndarray]:
    raw = data["landmarks"]
    denoised = np.full_like(raw, np.nan)
    rows = []
    for index, stack in enumerate(raw):
        if not np.isfinite(stack).all():
            rows.append({"subject": int(data["subjects"][index]), "completeFiveViewSet": False,
                         "detectedViews": int(data["detectedViews"][index])})
            continue
        value, metrics = robust_rank4_denoise(stack)
        denoised[index] = value
        rows.append({"subject": int(data["subjects"][index]), "completeFiveViewSet": True, **metrics})
    complete = [row for row in rows if row["completeFiveViewSet"]]
    complete_raw = raw[np.isfinite(raw).all(axis=(1, 2, 3))]
    stress = synthetic_outlier_stress(complete_raw, seed=bootstrap_seed) if len(complete_raw) else None
    return {"method": "subject-wise calibration-free rank-4 weak-perspective SVD with Huber IRLS",
            "detector": "public/models/face_landmarker.task, first 468 MediaPipe landmarks, normalized x/y",
            "dataset": data["dataset"], "split": data["split"], "subjects": len(rows),
            "completeFiveViewSubjects": len(complete), "incompleteFiveViewSubjects": len(rows)-len(complete),
            "meanRawResidualMedian": float(np.mean([r["rawRobustResidualMedian"] for r in complete])) if complete else None,
            "meanRawResidualP95": float(np.mean([r["rawRobustResidualP95"] for r in complete])) if complete else None,
            "meanDownweightedLandmarksPerSubject": float(np.mean([r["downweightedLandmarks"] for r in complete])) if complete else None,
            "syntheticOutlierStress": stress,
            "subjectsDetail": rows,
            "limitations": ["Residual reduction is an unsupervised consistency diagnostic, not a ground-truth accuracy gain.",
                            "Pairwise fundamental matrices provide projective epipolar gating, but there is no explicit calibrated perspective-camera or nonlinear perspective correction.",
                            "No frozen B0 or CGF-v5.1 replay is performed here; their input contracts require the production image-to-mesh pipeline."]}, denoised


def synthetic_outlier_stress(raw: np.ndarray, *, seed: int, n_boot: int = 10_000) -> dict:
    """Inject known 2D outliers; report recovery against original detector points.

    Original MediaPipe points are a pseudo-reference, not ground truth. This
    stress test quantifies rejection of added corruption only.
    """
    rng = np.random.default_rng(seed)
    result = {}
    n = len(raw)
    for k in (1, 2, 3):
        baseline, recovered, all_baseline, all_recovered = [], [], [], []
        for stack in raw:
            corrupted = stack.copy()
            selected_views = rng.choice(5, size=k, replace=False)
            mask = np.zeros((5, 468), dtype=bool)
            for view in selected_views:
                points = rng.choice(468, size=max(1, int(round(468 * .05))), replace=False)
                mask[view, points] = True
                corrupted[view, points] += rng.normal(0, .06, size=(len(points), 2)).astype(np.float32)
            denoised, _ = robust_rank4_denoise(corrupted)
            baseline.append(float(np.sqrt(np.mean(np.sum((corrupted[mask] - stack[mask]) ** 2, axis=-1)))))
            recovered.append(float(np.sqrt(np.mean(np.sum((denoised[mask] - stack[mask]) ** 2, axis=-1)))))
            all_baseline.append(float(np.sqrt(np.mean(np.sum((corrupted - stack) ** 2, axis=-1)))))
            all_recovered.append(float(np.sqrt(np.mean(np.sum((denoised - stack) ** 2, axis=-1)))))
        paired = np.asarray(baseline) - np.asarray(recovered)
        all_paired = np.asarray(all_baseline) - np.asarray(all_recovered)
        ci_rng = np.random.default_rng(seed + k)
        samples = np.asarray([paired[ci_rng.integers(0, n, n)].mean() for _ in range(n_boot)])
        all_samples = np.asarray([all_paired[ci_rng.integers(0, n, n)].mean() for _ in range(n_boot)])
        result[str(k)] = {"corruptedViewsPerSubject": k, "landmarksCorruptedPerView": "5%",
            "displacementSigmaNormalizedImage": .06, "subjects": n,
            "corruptedPointRmseBaseline": float(np.mean(baseline)),
            "corruptedPointRmseAfterDenoising": float(np.mean(recovered)),
            "corruptedPointRmseReduction": float(paired.mean()),
            "corruptedPointRmseReductionSubjectBootstrap95Ci": [float(v) for v in np.quantile(samples, [.025, .975])],
            "allPointRmseBaseline": float(np.mean(all_baseline)), "allPointRmseAfterDenoising": float(np.mean(all_recovered)),
            "allPointRmseReduction": float(all_paired.mean()),
            "allPointRmseReductionSubjectBootstrap95Ci": [float(v) for v in np.quantile(all_samples, [.025, .975])],
            "units": "normalized image coordinate; not millimetres"}
    return result


def score_exact_fuseshape_replay() -> dict:
    cache=np.load(ROOT/'research-data'/'cgf-geometric-cache.npz',allow_pickle=False)
    regions=cache['region_labels']; rng=np.random.default_rng(20261231)
    summaries={}
    def measurement(mesh: np.ndarray) -> float:
        alar=float(np.linalg.norm(mesh[129]-mesh[358])); iod=float(np.linalg.norm(mesh[133]-mesh[362]))
        return alar/max(iod,1e-9)
    for cohort,prefix in (('rdf232','tr'),('rdf11','va')):
        replay=json.loads((OUT/f'fuseshape_landmark_denoiser_{cohort}.json').read_text(encoding='utf-8'))
        target_by_subject={int(s):(cache[f'{prefix}_b_target'][i],float(cache[f'{prefix}_b_ref_ratio'][i])) for i,s in enumerate(cache[f'{prefix}_b_subject'])}
        per=[]
        for row in replay['rows']:
            target,reference_ratio=target_by_subject[int(row['subject'])]
            raw=np.asarray(row['rawPositionsCm'],dtype=float).reshape(468,3)
            den=np.asarray(row['denoisedPositionsCm'],dtype=float).reshape(468,3)
            labels=np.arange(468)
            d_raw=raw-target; d_den=den-target
            raw_whole=float(np.sqrt(np.mean(np.sum(d_raw*d_raw,axis=1)))*10)
            den_whole=float(np.sqrt(np.mean(np.sum(d_den*d_den,axis=1)))*10)
            nose=regions==3
            raw_nose=float(np.sqrt(np.mean(np.sum(d_raw[nose]*d_raw[nose],axis=1)))*10)
            den_nose=float(np.sqrt(np.mean(np.sum(d_den[nose]*d_den[nose],axis=1)))*10)
            raw_ratio=measurement(raw); den_ratio=measurement(den)
            per.append({'subject':int(row['subject']),'rawWholeRmseMm':raw_whole,'denoisedWholeRmseMm':den_whole,
                'rawNoseRmseMm':raw_nose,'denoisedNoseRmseMm':den_nose,
                'rawReferenceRatioApePercent':abs(raw_ratio/reference_ratio-1)*100,
                'denoisedReferenceRatioApePercent':abs(den_ratio/reference_ratio-1)*100,
                'rawDirectRatio':raw_ratio,'denoisedDirectRatio':den_ratio,'referenceRatio':reference_ratio})
        summary={}
        metric_pairs=(('wholeRmseMm','rawWholeRmseMm','denoisedWholeRmseMm'),('noseRmseMm','rawNoseRmseMm','denoisedNoseRmseMm'),
            ('directReferenceRatioMapePercent','rawReferenceRatioApePercent','denoisedReferenceRatioApePercent'))
        n=len(per)
        for name,raw_key,den_key in metric_pairs:
            raw_values=np.asarray([r[raw_key] for r in per]); den_values=np.asarray([r[den_key] for r in per]); delta=den_values-raw_values
            samples=np.asarray([delta[rng.integers(0,n,n)].mean() for _ in range(10_000)])
            summary[name]={'rawMean':float(raw_values.mean()),'denoisedMean':float(den_values.mean()),'denoisedMinusRawMean':float(delta.mean()),
                'pairedSubjectBootstrap95CiDenoisedMinusRaw':[float(x) for x in np.quantile(samples,[.025,.975])],
                'subjectsImproved':int((delta<0).sum()),'subjects':n}
        summaries[cohort]={'subjects':n,'summary':summary,'rows':per,'protocol':'Exact production fuseShape, perspective:false; frozen/no training. RDF-232 score uses only its matched 232 cached scan targets; RDF-11 targets are scored once and never used for fitting or tuning.'}
    output={'study':'Exact fuseShape replay of robustly denoised MediaPipe x/y','method':'Raw and denoised 468 x/y; original MediaPipe z, image dimensions and view weights preserved. Exact 5-view fuseShape outputs are compared against matched scan-derived targets.',
      'splits':summaries,'limitations':['This evaluates B0/production fuseShape only; no frozen CGF-v5.1 replay is included.','Direct ratio MAPE is relative to the saved scan reference ratio; no readout calibration is fitted.','The denoiser output is unsupervised, and the injected outlier stress references the original detector landmarks rather than ground truth.']}
    (OUT/'fuseshape_landmark_denoising_metrics.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("rdf-train", "rdf-validation"))
    parser.add_argument("--max-subjects", type=int)
    parser.add_argument("--reuse-raw", action="store_true", help="reuse artifacts/rnd_signals/raw_landmarks_{rdf232|rdf11}.npz")
    parser.add_argument("--score-fuseshape", action="store_true", help="score existing exact production fuseShape replay outputs")
    args = parser.parse_args()
    if args.score_fuseshape:
        result=score_exact_fuseshape_replay()
        print(json.dumps({split:{k:v['summary'] for k,v in data.items() if k=='summary'} for split,data in result['splits'].items()},indent=2))
        return
    if args.cohort is None: parser.error('--cohort is required unless --score-fuseshape is set')
    manifest = TRAIN_MANIFEST if args.cohort == "rdf-train" else VAL_MANIFEST
    name = "rdf232" if args.cohort == "rdf-train" else "rdf11"
    raw_cache = OUT / f"raw_landmarks_{name}.npz"
    if args.reuse_raw:
        cached = np.load(raw_cache, allow_pickle=False)
        meta = json.loads((OUT / f"landmark_denoiser_{name}.json").read_text(encoding="utf-8")) if (OUT / f"landmark_denoiser_{name}.json").exists() else {}
        data = {"dataset": "RealDenseFace-Ava256", "split": "official train" if name == "rdf232" else "official validation locked RDF-11",
                "subjects": cached["subjects"], "sourceIds": cached["source_ids"].tolist(),
                "landmarks": cached["raw_landmarks"], "detectedViews": cached["detected_views"],
                "manifestSha256": meta.get("manifestSha256", "cached"), "detectorSha256": meta.get("detectorSha256", "cached")}
    else:
        data = detect_manifest(manifest, max_subjects=args.max_subjects)
    allowed = None
    if args.cohort == "rdf-train":
        cache = np.load(ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
        allowed = set(int(v) for v in np.unique(cache["tr_b_subject"]))
    elif args.cohort == "rdf-validation":
        cache = np.load(ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
        allowed = set(int(v) for v in np.unique(cache["va_b_subject"]))
    if allowed is not None:
        keep = np.asarray([int(subject) in allowed for subject in data["subjects"]])
        for key in ("subjects", "landmarks", "detectedViews"):
            data[key] = data[key][keep]
        data["sourceIds"] = [value for value, use in zip(data["sourceIds"], keep) if use]
    result, denoised = process(data)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"raw_landmarks_{name}.npz", subjects=data["subjects"], source_ids=np.asarray(data["sourceIds"]),
                        raw_landmarks=data["landmarks"], detected_views=data["detectedViews"])
    # Store actual denoised values separately without touching the raw cache.
    np.savez_compressed(OUT / f"denoised_landmarks_{name}.npz", subjects=data["subjects"], source_ids=np.asarray(data["sourceIds"]),
                        denoised_landmarks=denoised)
    output = OUT / f"landmark_denoiser_{name}.json"
    output.write_text(json.dumps({**result, "manifestSha256": data["manifestSha256"], "detectorSha256": data["detectorSha256"]}, indent=2)+"\n", encoding="utf-8")
    # Keep MediaPipe z and image dimensions unchanged; replace only x/y with
    # the robustly denoised values so the production fuseShape operator can be
    # replayed without adapting its input contract.
    source_landmarks=ROOT/('research-data/realdenseface-train-face-studio-landmarks.json' if name=='rdf232' else 'research-data/realdenseface-face-studio-landmarks.json')
    landmark_doc=json.loads(source_landmarks.read_text(encoding='utf-8'))
    source_rows={}
    for row in landmark_doc['rows']:
        source_rows.setdefault(int(row['subject']),[]).append(row)
    input_rows=[]
    for i,subject in enumerate(data['subjects']):
        source_views=sorted(source_rows[int(subject)],key=lambda x:int(x['view']))
        if len(source_views)!=5 or not np.isfinite(denoised[i]).all():
            continue
        views=[]
        for vi,row in enumerate(source_views):
            points=np.asarray(row['landmarks'],dtype=np.float32)[:468].copy()
            if np.max(np.abs(points[:,:2]-data['landmarks'][i,vi]))>1e-6:
                raise ValueError(f"Fresh detector xy does not match saved Face Studio record for {subject}/{vi}")
            points[:,:2]=denoised[i,vi]
            views.append({'view':int(row['view']),'width':int(row['width']),'height':int(row['height']),
                          'rawLandmarks':np.asarray(row['landmarks'],dtype=np.float32)[:468].reshape(-1).tolist(),
                          'denoisedLandmarks':points.reshape(-1).tolist()})
        input_rows.append({'subject':int(subject),'sourceId':data['sourceIds'][i],'views':views})
    (OUT/f'fuseShape_inputs_{name}.json').write_text(json.dumps({'dataset':'RealDenseFace-Ava256','split':data['split'],'subjects':len(input_rows),
        'viewsPerSubject':5,'inputSource':str(source_landmarks.relative_to(ROOT)),'denoiserArtifact':output.name,'rows':input_rows},separators=(',',':'))+'\n',encoding='utf-8')
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
