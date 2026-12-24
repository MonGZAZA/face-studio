"""Transfer the frozen five-view surface-aware corrector to AST-Face."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dense_ply_io import TriangleMesh, write_ply
from evaluate_realdenseface_corrector_on_ast import paired_delta, score, summarize
from score_3dmdlab_face_studio_surface import apply_ratio_to_mesh
from score_realdenseface_dense_surface_shape_cues import canonical_fs
from score_realdenseface_dense_uv_correction import measurements
from train_realdenseface_generic_dinov2_camera_normal_predictor import load_encoder
from train_realdenseface_topology_regularized_corrector import SCALE_MM, VertexViewCorrector

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
BASE = DATA / "skullptor-normal-estimator"
CHECKPOINT = BASE / "surface-aware-projected-corrector-area-guard5-best.pt"
OUT = DATA / "dense-benchmark" / "surface-aware-corrector-ast-transfer.json"
MESH_DIR = DATA / "dense-benchmark" / "surface-aware-corrector-ast-meshes"
FEATURE_CACHE = ROOT / "work" / "ast-surface-aware-dinov2-features-fp16.npy"
ALIGN = np.asarray([33, 133, 263, 362, 2, 61, 291], dtype=np.int64)
MASK_IDS = np.asarray([129, 358, 133, 362], dtype=np.int64)


def paired(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boot = rng.choice(d, size=(50_000, len(d)), replace=True).mean(axis=1)
    return {"meanDifference": float(d.mean()),
            "ci95": [float(x) for x in np.quantile(boot, [.025, .975])],
            "candidateBetter": int(np.sum(d < 0)), "candidateWorse": int(np.sum(d > 0))}


def extract_features(subjects: list[int], device: torch.device) -> np.ndarray:
    shape = (len(subjects), 5, 768, 18, 18)
    FEATURE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    if FEATURE_CACHE.exists():
        cache = np.load(FEATURE_CACHE, mmap_mode="r")
        if cache.shape == shape and cache.dtype == np.float16:
            return cache
        FEATURE_CACHE.unlink()
    cache = np.lib.format.open_memmap(FEATURE_CACHE, mode="w+", dtype=np.float16, shape=shape)
    encoder = load_encoder(device).eval()
    mean = torch.tensor((.485, .456, .406), device=device)[None, :, None, None]
    std = torch.tensor((.229, .224, .225), device=device)[None, :, None, None]
    with torch.inference_mode():
        for subject_index, subject in enumerate(subjects):
            for view in range(5):
                image_path = DATA / "dense-benchmark" / "uvfacefusion" / "all" / "subjects" / str(subject) / "mv_image" / f"{view}.png"
                with Image.open(image_path) as image:
                    rgb = np.asarray(image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.
                tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device)
                tensor = F.interpolate(tensor, size=(252, 252), mode="bicubic", align_corners=False)
                tokens = encoder.forward_features((tensor - mean) / std)
                if tokens.shape[1:] != (325, 768):
                    raise ValueError(f"Unexpected DINOv2 output: {tuple(tokens.shape)}")
                grid = tokens[:, 1:].reshape(1, 18, 18, 768).permute(0, 3, 1, 2)[0]
                cache[subject_index, view] = grid.cpu().numpy().astype(np.float16)
            if (subject_index + 1) % 16 == 0 or subject_index + 1 == len(subjects):
                print(f"DINO feature extraction: {subject_index + 1}/{len(subjects)} subjects", flush=True)
    cache.flush()
    del encoder, cache
    return np.load(FEATURE_CACHE, mmap_mode="r")


def view_inputs(base_cm: np.ndarray, landmarks: np.ndarray, camera_json: dict,
                masks: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    projected, visible, directions = [], [], []
    object_points = np.asarray(base_cm, dtype=np.float64)
    for view in range(5):
        image_points = np.asarray(landmarks[view, :, :2], dtype=np.float64) * 512.
        k = np.asarray(camera_json["intrinsics"][view], dtype=np.float64) * (512. / float(camera_json["image_size"]))
        k[2, 2] = 1.
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            object_points, image_points, k, np.zeros(5), flags=cv2.SOLVEPNP_EPNP,
            reprojectionError=8., iterationsCount=500, confidence=.999)
        if not ok or inliers is None or len(inliers) < 100:
            raise ValueError(f"AST view {view}: PnP failed/weak ({0 if inliers is None else len(inliers)} inliers)")
        ii = inliers[:, 0]
        cv2.solvePnPRefineLM(object_points[ii], image_points[ii], k, np.zeros(5), rvec, tvec)
        pixels, _ = cv2.projectPoints(object_points, rvec, tvec, k, np.zeros(5))
        pixels = pixels[:, 0].astype(np.float32)
        mask = masks[view]
        px = np.rint(pixels[:, 0]).astype(np.int64)
        py = np.rint(pixels[:, 1]).astype(np.int64)
        inside = (px >= 0) & (px < mask.shape[1]) & (py >= 0) & (py < mask.shape[0])
        support = np.zeros(len(pixels), dtype=bool)
        support[inside] = mask[py[inside], px[inside]] >= .5
        support &= np.isfinite(pixels).all(axis=1)
        rotation, _ = cv2.Rodrigues(rvec)
        center = (-rotation.T @ np.asarray(tvec).reshape(3)).astype(np.float64)
        projected.append(pixels)
        visible.append(support)
        directions.append(center)
    center = object_points[MASK_IDS].mean(axis=0)
    direction = np.asarray(directions) - center[None, :]
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-8)
    reproj = np.asarray(projected)
    grid = reproj / 512. * 2. - 1.
    grid = np.nan_to_num(grid, nan=2., posinf=2., neginf=2.).astype(np.float32)
    return grid, np.asarray(visible, dtype=bool), direction.astype(np.float32)


def main(checkpoint: Path = CHECKPOINT, output: Path = OUT, mesh_dir: Path = MESH_DIR) -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("AST projected-feature transfer requires the configured CUDA environment")
    replay = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text(encoding="utf-8"))["rows"]
    fs_rows = {int(r["subject"]): r for r in json.loads((DATA / "five-view-mesh-predictions.json").read_text(encoding="utf-8"))["rows"]}
    prior = json.loads((DATA / "dense-benchmark" / "two-view-nasal-patch-ast-transfer.json").read_text(encoding="utf-8"))
    prior_rows = {int(r["subject"]): r for r in prior["rows"]}
    manifest = json.loads((DATA / "dense-benchmark" / "uvfacefusion" / "all" / "inputs.json").read_text(encoding="utf-8"))
    hashes = {(int(s), int(v)): h for s, v, h in manifest["input_images"]}
    replay_rows = {int(r["subject"]): r for r in replay if int(r["subject"]) in fs_rows}
    subjects = sorted(set(replay_rows) & set(prior_rows))
    features = extract_features(subjects, device)
    truth_all = np.fromfile(DATA / "ast-face" / "registered.f32", "<f4").reshape(-1, 468, 3)
    faces = canonical_fs()[1]
    model = VertexViewCorrector().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    rows = []
    pnp_rms, pnp_inliers, support_counts = [], [], []
    mesh_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for subject_index, subject in enumerate(subjects):
            item = replay_rows[subject]
            if any(hashes.get((subject, v)) != digest for v, digest in enumerate(item["sha256"])):
                raise ValueError(f"AST subject {subject}: image hash mismatch")
            baseline = np.asarray(fs_rows[subject]["currentFiveViewFusion"], dtype=np.float32).reshape(468, 3)
            landmarks = np.asarray(item["landmarks"], dtype=np.float64).reshape(5, 468, 3)
            cam_path = DATA / "dense-benchmark" / "uvfacefusion" / "all" / "subjects" / str(subject) / "vggt-camera-head.json"
            camera = json.loads(cam_path.read_text(encoding="utf-8"))
            for view, digest in enumerate(item["sha256"]):
                if camera["photo_sha256"][view] != digest:
                    raise ValueError(f"AST subject {subject} view {view}: VGGT camera image hash mismatch")
            masks = [np.load(DATA / "dense-benchmark" / "uvfacefusion" / "all" / "subjects" / str(subject) / "mask" / f"{v}.npy", allow_pickle=False)
                     for v in range(5)]
            grid, visible, direction = view_inputs(baseline, landmarks, camera, masks)
            base_mm = baseline.astype(np.float32) * 10.
            center = base_mm[MASK_IDS].mean(axis=0)
            pos = ((base_mm - center) / SCALE_MM).astype(np.float32)
            image_features = np.asarray(features[subject_index], dtype=np.float32)
            pred_delta = model(torch.from_numpy(image_features[None]).to(device),
                               torch.from_numpy(grid[None]).to(device),
                               torch.from_numpy(visible[None].astype(np.float32)).to(device),
                               torch.from_numpy(direction[None]).to(device),
                               torch.from_numpy(pos[None]).to(device))[0].cpu().numpy() * SCALE_MM
            candidate = (base_mm + pred_delta).astype(np.float64) / 10.
            truth = np.asarray(truth_all[subject], dtype=np.float64)
            candidate_score = score(candidate, truth)
            ratio_prior = float(prior_rows[subject]["UVFaceFusion"]["widthIwdRatio"])
            hybrid = apply_ratio_to_mesh(candidate, ratio_prior)
            hybrid_score = score(hybrid, truth)
            mesh_path = mesh_dir / f"subject-{subject:03d}.ply"
            hybrid_path = mesh_dir / f"subject-{subject:03d}-ratio-hybrid.ply"
            write_ply(mesh_path, TriangleMesh(candidate, faces))
            write_ply(hybrid_path, TriangleMesh(hybrid, faces))
            reproj_errors, inlier_counts = [], []
            for v in range(5):
                k = np.asarray(camera["intrinsics"][v], dtype=np.float64) * (512. / float(camera["image_size"]))
                k[2, 2] = 1.
                obs = landmarks[v, :, :2] * 512.
                ok, rv, tv, inl = cv2.solvePnPRansac(baseline, obs, k, np.zeros(5), flags=cv2.SOLVEPNP_EPNP,
                                                      reprojectionError=8., iterationsCount=500, confidence=.999)
                if not ok or inl is None: continue
                cv2.solvePnPRefineLM(baseline[inl[:,0]], obs[inl[:,0]], k, np.zeros(5), rv, tv)
                px, _ = cv2.projectPoints(baseline[inl[:,0]], rv, tv, k, np.zeros(5))
                reproj_errors.append(float(np.sqrt(np.mean(np.sum((px[:,0]-obs[inl[:,0]])**2,axis=1)))))
                inlier_counts.append(int(len(inl)))
            pnp_rms.extend(reproj_errors); pnp_inliers.extend(inlier_counts); support_counts.extend(visible.sum(axis=1).tolist())
            rows.append({"subject": subject, "inputSha256": item["sha256"],
                         "candidateMesh": str(mesh_path.relative_to(DATA)),
                         "ratioHybridMesh": str(hybrid_path.relative_to(DATA)),
                         "candidateMeasurementsCm": measurements(candidate.reshape(-1)),
                         "candidateRatios": {k: v for k, v in measurements(candidate.reshape(-1)).items() if "OverInnerCanthal" in k},
                         "ratioHybridMeasurementsCm": measurements(hybrid.reshape(-1)),
                         "FaceStudio": prior_rows[subject]["FaceStudio"],
                         "UVFaceFusion": prior_rows[subject]["UVFaceFusion"],
                         "candidate": candidate_score, "ratioHybrid": hybrid_score,
                         "viewSupportCounts": visible.sum(axis=1).astype(int).tolist()})
            if (subject_index + 1) % 16 == 0 or subject_index + 1 == len(subjects):
                print(f"AST transfer inference: {subject_index + 1}/{len(subjects)} subjects", flush=True)
    baselines = ("FaceStudio", "UVFaceFusion")
    metrics = ("whole468MeanErrorMm", "nose12MeanErrorMm", "widthIwdRatioApePercent", "noseLengthMaeMm", "noseHeightMaeMm")
    paired = {model_name: {baseline: {metric: paired_delta(rows, model_name, baseline, metric, 20261280 + i)
                                      for i, metric in enumerate(metrics)} for baseline in baselines}
              for model_name in ("candidate", "ratioHybrid")}
    result = {"dataset": "AST-Face registered neutral meshes; controlled renders; five exact matched views",
              "subjects": len(rows), "trainDataset": "RealDenseFace-Ava256", "checkpoint": str(checkpoint),
              "selectionProtocol": "Frozen area-guard5 checkpoint; no AST labels used for training, selection, or inference. AST has been used in other project experiments and is exploratory cross-dataset evaluation, not an untouched final test.",
              "cameraProtocol": "VGGT camera intrinsics from exact-image-hash-matched UVFaceFusion preprocessing; solvePnP from Face Studio baseline mesh and saved 2D landmarks; no scan used during inference.",
              "pnpRmsPx": {"mean": float(np.mean(pnp_rms)), "median": float(np.median(pnp_rms)), "p90": float(np.quantile(pnp_rms, .9))},
              "pnpInliers": {"mean": float(np.mean(pnp_inliers)), "minimum": int(np.min(pnp_inliers))},
              "visibleVertexSupport": {"meanPerView": float(np.mean(support_counts)), "minimum": int(np.min(support_counts))},
              "summary": {name: summarize(rows, name) for name in (*baselines, "candidate", "ratioHybrid")},
              "paired": paired, "rows": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--mesh-dir", type=Path, default=MESH_DIR)
    args = parser.parse_args()
    main(args.checkpoint, args.output, args.mesh_dir)
