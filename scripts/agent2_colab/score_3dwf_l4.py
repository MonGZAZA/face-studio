"""Train transfer comparators and score frozen models on 3DWF using Colab L4."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "scripts"))
DATA = ROOT / "data/external_bench/3dwf"
OUT = ROOT / "artifacts/agent2_colab_explorer/agent2_3dwf_surface_result.json"
PREDICTIONS = ROOT / "artifacts/agent2_colab_explorer/agent2_3dwf_model_predictions.npz"
LANDMARK_INDICES = np.asarray([33, 263, 1, 61, 291], dtype=np.int64)


def detector_pose_compat(points: np.ndarray) -> dict:
    """Match the repository pose proxy while supporting NumPy 2.x."""
    face = points[:468]
    face_x, face_y = face[:, 0], face[:, 1]
    width = max(float(np.ptp(face_x)), 1e-6)
    height = max(float(np.ptp(face_y)), 1e-6)
    left_eye = face[[33, 133]].mean(axis=0)
    right_eye = face[[263, 362]].mean(axis=0)
    left_width = float(np.linalg.norm(face[33, :2]-face[133, :2]))
    right_width = float(np.linalg.norm(face[263, :2]-face[362, :2]))
    eye_sum = max(left_width + right_width, 1e-6)
    nose = face[[1, 4, 6]].mean(axis=0)
    eye_mid = (left_eye + right_eye) / 2.0
    yaw = float(np.clip((right_width-left_width)/eye_sum + (nose[0]-face_x.mean())/width, -1., 1.))
    pitch = float(np.clip((nose[1]-eye_mid[1])/height, -1., 1.))
    return {"yaw": yaw, "pitch": pitch, "distance": 1.0/width}


def align_2d_residual_compat(observed: np.ndarray, mesh: np.ndarray) -> np.ndarray:
    """Target-free similarity residual matching the shared implementation."""
    oc, mc = observed.mean(axis=0), mesh.mean(axis=0)
    o0, m0 = observed-oc, mesh-mc
    u, _, vt = np.linalg.svd(o0.T @ m0)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    scale = float(np.sum(o0 * (m0 @ rotation.T)) / max(float(np.sum(m0*m0)), 1e-8))
    projection = scale * (m0 @ rotation.T) + oc
    face_span = max(float(np.ptp(observed[:, 0])), 1e-6)
    return np.linalg.norm(observed-projection, axis=1) / face_span


def extract_view_region_features_compat(
    points: np.ndarray,
    image_gray: np.ndarray,
    reprojection_error: np.ndarray,
    region_indices: list[np.ndarray],
    region_normals: np.ndarray,
) -> np.ndarray:
    """Repository 18-channel feature definition with NumPy 2.x span calls."""
    face = points[:468]
    camera = detector_pose_compat(face)
    yaw, pitch, distance = camera["yaw"], camera["pitch"], camera["distance"]
    fx, fy = face[:, 0], face[:, 1]
    fw = max(float(np.ptp(fx)), 1e-6)
    fh = max(float(np.ptp(fy)), 1e-6)
    fx_min, fx_max, fx_mean = float(fx.min()), float(fx.max()), float(fx.mean())
    fy_min, fy_max, fy_mean = float(fy.min()), float(fy.max()), float(fy.mean())
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    camera_dir = np.asarray([sy*cp, sp, cy*cp], dtype=np.float64)
    features = np.zeros((len(region_indices), 18), dtype=np.float32)
    height, width = image_gray.shape[:2]
    for region, indices in enumerate(region_indices):
        rp = face[indices]
        x, y, z = rp[:, 0], rp[:, 1], rp[:, 2]
        inside = (x >= fx_min) & (x <= fx_max) & (y >= fy_min) & (y <= fy_max)
        x0 = max(0, int(np.floor(x.min()*width - .03*width)))
        x1 = min(width, int(np.ceil(x.max()*width + .03*width)))
        y0 = max(0, int(np.floor(y.min()*height - .03*height)))
        y1 = min(height, int(np.ceil(y.max()*height + .03*height)))
        sharpness = 0.0
        if x1-x0 >= 6 and y1-y0 >= 6:
            crop = image_gray[y0:y1, x0:x1]
            sharpness = float(np.log1p(max(float(cv2.Laplacian(crop, cv2.CV_64F).var()), 0.0)))
        visibility = float(np.clip(np.dot(region_normals[region], camera_dir), -1.0, 1.0))
        features[region] = [
            np.sin(yaw), np.cos(yaw), np.sin(pitch), np.cos(pitch), np.log(max(distance, 1e-8)),
            float((x.mean()-fx_mean)/fw), float((y.mean()-fy_mean)/fh),
            float(np.ptp(x)/fw), float(np.ptp(y)/fh), float(z.mean()), float(z.std()),
            float(np.ptp(z)), float(np.median(z)), float(inside.mean()),
            float(np.mean(np.abs(x-fx_mean)/fw)), sharpness,
            float(np.mean(reprojection_error[indices])), visibility,
        ]
    return features


def require_l4() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("3DWF model experiment requires the Colab NVIDIA L4")
    name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    if "L4" not in name or vram < 20:
        raise RuntimeError(f"Expected NVIDIA L4 with >=20 GiB, found {name} ({vram:.2f} GiB)")
    torch.cuda.set_per_process_memory_fraction(min(1.0, 2200 * 1024**2 /
                                                    torch.cuda.get_device_properties(0).total_memory))


def parse_pcd(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        header = []
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"PCD header ended unexpectedly: {path}")
            header.append(line.decode("ascii", errors="strict").strip())
            if header[-1].startswith("DATA "):
                break
        if header[-1] != "DATA ascii":
            raise ValueError(f"Only ASCII PCD is supported, got {header[-1]}: {path}")
        expected = int(next(item.split()[1] for item in header if item.startswith("POINTS ")))
        points = np.loadtxt(stream, dtype=np.float32, usecols=(0, 1, 2))
    if points.shape != (expected, 3) or not np.isfinite(points).all():
        raise ValueError(f"Invalid PCD point array: {path} {points.shape} expected {expected}")
    return points


def parse_anchors(path: Path) -> np.ndarray:
    values = np.fromstring(path.read_text(encoding="utf-8").replace(",", " "), sep=" ")
    anchors = values.reshape(5, 3).astype(np.float64)
    if not np.isfinite(anchors).all():
        raise ValueError(f"Invalid 3D landmark values: {path}")
    return anchors


def similarity_align(vertices: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    x, y = source-source_center, target-target_center
    u, singular, vt = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1.0
    rotation = u @ correction @ vt
    scale = float(np.sum(singular * np.diag(correction)) / max(np.sum(x*x), 1e-12))
    return scale * (vertices-source_center) @ rotation + target_center


def summarize_surface(predictions: dict[str, np.ndarray], rows: list[dict], faces: np.ndarray) -> tuple[dict, list]:
    from concurrent.futures import ThreadPoolExecutor

    anchor_pairs = []
    for row in rows:
        targets = []
        for item in row["targets"]:
            cloud = parse_pcd(DATA / item["pcd"])
            anchors = parse_anchors(DATA / item["landmarks3d"])
            if len(cloud) < 100:
                raise ValueError(f"Sparse target cloud: {row['identity']} marker {item['marker']}")
            iod = float(np.linalg.norm(anchors[0] - anchors[1]))
            if iod <= 1e-7:
                raise ValueError(f"Degenerate dataset eye distance for {row['identity']}")
            targets.append((item["marker"], cloud, anchors, iod))
        if len(targets) != 5:
            raise ValueError(f"Expected five matched PCD targets for {row['identity']}")
        anchor_pairs.append(targets)

    # Sample each mesh once per identity/model. The seed is fixed before labels
    # are read by the scoring loop; all models share the same sampling scheme.
    values = {name: [] for name in predictions}
    rows_out = []
    target_records = [(row["identity"], targets) for row, targets in zip(rows, anchor_pairs, strict=True)]
    for index, (identity, targets) in enumerate(target_records):
        subject = {"identity": identity, "models": {}}
        for name, meshes in predictions.items():
            view_results = []
            for target_i, (marker, cloud, anchors, iod) in enumerate(targets):
                aligned = similarity_align(meshes[index], meshes[index, LANDMARK_INDICES], anchors)
                mesh = trimesh.Trimesh(vertices=aligned, faces=faces, process=False)
                surface = mesh.sample(6000, seed=731 + index * 11 + target_i)
                cloud_tree = cKDTree(cloud)
                surface_tree = cKDTree(surface)
                surface_to_cloud = cloud_tree.query(surface, workers=-1)[0]
                cloud_to_surface = surface_tree.query(cloud, workers=-1)[0]
                d_pc = float(surface_to_cloud.mean() / iod * 100.0)
                d_cp = float(cloud_to_surface.mean() / iod * 100.0)
                view_results.append({"marker": marker, "surfaceToPointCloudPercentIod": d_pc,
                                     "pointCloudToSurfacePercentIod": d_cp,
                                     "symmetricChamferPercentIod": 0.5 * (d_pc + d_cp),
                                     "targetPointCount": int(len(cloud)),
                                     "annotatedEyeDistanceNativeUnits": iod})
            score = float(np.mean([entry["symmetricChamferPercentIod"] for entry in view_results]))
            values[name].append(score)
            subject["models"][name] = {"meanSymmetricChamferPercentIod": score,
                                       "perMarker": view_results}
        rows_out.append(subject)

    score_arrays = {name: np.asarray(items, dtype=np.float64) for name, items in values.items()}
    rng = np.random.default_rng(302712)
    draws = rng.integers(0, len(rows), size=(10_000, len(rows)))
    summary = {}
    baseline = score_arrays["B0"]
    for name, scores in score_arrays.items():
        delta = scores-baseline
        summary[name] = {
            "subjects": int(len(scores)),
            "meanSymmetricChamferPercentIod": float(scores.mean()),
            "meanSurfaceToPointCloudPercentIod": float(np.mean([
                subject["models"][name]["perMarker"][k]["surfaceToPointCloudPercentIod"]
                for subject in rows_out for k in range(5)])),
            "meanPointCloudToSurfacePercentIod": float(np.mean([
                subject["models"][name]["perMarker"][k]["pointCloudToSurfacePercentIod"]
                for subject in rows_out for k in range(5)])),
            "pairedDeltaVsB0PercentIod": float(delta.mean()),
            "pairedDeltaVsB0Ci95PercentIod": [float(x) for x in np.quantile(delta[draws].mean(axis=1), [.025, .975])],
            "bootstrapResamples": 10_000,
        }
    return summary, rows_out


def main() -> None:
    require_l4()
    from build_cgf_geometric_cache import (
        KEEP_IDX, compute_disagreement_features, compute_view_geometry, within_subject_normalize,
    )
    from build_counterfactual_8region_dataset import (
        REGION_NAMES, build_8region_partition,
    )
    from build_cgf_geometric_cache import compute_vertex_normals
    from score_rdf_locked_frozen_models import frozen_predictions
    from cgf_net import local_jacobian_topology_guard
    from benchmark_external_sota import BASE_SEED, UVGeoMLPFusion, WoodProb3DMMMV, vggtface_lap_ba_batch

    manifest_path = DATA / "five_view_auxiliary_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("evaluationOnly") is not True or manifest.get("clinicalAnchorsAvailable") is not False:
        raise ValueError("Unexpected 3DWF benchmark protocol flags")
    with np.load(DATA / "five_view_auxiliary_478.npz", allow_pickle=False) as cohort:
        identities = cohort["identity"].astype(str).tolist()
        landmarks = cohort["landmarks"].astype(np.float32)
        image_wh = cohort["image_wh"].astype(np.int32)
    with np.load(ROOT / "artifacts/agent2_colab_explorer/agent2_3dwf_fuseshape_inputs.npz",
                 allow_pickle=False) as fuses:
        b0 = fuses["b0"].astype(np.float32)
        b0_loo = fuses["b0_loo"].astype(np.float32)
        if not np.array_equal(fuses["identity"].astype(str), identities):
            raise ValueError("B0 replay identity order mismatch")
    if landmarks.shape != (92, 5, 478, 3) or b0.shape != (92, 468, 3) or b0_loo.shape != (92, 5, 468, 3):
        raise ValueError("3DWF cohort or production B0 replay shape mismatch")

    geometric = np.load(ROOT / "research-data/cgf-geometric-cache.npz", allow_pickle=False)
    faces = geometric["triangles"].astype(np.int64)
    template = geometric["template"].astype(np.float64)
    labels = geometric["region_labels"].astype(np.int64)
    alpha = torch.as_tensor(geometric["region_alpha"], device="cuda")
    region_indices = [np.flatnonzero(labels == region) for region in range(len(REGION_NAMES))]
    _, _, _, region_normals = build_8region_partition(template)

    X_views, d_rays, visibility, X = [], [], [], []
    for i, identity in enumerate(identities):
        views = [(landmarks[i, v], float(image_wh[i, v, 0]), float(image_wh[i, v, 1])) for v in range(5)]
        xv, rays, vis, _ = compute_view_geometry(views, b0[i], faces)
        X_views.append(xv)
        d_rays.append(rays)
        visibility.append(vis)
        raw = np.zeros((5, len(REGION_NAMES), 18), dtype=np.float32)
        manifest_row = manifest["rows"][i]
        if manifest_row["identity"] != identity or len(manifest_row["views"]) != 5:
            raise ValueError(f"Invalid five-view row: {identity}")
        for view_index, view in enumerate(manifest_row["views"]):
            image_path = DATA / view["rgb"]
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(image_path)
            points = landmarks[i, view_index].astype(np.float64)
            observed = np.column_stack((points[:468, 0], -points[:468, 1]))
            reprojection = align_2d_residual_compat(observed, b0[i, :, :2])
            raw[view_index] = extract_view_region_features_compat(
                points, image, reprojection, region_indices, region_normals)
        disagreement = compute_disagreement_features(xv, rays, b0[i], b0_loo[i], region_indices)
        X.append(within_subject_normalize(np.concatenate((raw[:, :, KEEP_IDX], disagreement), axis=-1)))

    model_inputs = {"X": np.asarray(X, dtype=np.float32), "X_views": np.asarray(X_views, dtype=np.float32),
                    "d_rays": np.asarray(d_rays, dtype=np.float32), "vis": np.asarray(visibility, dtype=np.float32),
                    "m_full": b0, "m_loo": b0_loo}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    models: dict[str, np.ndarray] = {"B0": b0.copy()}
    flip_audit = {}
    face_t = torch.as_tensor(faces, device="cuda")
    adjacency = torch.as_tensor(geometric["adj_1ring"], device="cuda")

    def count_flips(candidate: np.ndarray, reference: np.ndarray) -> int:
        ref = np.cross(reference[faces[:, 1]]-reference[faces[:, 0]],
                       reference[faces[:, 2]]-reference[faces[:, 0]])
        got = np.cross(candidate[faces[:, 1]]-candidate[faces[:, 0]],
                        candidate[faces[:, 2]]-candidate[faces[:, 0]])
        return int(np.count_nonzero(np.einsum("ij,ij->i", ref, got) <= 0))

    def add_guarded(name: str, proposal: np.ndarray) -> None:
        safe = np.asarray(proposal, dtype=np.float32).copy()
        if safe.shape != b0.shape or not np.isfinite(safe).all():
            raise ValueError(f"Invalid prediction array from {name}: {safe.shape}")
        raw_flips = sum(count_flips(safe[i], b0[i]) for i in range(len(identities)))
        fallback_subjects = 0
        for i in range(len(identities)):
            if count_flips(safe[i], b0[i]):
                base_t = torch.as_tensor(b0[i:i+1], device="cuda")
                delta_t = torch.as_tensor(safe[i:i+1]-b0[i:i+1], device="cuda")
                with torch.no_grad():
                    repaired, _, _ = local_jacobian_topology_guard(base_t, delta_t, face_t, adjacency, .10, 12)
                safe[i] = repaired[0].cpu().numpy()
                if count_flips(safe[i], b0[i]):
                    safe[i] = b0[i]
                    fallback_subjects += 1
        retained = sum(count_flips(safe[i], b0[i]) for i in range(len(identities)))
        if retained:
            raise ValueError(f"Nonzero retained topology flips from {name}: {retained}")
        models[name] = safe
        flip_audit[name] = {"rawTriangleFlipsRelativeToB0": raw_flips,
                            "fallbackSubjects": fallback_subjects, "retainedTriangleFlips": retained}

    for version in ("v6", "v8", "v9"):
        checkpoint = ROOT / f"artifacts/cgf_{version}_checkpoints/CGF-{version}-Full.pt"
        if checkpoint.is_file():
            proposal, _, flips, _ = frozen_predictions(version, geometric, model_inputs)
            if int(np.asarray(flips).sum()) != 0:
                raise ValueError(f"Frozen CGF-{version} reported internal topology flips")
            add_guarded(f"CGF-{version}-Full", proposal)
    if not {"CGF-v6-Full", "CGF-v8-Full", "CGF-v9-Full"}.issubset(models):
        raise FileNotFoundError("Expected v6, v8, and v9 Full checkpoints in the L4 payload")

    inputs_t = {key: torch.as_tensor(model_inputs[key], device="cuda")
                for key in ("X", "X_views", "d_rays", "vis", "m_full")}
    with torch.no_grad():
        lapba = vggtface_lap_ba_batch(inputs_t["X_views"], inputs_t["d_rays"], inputs_t["vis"],
                                     inputs_t["m_full"], torch.as_tensor(geometric["L_cot"], device="cuda"),
                                     n_iters=4)
    add_guarded("VGGTFace-LapBA", lapba.cpu().numpy())

    train_cache = np.load(ROOT / "research-data/cgf-geometric-cache.npz", allow_pickle=False)
    train = {key: torch.as_tensor(train_cache[f"tr_b_{key}"], device="cuda")
             for key in ("X", "X_views", "d_rays", "vis", "m_full")}
    target = torch.as_tensor(train_cache["tr_b_target"], device="cuda")
    train_alpha = torch.as_tensor(train_cache["region_alpha"], device="cuda")
    template_normals = torch.as_tensor(compute_vertex_normals(template, faces).astype(np.float32), device="cuda")
    for kind in ("wood", "uv"):
        torch.manual_seed(BASE_SEED)
        np.random.seed(BASE_SEED)
        comparator = (WoodProb3DMMMV(train["X"].shape[-1], n_modes=40) if kind == "wood"
                      else UVGeoMLPFusion(468, 48)).cuda()
        if kind == "wood":
            comparator.fit_pca(train_cache["tr_b_target"])
        optimizer = torch.optim.AdamW(comparator.parameters(), lr=.003, weight_decay=.0001)
        comparator.train()
        for _ in range(90):
            permutation = torch.randperm(len(target), device="cuda")
            for batch in permutation.split(64):
                if kind == "wood":
                    prediction = comparator(train["X"][batch], train["X_views"][batch],
                                            train["d_rays"][batch], train["vis"][batch], train_alpha)[0]
                else:
                    prediction = comparator(train["X_views"][batch], train["d_rays"][batch],
                                            train["vis"][batch], train["m_full"][batch], template_normals)
                loss = (prediction-target[batch]).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(comparator.parameters(), 1.0)
                optimizer.step()
        comparator.eval()
        with torch.no_grad():
            if kind == "wood":
                proposal = comparator(inputs_t["X"], inputs_t["X_views"], inputs_t["d_rays"],
                                      inputs_t["vis"], torch.as_tensor(geometric["region_alpha"], device="cuda"))[0]
                name = "Wood-Prob3DMM-MV"
            else:
                proposal = comparator(inputs_t["X_views"], inputs_t["d_rays"], inputs_t["vis"],
                                      inputs_t["m_full"], template_normals)
                name = "UV-GeoMLP-Fusion"
        add_guarded(name, proposal.cpu().numpy())
        del comparator, optimizer
        torch.cuda.empty_cache()

    score_summary, scored_rows = summarize_surface(models, manifest["rows"], faces)
    triangle_flips = sum(item["retainedTriangleFlips"] for item in flip_audit.values())
    peak = torch.cuda.max_memory_allocated() / 1024**2
    if peak >= 2500 or triangle_flips != 0:
        raise ValueError(f"Resource/topology gate failed: peak={peak:.1f} MiB, flips={triangle_flips}")
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    with PREDICTIONS.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, identity=np.asarray(identities),
                            **{name.replace("-", "_").replace("+", "plus").replace(" ", "_"): mesh
                               for name, mesh in models.items()})
    PREDICTIONS.with_suffix(".partial").replace(PREDICTIONS)
    result = {
        "status": "COMPLETE", "dataset": "3DWF", "subjects": len(identities),
        "viewsPerSubject": 5, "targetPointCloudsPerSubject": 5, "landmarksPerView": 478,
        "models": list(models), "trainingData": "existing RDF-232 training split only for Wood and UV; no 3DWF targets used in training",
        "protocol": "Five uncalibrated RGB views; per-marker registered 2K point clouds; each predicted mesh similarity-aligned using the five source-provided 3D points; symmetric point-cloud-to-sampled-mesh distance normalized by the source eye-point distance.",
        "metric": "symmetricChamferPercentIod; auxiliary point-cloud metric, not an exact point-to-triangle metric",
        "clinicalAnchorsAvailable": False, "registered5023VertexTopologyAvailable": False,
        "triangleFlips": triangle_flips, "flipAudit": flip_audit,
        "peakCudaAllocatedMiB": peak, "gpu": torch.cuda.get_device_name(0),
        "bootstrapResamples": 10_000, "summary": score_summary, "rows": scored_rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("status", "subjects", "models", "triangleFlips",
                                                       "peakCudaAllocatedMiB", "summary")}, indent=2), flush=True)
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
