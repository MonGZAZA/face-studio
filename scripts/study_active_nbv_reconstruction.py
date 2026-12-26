"""Calibrated triangulation benchmark for fifth-view capture policies."""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "research-data" / "realdenseface-av256-validation-24" / "input-manifest.json"
DETECTIONS = ROOT / "artifacts" / "paper_studies" / "realdenseface_candidate_landmarks.json"
CACHE = ROOT / "research-data" / "cgf-geometric-cache.npz"
OUT = ROOT / "artifacts" / "paper_studies" / "active_nbv_reconstruction.json"
ANCHORS = np.asarray([129, 358, 133, 362])
TIP = 4
EYE_PLANE = np.asarray([33, 133, 362, 263])
METHODS = ("active_regional_gain", "active_learned_utility", "random", "max_yaw_spread", "oracle_geometry")
sys.path.insert(0, str(ROOT / "research"))
from build_cgf_geometric_cache import RIGID_UPPER_FACE, align_similarity_to_target, compute_view_geometry, landmarks_to_canonical_handed  # noqa: E402
from cgf_net import CounterfactualUtilityEncoder  # noqa: E402
from run_cgf_phase3_external_transfer import build_view_features_from_lm  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def projection(photo: dict) -> np.ndarray:
    k = np.asarray(photo["intrinsics"], dtype=float)
    ext = np.asarray(photo["extrinsics"], dtype=float)
    return k @ ext


def triangulate(lms: list[np.ndarray], photos: list[dict]) -> np.ndarray:
    projections = [projection(p) for p in photos]
    xy = [lm[:, :2] * np.asarray([p["width"], p["height"]]) for lm, p in zip(lms, photos, strict=True)]
    pred = np.empty((468, 3), dtype=float)
    for vertex in range(468):
        rows = []
        for obs, mat in zip(xy, projections, strict=True):
            u, v = obs[vertex]
            rows.extend((u * mat[2] - mat[0], v * mat[2] - mat[1]))
        _, _, vh = np.linalg.svd(np.asarray(rows), full_matrices=False)
        h = vh[-1]
        pred[vertex] = h[:3] / h[3]
    return pred


def similarity(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    a, b = source[ANCHORS], target[ANCHORS]
    ac, bc = a.mean(axis=0), b.mean(axis=0)
    u, s, vt = np.linalg.svd((a-ac).T @ (b-bc))
    fix = np.eye(3)
    fix[2, 2] = np.sign(np.linalg.det(u @ vt))
    rot = u @ fix @ vt
    scale = np.sum(s * np.diag(fix)) / np.sum((a-ac)**2)
    return scale * (source-ac) @ rot + bc


def score(mesh: np.ndarray, target: np.ndarray, reference_ratio: float, labels: np.ndarray) -> dict:
    aligned = similarity(mesh, target)
    err = np.linalg.norm(aligned-target, axis=1)
    nose = labels == 3
    ratio = np.linalg.norm(aligned[129]-aligned[358]) / max(np.linalg.norm(aligned[133]-aligned[362]), 1e-8)
    def tip_projection(value: np.ndarray) -> float:
        eye = value[EYE_PLANE]
        center = eye.mean(axis=0)
        _, _, vt = np.linalg.svd(eye-center)
        normal = vt[-1]
        if np.dot(normal, value[TIP]-center) < 0: normal = -normal
        return float(abs(np.dot(value[TIP]-center, normal))*10)
    return {"wholeFaceRmseMm": float(np.sqrt(np.mean(err**2))*10),
            "noseRmseMm": float(np.sqrt(np.mean(err[nose]**2))*10),
            "tipProjectionErrorMm": abs(tip_projection(aligned)-tip_projection(target)),
            "baryRefMapePercent": float(abs(ratio/reference_ratio-1)*100)}


def angles(photo: dict, center: np.ndarray) -> tuple[float, float, np.ndarray]:
    ext = np.asarray(photo["extrinsics"], dtype=float)
    camera = -ext[:, :3].T @ ext[:, 3]
    direction = center-camera
    direction /= np.linalg.norm(direction)
    return (float(np.degrees(np.arctan2(direction[0], direction[2]))),
            float(np.degrees(np.arctan2(direction[1], np.hypot(direction[0], direction[2])))), direction)


def estimate_face_center(photos: list[dict]) -> np.ndarray:
    """Estimate camera convergence from calibrated optical rays, without scan geometry."""
    precision = np.zeros((3, 3), dtype=float)
    rhs = np.zeros(3, dtype=float)
    for photo in photos:
        ext = np.asarray(photo["extrinsics"], dtype=float)
        rotation, translation = ext[:, :3], ext[:, 3]
        origin = -rotation.T @ translation
        direction = rotation.T @ np.asarray([0., 0., 1.])
        direction /= np.linalg.norm(direction)
        projector = np.eye(3)-np.outer(direction, direction)
        precision += projector
        rhs += projector @ origin
    return np.linalg.solve(precision, rhs)


def view_visibility(yaw: float, pitch: float) -> np.ndarray:
    frontal = max(0.0, np.cos(np.radians(yaw)))
    side = max(0.0, np.sin(np.radians(abs(yaw))))
    return np.asarray([frontal, frontal*(yaw >= 0), frontal*(yaw < 0), max(frontal, .35),
                       side, side, frontal, max(frontal, abs(np.sin(np.radians(pitch))))])


def choose_initial(candidates: list[dict]) -> list[dict]:
    targets = (-18., -6., 6., 18.)
    best = None
    for combo in itertools.combinations(candidates, 4):
        ys = sorted(x["yaw"] for x in combo)
        cost = sum((a-b)**2 for a, b in zip(ys, targets, strict=True))
        if best is None or cost < best[0]:
            best = cost, list(combo)
    if best is None:
        raise ValueError("Need at least four detected candidate cameras")
    return best[1]


def policy_score(candidate: dict, selected: list[dict], tangent_bases: list[np.ndarray], utility: np.ndarray | None = None) -> float:
    rays = [x["ray"] for x in selected]
    candidate_ray = candidate["ray"]
    total = 0.0
    for region, basis in enumerate(tangent_bases):
        precision = np.zeros((2, 2), dtype=float)
        for ray in [*rays, candidate_ray]:
            projector = np.eye(3)-np.outer(ray, ray)
            precision += basis.T @ projector @ basis
        old = np.zeros((2, 2), dtype=float)
        for ray in rays:
            projector = np.eye(3)-np.outer(ray, ray)
            old += basis.T @ projector @ basis
        gain = np.linalg.eigvalsh(precision)[0]-np.linalg.eigvalsh(old)[0]
        prior_coverage = 1-np.prod([1-x["visibility"][region] for x in selected])
        learned_weight = 1.0 if utility is None else float(np.logaddexp(0.0, utility[region]))
        total += max(gain, 0) * candidate["visibility"][region] * (1-prior_coverage) * learned_weight
    return float(total)


def load_utility_encoder() -> CounterfactualUtilityEncoder:
    ckpt = torch.load(ROOT / "artifacts" / "cgf_v3_checkpoints" / "CGF-v3-Full.pt", map_location=DEVICE, weights_only=False)
    encoder = CounterfactualUtilityEncoder(in_features=int(ckpt["in_features"]), n_regions=8, embed_dim=32).to(DEVICE)
    encoder.load_state_dict(ckpt["enc_state"]); encoder.eval()
    return encoder


def learned_candidate_utility(candidate: dict, initial: list[dict], encoder: CounterfactualUtilityEncoder,
                              template: np.ndarray, faces: np.ndarray, region_indices: list[np.ndarray]) -> np.ndarray:
    views = [*initial, candidate]
    view_lm = [(x["lm"], float(x["photo"]["width"]), float(x["photo"]["height"])) for x in views]
    raw = [landmarks_to_canonical_handed(x[0], x[1], x[2]) for x in view_lm]
    anchor_target = raw[0]
    aligned = [align_similarity_to_target(points, anchor_target, RIGID_UPPER_FACE)[0] for points in raw]
    m_ref = np.mean(aligned, axis=0)
    x_views, d_rays, vis, _ = compute_view_geometry(view_lm, m_ref, faces)
    m_loo = np.stack([x_views[[j for j in range(5) if j != i]].mean(axis=0) for i in range(5)])
    features = build_view_features_from_lm(view_lm, x_views, d_rays, m_ref, m_loo, region_indices)
    with torch.inference_mode():
        _, utility = encoder(torch.from_numpy(features[None]).float().to(DEVICE))
    return utility[0, 4].detach().cpu().numpy()


def bootstrap_ci(vals: np.ndarray, rng: np.random.Generator, count: int = 10_000) -> list[float]:
    n = len(vals)
    boot = np.asarray([vals[rng.integers(0, n, n)].mean() for _ in range(count)])
    return [float(x) for x in np.quantile(boot, [.025, .975])]


def paired_delta_ci(values_a: np.ndarray, values_b: np.ndarray, rng: np.random.Generator,
                    count: int = 10_000) -> dict[str, float | list[float]]:
    """Bootstrap subject-paired difference B-A on the same locked cases."""
    delta = values_b - values_a
    n = len(delta)
    boot = np.asarray([delta[rng.integers(0, n, n)].mean() for _ in range(count)])
    return {"meanDelta": float(delta.mean()),
            "bootstrap95Ci": [float(x) for x in np.quantile(boot, [.025, .975])]}


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    det_doc = json.loads(DETECTIONS.read_text(encoding="utf-8"))
    det_rows = {int(x["subject"]): x for x in det_doc["rows"]}
    with np.load(CACHE, allow_pickle=False) as cache:
        cache_rows = {int(s): i for i, s in enumerate(cache["va_b_subject"])}
        labels = cache["region_labels"]
        template = cache["template"]
        faces = cache["triangles"]
        face_normals = np.cross(template[faces[:, 1]]-template[faces[:, 0]], template[faces[:, 2]]-template[faces[:, 0]])
        vertex_normals = np.zeros_like(template)
        for corner in range(3): np.add.at(vertex_normals, faces[:, corner], face_normals)
        vertex_normals /= np.maximum(np.linalg.norm(vertex_normals, axis=1, keepdims=True), 1e-8)
        region_ids = [np.flatnonzero(labels == r) for r in range(8)]

        results = []
        random_rng = np.random.default_rng(20261227)
        utility_encoder = load_utility_encoder()
        for row in manifest["rows"]:
            sid = int(row["subject"])
            if sid not in cache_rows: continue
            face_center = estimate_face_center(row["photos"])
            detections = {int(v["view"]): v["faces"][0]["landmarks"] for v in det_rows[sid]["views"] if v["faces"]}
            candidates = []
            for photo in row["photos"]:
                vi = int(photo["view"])
                if vi not in detections: continue
                yaw, pitch, ray = angles(photo, face_center)
                candidates.append({"view": vi, "photo": photo, "lm": np.asarray(detections[vi], dtype=float).reshape(-1, 3),
                                   "yaw": yaw, "pitch": pitch, "ray": ray, "visibility": view_visibility(yaw, pitch)})
            initial = choose_initial(candidates)
            initial_views = {x["view"] for x in initial}
            remaining = [x for x in candidates if x["view"] not in initial_views]
            cache_i = cache_rows[sid]
            target = cache["va_b_target"][cache_i].astype(float)
            reference_ratio = float(cache["va_b_ref_ratio"][cache_i])
            tangent_bases = []
            for idx in region_ids:
                normal = vertex_normals[idx].mean(axis=0)
                normal /= max(np.linalg.norm(normal), 1e-8)
                _, _, vt = np.linalg.svd(normal.reshape(1, 3), full_matrices=True)
                tangent_bases.append(vt[1:3].T)

            def evaluate(fifth: dict) -> dict:
                chosen = [*initial, fifth]
                mesh = triangulate([x["lm"] for x in chosen], [x["photo"] for x in chosen])
                return score(mesh, target, reference_ratio, labels)

            active = max(remaining, key=lambda x: policy_score(x, initial, tangent_bases))
            utility_by_view = {x["view"]: learned_candidate_utility(x, initial, utility_encoder, template, faces, region_ids)
                               for x in remaining}
            learned = max(remaining, key=lambda x: policy_score(x, initial, tangent_bases, utility_by_view[x["view"]]))
            random_choice = remaining[int(random_rng.integers(len(remaining)))]
            spread = max(remaining, key=lambda x: min(abs(x["yaw"]-y["yaw"]) for y in initial))
            oracle_scores = [(evaluate(x), x) for x in remaining]
            oracle_metric, oracle = min(oracle_scores, key=lambda pair: pair[0]["wholeFaceRmseMm"])
            selected = {"active_regional_gain": (active, evaluate(active)),
                        "active_learned_utility": (learned, evaluate(learned)),
                        "random": (random_choice, evaluate(random_choice)),
                        "max_yaw_spread": (spread, evaluate(spread)),
                        "oracle_geometry": (oracle, oracle_metric)}
            results.append({"subject": sid, "initialViews": [x["view"] for x in initial],
                            "selected": {name: {"view": item[0]["view"], **item[1]} for name, item in selected.items()},
                            "eligibleCandidateCount": len(remaining)})
            print(f"subject {sid}: initial {[x['view'] for x in initial]}, {len(remaining)} candidate fifth views", flush=True)

    metrics = ("wholeFaceRmseMm", "noseRmseMm", "tipProjectionErrorMm", "baryRefMapePercent")
    summary = {}
    rng = np.random.default_rng(20261228)
    for method in METHODS:
        summary[method] = {}
        for metric in metrics:
            values = np.asarray([r["selected"][method][metric] for r in results])
            summary[method][metric] = {"mean": float(values.mean()), "bootstrap95Ci": bootstrap_ci(values, rng)}
    paired_comparisons = {}
    for reference in ("active_regional_gain", "random", "max_yaw_spread", "oracle_geometry"):
        paired_comparisons[f"{reference}_to_active_learned_utility"] = {
            metric: paired_delta_ci(
                np.asarray([r["selected"][reference][metric] for r in results]),
                np.asarray([r["selected"]["active_learned_utility"][metric] for r in results]), rng)
            for metric in metrics
        }
    result = {"dataset": "RealDenseFace-Ava256 locked validation subset with complete candidate detections",
              "subjects": len(results), "subjectIds": [r["subject"] for r in results], "methods": list(METHODS), "protocol": "Estimate the face center as the least-squares intersection of the 24 calibrated camera optical rays. Select four detected views nearest yaw targets -18,-6,6,18 degrees using this estimate. The target-free geometry policy maximizes summed regional increase in minimum tangent-plane ray-precision eigenvalue, weighted by hand-defined regional visibility and missing-region coverage. The learned policy multiplies that same gain by softplus of candidate regional utility from the frozen RealDenseFace-train CGF-v3-Full encoder. For scoring, triangulate 468 MediaPipe normalized x/y landmarks with calibrated camera intrinsics/extrinsics using linear DLT, then align by similarity on four rigid upper-face anchors to the registered 468 target. Random, maximum-yaw-spread, and whole-face-RMSE ground-truth oracle use the same per-subject candidate pool. Policy selection is target-free; metric alignment and the oracle use validation targets.",
              "bootstrapResamples": 10_000, "rows": results, "summary": summary, "pairedComparisonsSecondMinusFirst": paired_comparisons,
              "limitations": ["Triangulation uses detector 2D landmarks and calibrated cameras; it does not run the FaceStudio neural fusion model.", "The learned utility score uses a frozen train-only CGF-v3-Full encoder; the DLT reconstruction remains a geometry proxy.", "The ground-truth oracle is an upper bound selected by scan-aligned whole-face RMSE.", "The 24-camera validation manifest has 13 source identities; subjects 3 and 4 lack cached five-view replay targets/predictions. The source-identity audit confirms no train/validation identity overlap, and the 11 available locked-validation targets are scored."]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} for {len(results)} subjects")


if __name__ == "__main__":
    main()
