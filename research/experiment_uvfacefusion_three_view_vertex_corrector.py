"""Train-select a per-vertex correction from three-view UVFaceFusion cues.

The official UVFaceFusion source has no released training code. This research
adapter samples its canonical per-view UV geometry at Face Studio's 468
template vertices, aligns each view with seven non-nasal anchors, and learns a
small ridge corrector from RealDenseFace training scans. Validation subjects
are scored once after nested subject-held-out model selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
sys.path.insert(0, str(ROOT / "research"))
from benchmark_uv_surface_projection import canonical_fs, project_template
from dense_ply_io import read_ply
from score_3dmdlab_surface import transform_mesh
from score_realdenseface_anchor_corrected_shape import corrected_target
from score_realdenseface_dense_uv_correction import measurements
from score_realdenseface_dense_surface_shape_cues import dense_shape
from score_realdenseface_shape_correction_surface import similarity_transform

TARGETS = DATA / "realdenseface-shape-correction-targets.json"
CACHE = DATA / "uvfacefusion-sparse-inputs"
OUT = DATA / "uvfacefusion-three-view-vertex-corrector.json"
UV_ASSETS = DATA / "UVFaceFusion" / "assets"
UV_TRAIN_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-train-all" / "subjects"
UV_VAL_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-validation-all" / "subjects"
STABLE = np.asarray([33, 133, 263, 362, 61, 291, 152], dtype=np.int64)
ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=np.int64)
MOUTH = np.asarray([61, 291], dtype=np.int64)
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
VIEWS = (0, 2, 4)


def fold(subject: int, count: int, namespace: str) -> int:
    return int(hashlib.sha256(f"{namespace}:{subject}".encode()).hexdigest()[:12], 16) % count


def sample_uv(points: np.ndarray, masks: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly sample masked UV point maps and return fractional support."""
    size = points.shape[1]
    xy = np.clip(uv, 0.0, 1.0) * (size - 1)
    x0 = np.floor(xy[:, 0]).astype(np.int64)
    y0 = np.floor(xy[:, 1]).astype(np.int64)
    x1 = np.minimum(x0 + 1, size - 1)
    y1 = np.minimum(y0 + 1, size - 1)
    wx = xy[:, 0] - x0
    wy = xy[:, 1] - y0
    weights = np.column_stack(((1-wx)*(1-wy), (1-wx)*wy, wx*(1-wy), wx*wy))
    xs = np.column_stack((x0, x0, x1, x1))
    ys = np.column_stack((y0, y1, y0, y1))
    proposals, support = [], []
    for point_map, valid_map in zip(points, masks, strict=True):
        vals = point_map[ys, xs].astype(np.float64)
        valid = valid_map[ys, xs].astype(np.float64)
        w = weights * valid
        total = w.sum(axis=1)
        value = np.einsum("ij,ijk->ik", w, vals) / np.maximum(total[:, None], 1e-8)
        proposals.append(value)
        support.append(total)
    return np.asarray(proposals), np.asarray(support)


def load_cues(row: dict, face_ids: np.ndarray, bary: np.ndarray,
              uv_faces: np.ndarray, uv_coords: np.ndarray, split: str = "train",
              precision: str = "bf16") -> tuple[np.ndarray, np.ndarray]:
    sid = int(row["subject"])
    split_dir = split
    if VIEWS != (0, 2, 4):
        split_dir += "-views-" + "-".join(map(str, VIEWS))
    if precision != "bf16":
        split_dir += f"-{precision}"
    path = CACHE / split_dir / str(sid) / "input-uv.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as z:
        maps = z["point_maps"].astype(np.float32)
        masks = z["valid_masks"]
        source_views = tuple(map(int, z["source_view_indices"]))
    if source_views != VIEWS or maps.shape != (len(VIEWS), 512, 512, 3):
        raise ValueError(f"Subject {sid}: unexpected sparse-view cache metadata or shape")
    vertex_uv = np.einsum("ij,ijk->ik", bary, uv_coords[uv_faces[face_ids]])
    proposal, support = sample_uv(maps, masks, vertex_uv)
    source = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
    for view in range(len(VIEWS)):
        ok = (support[view] >= 0.5)
        anchors = STABLE[ok[STABLE]]
        if len(anchors) < 3:
            # A broader set of high-confidence, non-nasal samples can rescue
            # partial view support while excluding the targets being corrected.
            allowed = np.setdiff1d(np.flatnonzero(ok), NOSE, assume_unique=False)
            anchors = allowed
        if len(anchors) < 3:
            support[view] = 0.0
            proposal[view] = source
            continue
        proposal[view] = transform_mesh(proposal[view], proposal[view, anchors], source[anchors])
    support = np.clip(support, 0.0, 1.0)
    return proposal, support


def make_features(source: np.ndarray, proposal: np.ndarray, support: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    center = (source[133] + source[362]) / 2
    iod = max(float(np.linalg.norm(source[133] - source[362])), 1e-8)
    base = (source - center) / iod
    residual = (proposal - source[None]) / iod
    valid = (support >= 0.5).astype(np.float64)
    residual = np.where(valid[..., None] > 0, residual, 0.0)
    n_views = proposal.shape[0]
    features = np.concatenate((np.broadcast_to(base, (n_views, 468, 3)).transpose(1, 0, 2).reshape(468, n_views * 3),
                               residual.transpose(1, 0, 2).reshape(468, n_views * 3),
                               valid.T), axis=1)
    return features, base, iod


def fit(x: np.ndarray, y: np.ndarray, alpha: float) -> dict:
    # x: subjects x vertices x features; y: subjects x vertices x 3
    xm = x.mean(axis=0)
    xs = np.maximum(x.std(axis=0), 1e-6)
    ym = y.mean(axis=0)
    z = (x - xm) / xs
    gram = np.einsum("nvd,nve->vde", z, z, optimize=True)
    rhs = np.einsum("nvd,nvc->vdc", z, y - ym, optimize=True)
    eye = np.eye(x.shape[-1], dtype=np.float64)[None]
    coef = np.linalg.solve(gram + alpha * eye, rhs)
    return {"xMean": xm, "xScale": xs, "yMean": ym, "coef": coef, "alpha": alpha}


def predict(model: dict, x: np.ndarray) -> np.ndarray:
    z = (x - model["xMean"]) / model["xScale"]
    return model["yMean"] + np.einsum("nvd,vdc->nvc", z, model["coef"], optimize=True)


def alar_ratio(mesh: np.ndarray) -> float:
    width = float(np.linalg.norm(mesh[129] - mesh[358]))
    iod = float(np.linalg.norm(mesh[133] - mesh[362]))
    return width / max(iod, 1e-8)


def local_alar_ratio_warp(mesh: np.ndarray, target_ratio: float,
                          beta: float, sigma_iod: float) -> np.ndarray:
    """Smoothly adjust the two alar endpoints toward an input ratio estimate."""
    result = np.asarray(mesh, dtype=np.float64).copy()
    right, left = result[129], result[358]
    width = float(np.linalg.norm(right - left))
    iod = max(float(np.linalg.norm(result[133] - result[362])), 1e-8)
    if width < 1e-8 or beta <= 0:
        return result
    direction = (right - left) / width
    displacement = .5 * beta * (target_ratio * iod - width)
    denom = max(1.0 - np.exp(-.5 * (width / (sigma_iod * iod)) ** 2), 1e-8)
    d_right = np.linalg.norm(result - right, axis=1) / (sigma_iod * iod)
    d_left = np.linalg.norm(result - left, axis=1) / (sigma_iod * iod)
    field = (np.exp(-.5 * d_right ** 2) - np.exp(-.5 * d_left ** 2)) / denom
    result += displacement * field[:, None] * direction[None]
    return result


def aligned_for_score(meshes: np.ndarray, source: np.ndarray, target: np.ndarray,
                      rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Apply the benchmark's scan-anchor similarity alignment per prediction."""
    aligned_mesh, aligned_target = [], []
    for mesh, base, truth, row in zip(meshes, source, target, rows, strict=True):
        anchors_world = np.asarray(row["referencePointsWorld"], dtype=np.float64)
        rotation, scale, translation = similarity_transform(base[ANCHORS] * 10.0, anchors_world)
        truth_world_cm = (10.0 * truth @ rotation * scale + translation) / 10.0
        method_rotation, method_scale, method_translation = similarity_transform(mesh[ANCHORS] * 10.0,
                                                                                  anchors_world)
        mesh_world_cm = (10.0 * mesh @ method_rotation * method_scale + method_translation) / 10.0
        aligned_mesh.append(mesh_world_cm)
        aligned_target.append(truth_world_cm)
    return np.asarray(aligned_mesh), np.asarray(aligned_target)


def score(source: np.ndarray, candidate: np.ndarray, target: np.ndarray,
          rows: list[dict]) -> dict:
    source_eval, target_eval = aligned_for_score(source, source, target, rows)
    candidate_eval, _ = aligned_for_score(candidate, source, target, rows)
    source, candidate, target = source_eval, candidate_eval, target_eval
    whole0 = np.linalg.norm(source - target, axis=2).mean(axis=1) * 10
    whole1 = np.linalg.norm(candidate - target, axis=2).mean(axis=1) * 10
    nose0 = np.linalg.norm(source[:, NOSE] - target[:, NOSE], axis=2).mean(axis=1) * 10
    nose1 = np.linalg.norm(candidate[:, NOSE] - target[:, NOSE], axis=2).mean(axis=1) * 10
    ratio = lambda p: np.linalg.norm(p[:, 129] - p[:, 358], axis=1) / np.maximum(
        np.linalg.norm(p[:, 133] - p[:, 362], axis=1), 1e-8)
    true_ratio = ratio(target)
    ratio0, ratio1 = ratio(source), ratio(candidate)
    dims = ("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm")
    dim0, dim1 = {}, {}
    for name in dims:
        b = [abs(measurements(p.reshape(-1))[name] - measurements(t.reshape(-1))[name]) * 10
             for p, t in zip(source, target, strict=True)]
        c = [abs(measurements(p.reshape(-1))[name] - measurements(t.reshape(-1))[name]) * 10
             for p, t in zip(candidate, target, strict=True)]
        dim0[name], dim1[name] = float(np.mean(b)), float(np.mean(c))
    return {
        "subjects": len(source),
        "whole468MaeMm": {"baseline": float(whole0.mean()), "candidate": float(whole1.mean()),
                          "pairedDeltaCandidateMinusBaseline": float((whole1-whole0).mean())},
        "nose12MaeMm": {"baseline": float(nose0.mean()), "candidate": float(nose1.mean()),
                        "pairedDeltaCandidateMinusBaseline": float((nose1-nose0).mean())},
        "ratioMapePercent": {"baseline": float(np.mean(np.abs(ratio0/true_ratio-1))*100),
                             "candidate": float(np.mean(np.abs(ratio1/true_ratio-1))*100)},
        "nasalDimensionMaeMm": {"baseline": dim0, "candidate": dim1},
    }


def joint_objective(source: np.ndarray, candidate: np.ndarray, target: np.ndarray,
                    rows: list[dict]) -> float:
    candidate_eval, target_eval = aligned_for_score(candidate, source, target, rows)
    source_eval, _ = aligned_for_score(source, source, target, rows)
    whole = np.linalg.norm(candidate_eval - target_eval, axis=2).mean(axis=1)
    whole_base = np.linalg.norm(source_eval - target_eval, axis=2).mean(axis=1)
    nose = np.linalg.norm(candidate_eval[:, NOSE] - target_eval[:, NOSE], axis=2).mean(axis=1)
    nose_base = np.linalg.norm(source_eval[:, NOSE] - target_eval[:, NOSE], axis=2).mean(axis=1)
    ratio = lambda p: np.linalg.norm(p[:, 129] - p[:, 358], axis=1) / np.maximum(
        np.linalg.norm(p[:, 133] - p[:, 362], axis=1), 1e-8)
    reference_ratio = np.asarray([float(r["referenceRatio"]) for r in rows])
    ratio_error = np.abs(ratio(candidate_eval) / reference_ratio - 1)
    ratio_base = np.abs(ratio(source_eval) / reference_ratio - 1)
    return float(np.mean([np.mean(whole / np.maximum(whole_base, 1e-8)),
                          np.mean(nose / np.maximum(nose_base, 1e-8)),
                          np.mean(ratio_error / np.maximum(ratio_base, 1e-8))]))


def shape_region_objective(source: np.ndarray, candidate: np.ndarray, target: np.ndarray,
                           rows: list[dict]) -> float:
    """Equal-normalized whole, nasal and mouth geometry objective; no ratio term."""
    candidate_eval, target_eval = aligned_for_score(candidate, source, target, rows)
    source_eval, _ = aligned_for_score(source, source, target, rows)
    regions = (None, NOSE, MOUTH)
    relative_errors = []
    for vertices in regions:
        if vertices is None:
            base_delta = source_eval - target_eval
            candidate_delta = candidate_eval - target_eval
        else:
            base_delta = source_eval[:, vertices] - target_eval[:, vertices]
            candidate_delta = candidate_eval[:, vertices] - target_eval[:, vertices]
        baseline = np.linalg.norm(base_delta, axis=2).mean(axis=1)
        proposed = np.linalg.norm(candidate_delta, axis=2).mean(axis=1)
        relative_errors.append(np.mean(proposed / np.maximum(baseline, 1e-8)))
    return float(np.mean(relative_errors))


def paired_uncertainty(reference: np.ndarray, candidate: np.ndarray, source: np.ndarray,
                       target: np.ndarray, rows: list[dict], seed: int) -> dict:
    reference, target = aligned_for_score(reference, source, target, rows)
    candidate, _ = aligned_for_score(candidate, source, target, rows)
    ref_whole = np.linalg.norm(reference - target, axis=2).mean(axis=1) * 10
    can_whole = np.linalg.norm(candidate - target, axis=2).mean(axis=1) * 10
    ref_nose = np.linalg.norm(reference[:, NOSE] - target[:, NOSE], axis=2).mean(axis=1) * 10
    can_nose = np.linalg.norm(candidate[:, NOSE] - target[:, NOSE], axis=2).mean(axis=1) * 10
    ratio = lambda p: np.linalg.norm(p[:, 129] - p[:, 358], axis=1) / np.maximum(
        np.linalg.norm(p[:, 133] - p[:, 362], axis=1), 1e-8)
    true_ratio = ratio(target)
    ref_ratio = np.abs(ratio(reference) / true_ratio - 1) * 100
    can_ratio = np.abs(ratio(candidate) / true_ratio - 1) * 100
    rng = np.random.default_rng(seed)
    fields = {"whole468MaeMm": can_whole-ref_whole,
              "nose12MaeMm": can_nose-ref_nose,
              "ratioApePp": can_ratio-ref_ratio}
    out = {}
    for name, delta in fields.items():
        draws = delta[rng.integers(0, len(delta), size=(20_000, len(delta)))].mean(axis=1)
        out[name] = {"meanDelta": float(delta.mean()),
                     "subjectBootstrap95": [float(q) for q in np.quantile(draws, [.025, .975])],
                     "subjectsImproved": int(np.sum(delta < 0))}
    return out


def topology_safe_scale(source: np.ndarray, candidate: np.ndarray,
                        faces: np.ndarray) -> tuple[float, dict]:
    """Largest tested correction scale retaining orientation and bounded area."""
    base_tri = source[faces]
    base_n = np.cross(base_tri[:, 1] - base_tri[:, 0], base_tri[:, 2] - base_tri[:, 0])
    base_area = np.linalg.norm(base_n, axis=1)
    active = base_area > 1e-12

    def valid(scale: float) -> bool:
        tri = (source + scale * (candidate - source))[faces]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(n, axis=1)
        dot = np.einsum("ij,ij->i", base_n, n)
        ratio = area / np.maximum(base_area, 1e-12)
        return bool(np.all(dot[active] > 0) and np.all((ratio[active] >= .05) & (ratio[active] <= 20)))

    scales = np.linspace(1.0, 0.0, 101)
    good = next((float(s) for s in scales if valid(float(s))), 0.0)
    above = min(1.0, good + 0.01)
    if good < 1.0 and not valid(above):
        lo, hi = good, above
        for _ in range(16):
            mid = (lo + hi) / 2
            if valid(mid):
                lo = mid
            else:
                hi = mid
        good = lo * .999
    guarded = source + good * (candidate - source)
    tri = guarded[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1)
    dot = np.einsum("ij,ij->i", base_n, n)
    ratio = area / np.maximum(base_area, 1e-12)
    return good, {"orientationReversals": int(np.sum((dot <= 0) & active)),
                  "degenerateTriangles": int(np.sum(area < 1e-10)),
                  "extremeAreaRatios": int(np.sum(active & ((ratio < .05) | (ratio > 20)))),
                  "areaRatioP01": float(np.quantile(ratio[active], .01)),
                  "areaRatioP99": float(np.quantile(ratio[active], .99))}


def smooth_displacement(delta: np.ndarray, faces: np.ndarray,
                        strength: float, steps: int) -> np.ndarray:
    """Diffuse vertex displacement over one-ring mesh neighbors."""
    if strength <= 0 or steps <= 0:
        return np.asarray(delta, dtype=np.float64).copy()
    neighbors = [[] for _ in range(len(delta))]
    for a, b, c in faces:
        neighbors[a].extend((b, c)); neighbors[b].extend((a, c)); neighbors[c].extend((a, b))
    counts = np.asarray([len(set(items)) for items in neighbors], dtype=np.float64)
    unique = [np.asarray(sorted(set(items)), dtype=np.int64) for items in neighbors]
    result = np.asarray(delta, dtype=np.float64).copy()
    for _ in range(steps):
        average = np.asarray([result[items].mean(axis=0) if len(items) else result[i]
                              for i, items in enumerate(unique)])
        result = (1. - strength) * result + strength * average
    return result


def main() -> None:
    global VIEWS, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=int, nargs="+", default=[0, 2, 4])
    parser.add_argument("--alpha-objective", choices=("whole", "joint", "shape-regions"), default="whole",
                        help="Select by whole-face, whole/nose/ratio, or whole/nose/mouth geometry.")
    args = parser.parse_args()
    VIEWS = tuple(args.views)
    if len(VIEWS) < 2 or len(set(VIEWS)) != len(VIEWS):
        raise ValueError("Use at least two distinct view indices")
    if VIEWS != (0, 2, 4):
        OUT = DATA / ("uvfacefusion-" + str(len(VIEWS)) + "-view-vertex-corrector-" +
                      "-".join(map(str, VIEWS)) + ".json")
    if args.alpha_objective == "joint":
        OUT = OUT.with_name(OUT.stem + "-joint-alpha" + OUT.suffix)
    elif args.alpha_objective == "shape-regions":
        OUT = OUT.with_name(OUT.stem + "-shape-regions-alpha" + OUT.suffix)
    data = json.loads(TARGETS.read_text(encoding="utf-8"))
    train_rows = data["datasets"]["train"]["rows"]
    val_rows = data["datasets"]["validation"]["rows"]
    uv_template, uv_faces = read_ply(UV_ASSETS / "canonical_mesh_flame.ply")
    uv_coords = np.load(UV_ASSETS / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    fs_template, fs_faces = canonical_fs()
    face_ids, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    if np.max(mapping_distance) > 0.15:
        raise ValueError(f"Large canonical mapping distance: {np.max(mapping_distance)}")

    def build(rows: list[dict], split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        feats, baselines, targets, iods, supports = [], [], [], [], []
        for n, row in enumerate(rows):
            source = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
            target = corrected_target(row).reshape(468, 3)
            proposal, support = load_cues(row, face_ids, bary, uv_faces, uv_coords, split=split)
            x, base_norm, iod = make_features(source, proposal, support)
            residual = (target - source) / iod
            feats.append(x); baselines.append(source); targets.append(target); iods.append(iod); supports.append(support)
            if n == 0 or (n + 1) % 50 == 0:
                print(f"Prepared {n+1}/{len(rows)} subjects", flush=True)
        return np.asarray(feats), np.asarray(baselines), np.asarray(targets), np.asarray(iods), np.asarray(supports)

    x, source, target, iod, support = build(train_rows, "train")
    subjects = np.asarray([int(r["subject"]) for r in train_rows])
    oof = np.zeros_like(target)
    fold_choices = []
    # Training-only nested CV: alpha is selected on four inner identity folds.
    for outer in range(5):
        tr = np.flatnonzero(np.asarray([fold(int(s), 5, "uv3-outer-v1") for s in subjects]) != outer)
        te = np.flatnonzero(np.asarray([fold(int(s), 5, "uv3-outer-v1") for s in subjects]) == outer)
        inner_id = np.asarray([fold(int(subjects[i]), 4, f"uv3-inner-{outer}") for i in tr])
        choices = []
        for alpha in ALPHAS:
            errors, joint_errors, shape_errors = [], [], []
            for inner in range(4):
                fit_idx, hold_idx = tr[inner_id != inner], tr[inner_id == inner]
                model = fit(x[fit_idx], (target[fit_idx] - source[fit_idx]) / iod[fit_idx, None, None], alpha)
                pred = source[hold_idx] + predict(model, x[hold_idx]) * iod[hold_idx, None, None]
                errors.extend(np.linalg.norm(pred - target[hold_idx], axis=2).mean(axis=1) * 10)
                hold_rows = [train_rows[i] for i in hold_idx]
                guarded = []
                for local, global_idx in enumerate(hold_idx):
                    scale, _ = topology_safe_scale(source[global_idx], pred[local], fs_faces)
                    guarded.append(source[global_idx] + scale * (pred[local] - source[global_idx]))
                joint_errors.append(joint_objective(source[hold_idx], np.asarray(guarded),
                                                    target[hold_idx], hold_rows))
                shape_errors.append(shape_region_objective(source[hold_idx], np.asarray(guarded),
                                                           target[hold_idx], hold_rows))
            choices.append((float(np.mean(errors)), float(np.mean(joint_errors)),
                            float(np.mean(shape_errors)), alpha))
        objective_index = {"whole": 0, "joint": 1, "shape-regions": 2}[args.alpha_objective]
        selected = min(choices, key=lambda row: row[objective_index])
        cv_error, cv_joint_error, cv_shape_error, alpha = selected
        model = fit(x[tr], (target[tr] - source[tr]) / iod[tr, None, None], alpha)
        pred = source[te] + predict(model, x[te]) * iod[te, None, None]
        oof[te] = pred
        fold_choices.append({"outerFold": outer, "alpha": alpha, "innerMeanWholeMaeMm": cv_error,
                             "innerMeanJointNormalizedObjective": cv_joint_error,
                             "innerMeanShapeRegionNormalizedObjective": cv_shape_error,
                             "heldOutSubjects": len(te)})
        print(f"Outer fold {outer+1}/5: alpha={alpha:g}, held-out n={len(te)}", flush=True)
    train_oof_score = score(source, oof, target, train_rows)
    train_guard = [topology_safe_scale(source[i], oof[i], fs_faces) for i in range(len(source))]
    guarded_oof = source + np.asarray([g[0] for g in train_guard])[:, None, None] * (oof - source)
    train_guard_score = score(source, guarded_oof, target, train_rows)
    # Cross-fitted per-vertex scalar calibration limits over-correction while
    # preserving the learned direction. Every training prediction is from a
    # model that excluded that subject.
    predicted_delta = guarded_oof - source
    target_delta = target - source
    gain_num = np.sum(predicted_delta * target_delta, axis=(0, 2))
    gain_den = np.sum(predicted_delta * predicted_delta, axis=(0, 2))
    vertex_gain = np.clip(gain_num / np.maximum(gain_den, 1e-12), 0.0, 1.0)
    gained_oof = source + predicted_delta * vertex_gain[None, :, None]
    train_gain_score = score(source, gained_oof, target, train_rows)
    smoothing_rows = []
    smoothing_options = [(0.0, 0), (0.15, 1), (0.3, 1), (0.5, 1),
                         (0.15, 3), (0.3, 3), (0.5, 3)]
    for strength, steps in smoothing_options:
        if steps == 0:
            proposal = gained_oof
        else:
            proposal = source + np.asarray([smooth_displacement(gained_oof[i] - source[i], fs_faces,
                                                                 strength, steps)
                                            for i in range(len(source))])
        guards = [topology_safe_scale(source[i], proposal[i], fs_faces) for i in range(len(source))]
        safe = source + np.asarray([g[0] for g in guards])[:, None, None] * (proposal - source)
        smoothing_rows.append({"strength": strength, "steps": steps,
                               "jointNormalizedObjective": joint_objective(source, safe, target, train_rows),
                               "topologyGuardedScore": score(source, safe, target, train_rows),
                               "medianTopologyScale": float(np.median([g[0] for g in guards])),
                               "zeroFlipSubjects": int(sum(g[1]["orientationReversals"] == 0 for g in guards))})
    selected_smoothing = min(smoothing_rows, key=lambda row: row["jointNormalizedObjective"])
    smooth_strength, smooth_steps = float(selected_smoothing["strength"]), int(selected_smoothing["steps"])
    smoothed_oof = source + np.asarray([smooth_displacement(gained_oof[i] - source[i], fs_faces,
                                                            smooth_strength, smooth_steps)
                                       for i in range(len(source))])
    uvfacefusion5_train = np.asarray([dense_shape(int(row["subject"]), UV_TRAIN_ROOT, face_ids, bary,
                                                   source[i], uv_faces)
                                      for i, row in enumerate(train_rows)])
    blend_rows = []
    for alpha in np.linspace(0.0, 1.0, 11):
        mixed = oof + float(alpha) * (uvfacefusion5_train - oof)
        guards = [topology_safe_scale(source[i], mixed[i], fs_faces) for i in range(len(source))]
        safe = source + np.asarray([g[0] for g in guards])[:, None, None] * (mixed - source)
        blend_rows.append({"uvfacefusionWeight": float(alpha),
                           "jointNormalizedObjective": joint_objective(source, safe, target, train_rows),
                           "topologyGuardedScore": score(source, safe, target, train_rows),
                           "medianTopologyScale": float(np.median([g[0] for g in guards])),
                           "zeroFlipSubjects": int(sum(g[1]["orientationReversals"] == 0 for g in guards)),
                           "zeroExtremeAreaSubjects": int(sum(g[1]["extremeAreaRatios"] == 0 for g in guards))})
    selected_blend = min(blend_rows, key=lambda row: row["jointNormalizedObjective"])
    blend_alpha = float(selected_blend["uvfacefusionWeight"])
    ratio_warp_rows = []
    uv5_ratio_train = np.asarray([alar_ratio(mesh) for mesh in uvfacefusion5_train])
    for beta in (.25, .5, .75, 1.0):
        for sigma in (.03, .05, .08, .12, .18):
            warped = np.asarray([local_alar_ratio_warp(smoothed_oof[i], uv5_ratio_train[i], beta, sigma)
                                 for i in range(len(source))])
            guards = [topology_safe_scale(source[i], warped[i], fs_faces) for i in range(len(source))]
            safe = source + np.asarray([g[0] for g in guards])[:, None, None] * (warped - source)
            ratio_warp_rows.append({"beta": beta, "sigmaIod": sigma,
                                    "jointNormalizedObjective": joint_objective(source, safe, target, train_rows),
                                    "topologyGuardedScore": score(source, safe, target, train_rows),
                                    "medianTopologyScale": float(np.median([g[0] for g in guards])),
                                    "zeroFlipSubjects": int(sum(g[1]["orientationReversals"] == 0 for g in guards)),
                                    "zeroExtremeAreaSubjects": int(sum(g[1]["extremeAreaRatios"] == 0 for g in guards))})
    selected_ratio_warp = min(ratio_warp_rows, key=lambda row: row["jointNormalizedObjective"])
    warp_beta = float(selected_ratio_warp["beta"])
    warp_sigma = float(selected_ratio_warp["sigmaIod"])

    xv, sourcev, targetv, iodv, supportv = build(val_rows, "validation")
    selected_alpha = float(np.median([r["alpha"] for r in fold_choices]))
    final = fit(x, (target - source) / iod[:, None, None], selected_alpha)
    raw_predv = sourcev + predict(final, xv) * iodv[:, None, None]
    predv = sourcev + (raw_predv - sourcev) * vertex_gain[None, :, None]
    validation_gain_only_score = score(sourcev, predv, targetv, val_rows)
    predv = sourcev + np.asarray([smooth_displacement(predv[i] - sourcev[i], fs_faces,
                                                       smooth_strength, smooth_steps)
                                 for i in range(len(sourcev))])
    validation_score = score(sourcev, predv, targetv, val_rows)
    val_guard = [topology_safe_scale(sourcev[i], predv[i], fs_faces) for i in range(len(sourcev))]
    guarded_predv = sourcev + np.asarray([g[0] for g in val_guard])[:, None, None] * (predv - sourcev)
    validation_guard_score = score(sourcev, guarded_predv, targetv, val_rows)
    uvfacefusion5 = np.asarray([dense_shape(int(row["subject"]), UV_VAL_ROOT, face_ids, bary,
                                             sourcev[i], uv_faces)
                                for i, row in enumerate(val_rows)])
    validation_uv5_score = score(sourcev, uvfacefusion5, targetv, val_rows)
    blended_raw = predv + blend_alpha * (uvfacefusion5 - predv)
    blend_guard = [topology_safe_scale(sourcev[i], blended_raw[i], fs_faces) for i in range(len(sourcev))]
    blended_safe = sourcev + np.asarray([g[0] for g in blend_guard])[:, None, None] * (blended_raw - sourcev)
    validation_blend_score = score(sourcev, blended_safe, targetv, val_rows)
    uv5_ratio_validation = np.asarray([alar_ratio(mesh) for mesh in uvfacefusion5])
    ratio_warped = np.asarray([local_alar_ratio_warp(guarded_predv[i], uv5_ratio_validation[i],
                                                     warp_beta, warp_sigma)
                               for i in range(len(sourcev))])
    ratio_warp_guard = [topology_safe_scale(sourcev[i], ratio_warped[i], fs_faces)
                        for i in range(len(sourcev))]
    ratio_warp_safe = sourcev + np.asarray([g[0] for g in ratio_warp_guard])[:, None, None] * (ratio_warped - sourcev)
    validation_ratio_warp_score = score(sourcev, ratio_warp_safe, targetv, val_rows)
    # Face Studio topology checks for the frozen validation candidate.
    baseline_tri = sourcev[:, fs_faces]
    candidate_tri = predv[:, fs_faces]
    base_normal = np.cross(baseline_tri[:, :, 1] - baseline_tri[:, :, 0], baseline_tri[:, :, 2] - baseline_tri[:, :, 0])
    cand_normal = np.cross(candidate_tri[:, :, 1] - candidate_tri[:, :, 0], candidate_tri[:, :, 2] - candidate_tri[:, :, 0])
    flips = (np.einsum("nfi,nfi->nf", base_normal, cand_normal) < 0).sum(axis=1)
    degenerate = (np.linalg.norm(cand_normal, axis=2) < 1e-10).sum(axis=1)
    report = {
        "method": "UVFaceFusion per-view UV geometry sampled at Face Studio 468 template vertices, aligned with seven non-nasal anchors, per-vertex ridge residual correction, cross-fitted per-vertex scalar gain calibration, training-selected local alar-width warp toward five-view UVFaceFusion ratio, and input-only topology line search",
        "views": list(VIEWS),
        "precision": "VGGT aggregator weights cast to bfloat16 for 8GB GPU fit; camera/depth heads remain float32; outputs cast to float32",
        "trainingSubjects": len(train_rows), "validationSubjects": len(val_rows),
        "selection": {"protocol": "nested five-fold subject-held-out outer CV and four-fold inner alpha selection; validation identities not used for selection",
                      "alphaObjective": args.alpha_objective,
                      "alphas": list(ALPHAS), "outerFoldChoices": fold_choices,
                      "selectedAlphaMedian": selected_alpha, "trainOuterOof": train_oof_score,
                      "trainOuterOofTopologyGuarded": train_guard_score,
                      "trainOuterOofGuardScales": [float(g[0]) for g in train_guard],
                      "crossFittedVertexGainScore": train_gain_score,
                      "crossFittedVertexGain": vertex_gain.tolist(),
                      "trainingOofSmoothingSelection": {"grid": smoothing_rows,
                                                        "selectedStrength": smooth_strength,
                                                        "selectedSteps": smooth_steps,
                                                        "selectedTrainingScore": selected_smoothing["topologyGuardedScore"]}},
        "validationGainOnlyBeforeSmoothing": validation_gain_only_score,
        "validation": validation_score,
        "validationTopologyGuarded": validation_guard_score,
        "validationMappedUVFaceFusionFiveViewVsFaceStudio": validation_uv5_score,
        "trainingOofBlendSelection": {"objective": "equal mean of normalized whole-468, nose-12, and ratio-APE errors relative to Face Studio; alpha chosen from training outer-OOF predictions only",
                                      "grid": blend_rows, "selectedWeightOnFiveViewUVFaceFusion": blend_alpha,
                                      "selectedTrainScore": selected_blend["topologyGuardedScore"]},
        "trainingOofLocalRatioWarpSelection": {"ratioCue": "five-view UVFaceFusion width/IOD estimate; this stage only adjusts alar width around vertices 129/358",
                                               "objective": "equal mean of normalized whole-468, nose-12, and ratio-APE errors relative to Face Studio; selected on training outer-OOF predictions only",
                                               "grid": ratio_warp_rows,
                                               "selectedBeta": warp_beta, "selectedSigmaIod": warp_sigma,
                                               "selectedTrainScore": selected_ratio_warp["topologyGuardedScore"]},
        "validationTopologyGuardedLocalRatioWarp": validation_ratio_warp_score,
        "validationLocalRatioWarpPairedAgainstFaceStudio": paired_uncertainty(sourcev, ratio_warp_safe,
                                                                               sourcev, targetv, val_rows, 20261230),
        "validationLocalRatioWarpPairedAgainstFiveViewUVFaceFusion": paired_uncertainty(uvfacefusion5, ratio_warp_safe,
                                                                                          sourcev, targetv, val_rows, 20261231),
        "validationLocalRatioWarpTopologyGuard": {"scales": [float(g[0]) for g in ratio_warp_guard],
                                                   "quality": [g[1] for g in ratio_warp_guard]},
        "validationTopologyGuardedBlend": validation_blend_score,
        "validationBlendPairedAgainstFaceStudio": paired_uncertainty(sourcev, blended_safe, sourcev,
                                                                      targetv, val_rows, 20261228),
        "validationBlendPairedAgainstFiveViewUVFaceFusion": paired_uncertainty(uvfacefusion5, blended_safe,
                                                                                 sourcev, targetv, val_rows, 20261229),
        "validationBlendTopologyGuard": {"scales": [float(g[0]) for g in blend_guard],
                                          "quality": [g[1] for g in blend_guard]},
        "validationPairedAgainstFaceStudio": {
            "unconstrained": paired_uncertainty(sourcev, predv, sourcev, targetv, val_rows, 20261226),
            "topologyGuarded": paired_uncertainty(sourcev, guarded_predv, sourcev, targetv, val_rows, 20261227)},
        "pairedAgainstMappedUVFaceFusionFiveView": {
            "unconstrained": paired_uncertainty(uvfacefusion5, predv, sourcev, targetv, val_rows, 20261224),
            "topologyGuarded": paired_uncertainty(uvfacefusion5, guarded_predv, sourcev, targetv, val_rows, 20261225)},
        "validationTopologyGuard": {"scales": [float(g[0]) for g in val_guard],
                                    "quality": [g[1] for g in val_guard]},
        "meshQuality": {"orientationReversalsVsFaceStudioBySubject": flips.tolist(),
                        "degenerateTrianglesBySubject": degenerate.tolist(),
                        "totalOrientationReversals": int(flips.sum()), "totalDegenerateTriangles": int(degenerate.sum())},
        "canonicalMappingDistance": {"mean": float(mapping_distance.mean()), "p95": float(np.quantile(mapping_distance, .95)),
                                     "max": float(mapping_distance.max())},
        "support": {"trainMeanValidViewsPerVertex": float(np.mean(support >= .5) * len(VIEWS)),
                    "validationMeanValidViewsPerVertex": float(np.mean(supportv >= .5) * len(VIEWS))},
        "limitations": ["RealDenseFace targets are scan-derived projected 468-point correspondences, not raw scan surface samples.",
                        "The sparse point maps use a low-memory bfloat16-weight VGGT aggregator approximation. One CPU FP32 validation pilot ran, but cohort-level precision parity remains unverified.",
                        "Local extraction skipped nvdiffrast template raster-mask construction; image parser masks and per-view UV support remain active.",
                        "The learned method is research-only and has not been transferred to natural phone photos or changed in production."],
        "predictions": [{"subject": int(row["subject"]), "baselinePositionsCm": sourcev[i].reshape(-1).tolist(),
                         "mappedUVFaceFusionFiveViewPositionsCm": uvfacefusion5[i].reshape(-1).tolist(),
                         "targetPositionsCm": targetv[i].reshape(-1).tolist(), "candidatePositionsCm": predv[i].reshape(-1).tolist(),
                         "topologyGuardedPositionsCm": guarded_predv[i].reshape(-1).tolist(),
                         "topologyGuardedBlendPositionsCm": blended_safe[i].reshape(-1).tolist(),
                         "topologyGuardedLocalRatioWarpPositionsCm": ratio_warp_safe[i].reshape(-1).tolist(),
                         "validViewFraction": float(np.mean(supportv[i] >= .5))}
                        for i, row in enumerate(val_rows)],
        "model": {**{key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in final.items()},
                  "vertexGain": vertex_gain.tolist(),
                  "meshSmoothing": {"strength": smooth_strength, "steps": smooth_steps}},
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "trainOuterOof": train_oof_score,
                      "trainOuterOofTopologyGuarded": train_guard_score,
                      "validation": validation_score, "validationTopologyGuarded": validation_guard_score,
                      "meshQuality": report["meshQuality"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
