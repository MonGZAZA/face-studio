"""Build the 8-region counterfactual view-supervision dataset and run the oracle gate.

Implements Sections 4-5 of the Revised Research Plan on the frozen RealDenseFace-Ava256
split (232 train / 11 locked validation) using strict 5-photo candidates and their
matching 4-view leave-one-out contexts F(C).

Outputs:
  - research-data/counterfactual-8region-oracle.json
  - research-data/counterfactual-8region-dataset.npz
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_visibility_utility_predictability import detector_pose
from train_counterfactual_mesh_refiner import topology_guard

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)

REGION_NAMES = (
    "forehead",
    "left_eye",
    "right_eye",
    "nose",
    "left_cheek",
    "right_cheek",
    "mouth",
    "jaw_chin",
)

REGION_SEEDS = {
    "forehead": [10, 338, 297, 332, 284, 251, 21, 54, 103, 67, 109, 151, 9, 8,
                 107, 66, 105, 63, 70, 336, 296, 334, 293, 300],
    "left_eye": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    "right_eye": [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
    "nose": [168, 6, 197, 195, 5, 4, 1, 2, 94, 129, 358, 98, 327],
    "left_cheek": [50, 101, 118, 117, 116, 123, 147, 213, 192, 205, 206, 207, 187, 137, 227,
                   34, 111, 119, 120, 121, 47, 126, 142, 36, 203],
    "right_cheek": [280, 330, 347, 346, 345, 352, 376, 433, 416, 425, 426, 427, 411, 366, 447,
                    264, 340, 348, 349, 350, 277, 355, 371, 266, 423],
    "mouth": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0,
              37, 39, 40, 185, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415,
              310, 311, 312, 13, 82, 81, 80, 191],
    "jaw_chin": [175, 199, 200, 18, 152, 172, 397, 58, 288, 148, 176, 149, 150, 136,
                 377, 400, 378, 379, 365],
}

FEATURE_NAMES = (
    "sin_yaw", "cos_yaw", "sin_pitch", "cos_pitch", "log_dist",
    "cx", "cy", "span_x", "span_y",
    "z_mean", "z_std", "z_ptp", "z_median",
    "inside_frac", "horiz_offset",
    "log_sharpness", "reproj_res", "visibility_proxy",
)


def mesh_ratio(vertices: np.ndarray) -> float:
    return float(
        np.linalg.norm(vertices[ANCHORS[0]] - vertices[ANCHORS[1]])
        / max(np.linalg.norm(vertices[ANCHORS[2]] - vertices[ANCHORS[3]]), 1e-8)
    )


def region_rmse_mm(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> float:
    d = a[idx] - b[idx]
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))) * 10.0)


def whole_rmse_mm(a: np.ndarray, b: np.ndarray) -> float:
    d = a - b
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))) * 10.0)


def build_8region_partition(template: np.ndarray, sigma_iod: float = 0.35):
    """Partition all 468 vertices into 8 regions and build smooth row-normalized weights."""
    iod = max(float(np.linalg.norm(template[133] - template[362])), 1e-8)
    n_verts = template.shape[0]
    n_reg = len(REGION_NAMES)

    dists = np.zeros((n_verts, n_reg), dtype=np.float64)
    seed_owner = {}
    for r, name in enumerate(REGION_NAMES):
        seeds = np.asarray(REGION_SEEDS[name], dtype=np.int64)
        for s in seeds:
            if s not in seed_owner:
                seed_owner[int(s)] = r
        seed_pts = template[seeds]
        dists[:, r] = np.min(np.linalg.norm(template[:, None, :] - seed_pts[None, :, :], axis=2), axis=1)

    labels = np.argmin(dists, axis=1)
    for s, r in seed_owner.items():
        labels[s] = r

    region_indices = [np.flatnonzero(labels == r) for r in range(n_reg)]
    for r, idx in enumerate(region_indices):
        if len(idx) == 0:
            raise RuntimeError(f"Region {REGION_NAMES[r]} has zero assigned vertices")

    # Smooth anatomical blending matrix alpha (468 x 8), rows sum to 1.
    alpha = np.exp(-dists / (sigma_iod * iod))
    alpha /= np.maximum(alpha.sum(axis=1, keepdims=True), 1e-12)

    # Approximate outward normal direction per region for visibility proxy.
    region_normals = np.zeros((n_reg, 3), dtype=np.float64)
    center = template.mean(axis=0)
    for r, idx in enumerate(region_indices):
        vec = template[idx].mean(axis=0) - center
        vec[2] = max(vec[2], 0.5)
        region_normals[r] = vec / max(np.linalg.norm(vec), 1e-8)

    return labels, region_indices, alpha.astype(np.float32), region_normals


def align_2d_residual(obs_xy: np.ndarray, mesh_xy: np.ndarray) -> np.ndarray:
    """Target-free 2D similarity-aligned residual per vertex normalized by face width."""
    oc = obs_xy.mean(axis=0)
    mc = mesh_xy.mean(axis=0)
    o0 = obs_xy - oc
    m0 = mesh_xy - mc
    # Optimal 2D similarity (R, s) mapping m0 -> o0.
    cov = o0.T @ m0
    u, _, vt = np.linalg.svd(cov)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    denom = max(float(np.sum(m0 * m0)), 1e-8)
    s = float(np.sum(o0 * (m0 @ r.T)) / denom)
    proj = s * (m0 @ r.T) + oc
    face_span = max(float(obs_xy[:, 0].ptp()), 1e-6)
    return np.linalg.norm(obs_xy - proj, axis=1) / face_span


def compute_view_sharpness(img_gray: np.ndarray, pts: np.ndarray, reg_idx: np.ndarray) -> float:
    h, w = img_gray.shape[:2]
    rp = pts[reg_idx]
    x0 = max(0, int(np.floor(rp[:, 0].min() * w - 0.03 * w)))
    x1 = min(w, int(np.ceil(rp[:, 0].max() * w + 0.03 * w)))
    y0 = max(0, int(np.floor(rp[:, 1].min() * h - 0.03 * h)))
    y1 = min(h, int(np.ceil(rp[:, 1].max() * h + 0.03 * h)))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return 0.0
    crop = img_gray[y0:y1, x0:x1]
    val = float(cv2.Laplacian(crop, cv2.CV_64F).var())
    return float(np.log1p(max(val, 0.0)))


def extract_view_region_features(
    pts: np.ndarray,
    img_gray: np.ndarray | None,
    reproj_err: np.ndarray,
    region_indices: list[np.ndarray],
    region_normals: np.ndarray,
) -> np.ndarray:
    """Return (8, 18) target-free features for one view across all 8 regions."""
    face = pts[:468]
    cam = detector_pose(face)
    yaw, pitch, dist = cam["yaw"], cam["pitch"], cam["distance"]
    fx, fy = face[:, 0], face[:, 1]
    fw = max(float(fx.ptp()), 1e-6)
    fh = max(float(fy.ptp()), 1e-6)
    fx_min, fx_max, fx_mean = float(fx.min()), float(fx.max()), float(fx.mean())
    fy_min, fy_max, fy_mean = float(fy.min()), float(fy.max()), float(fy.mean())

    # Approximate camera direction vector from detector yaw/pitch proxy.
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cam_dir = np.asarray([sy * cp, sp, cy * cp], dtype=np.float64)

    feats = np.zeros((len(REGION_NAMES), len(FEATURE_NAMES)), dtype=np.float32)
    for r, idx in enumerate(region_indices):
        rp = face[idx]
        x, y, z = rp[:, 0], rp[:, 1], rp[:, 2]
        inside = (x >= fx_min) & (x <= fx_max) & (y >= fy_min) & (y <= fy_max)
        sharp = compute_view_sharpness(img_gray, face, idx) if img_gray is not None else 0.0
        vis = float(np.clip(np.dot(region_normals[r], cam_dir), -1.0, 1.0))
        feats[r] = [
            np.sin(yaw), np.cos(yaw), np.sin(pitch), np.cos(pitch), np.log(max(dist, 1e-8)),
            float((x.mean() - fx_mean) / fw), float((y.mean() - fy_mean) / fh),
            float(x.ptp() / fw), float(y.ptp() / fh),
            float(z.mean()), float(z.std()), float(z.ptp()), float(np.median(z)),
            float(inside.mean()), float(np.mean(np.abs(x - fx_mean) / fw)),
            sharp, float(np.mean(reproj_err[idx])), vis,
        ]
    return feats


def load_gray_cached(cache: dict, path: Path) -> np.ndarray | None:
    if path in cache:
        return cache[path]
    if not path.exists():
        cache[path] = None
        return None
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    cache[path] = img
    return img


def run_oracle(split_name, subjects_data, region_indices, alpha, triangles):
    n_reg = len(REGION_NAMES)
    base_whole, unconst_whole, blend_whole = [], [], []
    base_reg = np.zeros((len(subjects_data), n_reg), dtype=np.float64)
    orc_reg = np.zeros((len(subjects_data), n_reg), dtype=np.float64)
    blend_reg = np.zeros((len(subjects_data), n_reg), dtype=np.float64)
    base_ref_ape, blend_ref_ape = [], []
    base_tgt_ape, blend_tgt_ape = [], []
    diff_picks = 0
    total_flips = 0
    mean_guard_scale = []

    for si, item in enumerate(subjects_data):
        target = item["target"]
        base = item["meshes"]["baseline"]
        ref_ratio = item["referenceRatio"]
        tgt_ratio = mesh_ratio(target)
        cand_ids = list(item["meshes"].keys())

        b_whole = whole_rmse_mm(base, target)
        base_whole.append(b_whole)
        base_ref_ape.append(abs(mesh_ratio(base) / ref_ratio - 1.0) * 100.0)
        base_tgt_ape.append(abs(mesh_ratio(base) / tgt_ratio - 1.0) * 100.0)

        picked_ids = []
        delta = np.zeros_like(base)
        unconst_sq = np.zeros(base.shape[0], dtype=np.float64)
        for r, idx in enumerate(region_indices):
            b_r = region_rmse_mm(base, target, idx)
            base_reg[si, r] = b_r
            best_cid = min(cand_ids, key=lambda cid: region_rmse_mm(item["meshes"][cid], target, idx))
            best_mesh = item["meshes"][best_cid]
            picked_ids.append(best_cid)
            orc_reg[si, r] = region_rmse_mm(best_mesh, target, idx)
            delta += alpha[:, r:r + 1] * (best_mesh - base)
            unconst_sq[idx] = np.sum((best_mesh[idx] - target[idx]) ** 2, axis=1)

        if len(set(picked_ids)) > 1:
            diff_picks += 1

        unconst_whole.append(float(np.sqrt(np.mean(unconst_sq)) * 10.0))
        blended_raw = base + delta
        blended_safe, scale, stats = topology_guard(base, blended_raw, triangles)
        total_flips += int(stats["flips"])
        mean_guard_scale.append(scale)
        blend_whole.append(whole_rmse_mm(blended_safe, target))
        for r, idx in enumerate(region_indices):
            blend_reg[si, r] = region_rmse_mm(blended_safe, target, idx)
        blend_ref_ape.append(abs(mesh_ratio(blended_safe) / ref_ratio - 1.0) * 100.0)
        blend_tgt_ape.append(abs(mesh_ratio(blended_safe) / tgt_ratio - 1.0) * 100.0)

    return {
        "subjects": len(subjects_data),
        "differentRegionPickFraction": float(diff_picks / max(len(subjects_data), 1)),
        "baselineWholeRmseMm": float(np.mean(base_whole)),
        "unconstrainedOracleWholeRmseMm": float(np.mean(unconst_whole)),
        "unconstrainedWholeGainMm": float(np.mean(base_whole) - np.mean(unconst_whole)),
        "blendedOracleWholeRmseMm": float(np.mean(blend_whole)),
        "blendedWholeGainMm": float(np.mean(base_whole) - np.mean(blend_whole)),
        "baselineMeanRegionRmseMm": float(base_reg.mean()),
        "unconstrainedOracleMeanRegionRmseMm": float(orc_reg.mean()),
        "blendedOracleMeanRegionRmseMm": float(blend_reg.mean()),
        "baselineRegionsMm": {REGION_NAMES[r]: float(base_reg[:, r].mean()) for r in range(n_reg)},
        "unconstrainedOracleRegionsMm": {REGION_NAMES[r]: float(orc_reg[:, r].mean()) for r in range(n_reg)},
        "blendedOracleRegionsMm": {REGION_NAMES[r]: float(blend_reg[:, r].mean()) for r in range(n_reg)},
        "baselineRefRatioMapePercent": float(np.mean(base_ref_ape)),
        "blendedOracleRefRatioMapePercent": float(np.mean(blend_ref_ape)),
        "baselineTargetRatioMapePercent": float(np.mean(base_tgt_ape)),
        "blendedOracleTargetRatioMapePercent": float(np.mean(blend_tgt_ape)),
        "meanTopologyGuardScale": float(np.mean(mean_guard_scale)),
        "totalTopologyFlips": int(total_flips),
    }


def main():
    mesh_doc = json.loads((DATA / "realdenseface-face-studio-meshes.json").read_text(encoding="utf-8"))
    template = np.asarray(mesh_doc["templatePositionsCm"], dtype=np.float64).reshape(468, 3)
    triangles = np.asarray(mesh_doc["triangles"], dtype=np.int64).reshape(-1, 3)
    labels, region_indices, alpha, region_normals = build_8region_partition(template)

    print("8-region vertex counts:", {REGION_NAMES[r]: int(len(region_indices[r])) for r in range(len(REGION_NAMES))})

    ctx_doc = json.loads((DATA / "realdenseface-four-view-contexts.json").read_text(encoding="utf-8"))
    target_doc = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text(encoding="utf-8"))

    oracle_report = {
        "protocol": "Target-informed 8-region oracle over strict 5-photo counterfactual candidates. Diagnostic upper bound only; never deployable.",
        "regions": {REGION_NAMES[r]: region_indices[r].tolist() for r in range(len(REGION_NAMES))},
        "featureNames": list(FEATURE_NAMES),
        "splits": {},
    }

    arrays = {
        "template": template.astype(np.float32),
        "triangles": triangles.astype(np.int64),
        "region_labels": labels.astype(np.int64),
        "region_alpha": alpha.astype(np.float32),
        "region_names": np.asarray(REGION_NAMES),
        "feature_names": np.asarray(FEATURE_NAMES),
    }

    for split in ("train", "validation"):
        alt_name = "train" if split == "train" else "validation"
        alt_doc = json.loads((DATA / f"realdenseface-{alt_name}-alternative-five.json").read_text(encoding="utf-8"))
        lm_file = ("realdenseface-train-alt-face-studio-landmarks.json" if split == "train"
                   else "realdenseface-validation-24-face-studio-landmarks.json")
        cap_root = DATA / ("realdenseface-av256-train-alt/captures" if split == "train"
                           else "realdenseface-av256-validation-24/captures")
        lm_map = {
            (int(r["subject"]), int(r["view"])): np.asarray(r["landmarks"], dtype=np.float64)[:468]
            for r in json.loads((DATA / lm_file).read_text(encoding="utf-8"))["rows"]
            if r["detected"]
        }
        ctx_map = {int(r["subject"]): {c["id"]: np.asarray(c["positionsCm"], dtype=np.float64).reshape(468, 3)
                                       for c in r["contexts"]}
                   for r in ctx_doc["datasets"][split]["rows"]}
        tgt_map = {int(r["subject"]): np.asarray(r["targetPositionsCm"], dtype=np.float64).reshape(468, 3)
                   for r in target_doc["datasets"][split]["rows"]}

        # Cache per-(subject, view) grayscale images and sharpness.
        img_cache: dict = {}
        # Arrays per 5-photo candidate (baseline + replacements).
        cand_X = []          # (N, 5, 8, F)
        cand_mesh = []       # (N, 468, 3)
        cand_target = []     # (N, 468, 3)
        cand_ref_ratio = []  # (N,)
        cand_subject = []    # (N,)
        cand_is_base = []    # (N,)
        cand_ctx_idx = []    # (N,) 0..4 for replacements, -1 for baseline
        cand_u_reg = []      # (N, 5, 8) signed utility; for replacements, slot 4 is valid
        cand_u_whole = []    # (N, 5) whole-face utility
        cand_u_mask = []     # (N, 5) 1 where utility is supervised, 0 otherwise
        cand_instab = []     # (N, 5, 8) leave-one-out shift mm (for E4)

        oracle_subjects = []
        rows = alt_doc["datasets"][split]["rows"]
        for si, subj_row in enumerate(rows):
            sid = int(subj_row["subject"])
            target = tgt_map[sid]
            ctxs = ctx_map[sid]
            ref_ratio = float(subj_row["referenceRatio"])
            meshes_dict = {}

            # Preload unique views' grayscale images for this subject.
            unique_views = sorted({int(v) for c in subj_row["predictions"] for v in c["views"]})
            for v in unique_views:
                load_gray_cached(img_cache, cap_root / str(sid) / f"{v}.png")

            for cand in subj_row["predictions"]:
                cid = cand["id"]
                views = [int(v) for v in cand["views"]]
                mesh = np.asarray(cand["positionsCm"], dtype=np.float64).reshape(468, 3)
                meshes_dict[cid] = mesh

                # Per-view features (5, 8, F).
                x5 = np.zeros((5, len(REGION_NAMES), len(FEATURE_NAMES)), dtype=np.float32)
                for vi, v in enumerate(views):
                    pts = lm_map[(sid, v)]
                    obs_xy = np.column_stack([pts[:, 0], -pts[:, 1]])
                    reproj = align_2d_residual(obs_xy, mesh[:, :2])
                    img_gray = img_cache.get(cap_root / str(sid) / f"{v}.png")
                    x5[vi] = extract_view_region_features(pts, img_gray, reproj, region_indices, region_normals)

                u_reg = np.zeros((5, len(REGION_NAMES)), dtype=np.float32)
                u_whole = np.zeros(5, dtype=np.float32)
                u_mask = np.zeros(5, dtype=np.float32)
                instab = np.zeros((5, len(REGION_NAMES)), dtype=np.float32)

                if cid == "baseline":
                    ctx_idx = -1
                    is_base = 1
                    for vi in range(5):
                        c_mesh = ctxs[f"drop{vi}"]
                        u_whole[vi] = whole_rmse_mm(c_mesh, target) - whole_rmse_mm(mesh, target)
                        u_mask[vi] = 1.0
                        for r, idx in enumerate(region_indices):
                            u_reg[vi, r] = region_rmse_mm(c_mesh, target, idx) - region_rmse_mm(mesh, target, idx)
                            instab[vi, r] = region_rmse_mm(mesh, c_mesh, idx)
                else:
                    # Replacement candidate: drop{k}-alt{m}, appended view is index 4.
                    drop_k = int(cid.split("-")[0].replace("drop", ""))
                    ctx_idx = drop_k
                    is_base = 0
                    c_mesh = ctxs[f"drop{drop_k}"]
                    u_whole[4] = whole_rmse_mm(c_mesh, target) - whole_rmse_mm(mesh, target)
                    u_mask[4] = 1.0
                    for r, idx in enumerate(region_indices):
                        u_reg[4, r] = region_rmse_mm(c_mesh, target, idx) - region_rmse_mm(mesh, target, idx)
                        instab[4, r] = region_rmse_mm(mesh, c_mesh, idx)

                cand_X.append(x5)
                cand_mesh.append(mesh.astype(np.float32))
                cand_target.append(target.astype(np.float32))
                cand_ref_ratio.append(ref_ratio)
                cand_subject.append(sid)
                cand_is_base.append(is_base)
                cand_ctx_idx.append(ctx_idx)
                cand_u_reg.append(u_reg)
                cand_u_whole.append(u_whole)
                cand_u_mask.append(u_mask)
                cand_instab.append(instab)

            oracle_subjects.append({
                "subject": sid,
                "target": target,
                "referenceRatio": ref_ratio,
                "meshes": meshes_dict,
            })
            # Free subject grayscale images to keep memory low.
            img_cache.clear()
            if split == "train" and (si + 1) % 40 == 0:
                print(f"processed {si + 1}/{len(rows)} {split} subjects")

        oracle_summary = run_oracle(split, oracle_subjects, region_indices, alpha, triangles)
        oracle_report["splits"][split] = oracle_summary
        print(f"{split} oracle:", json.dumps(oracle_summary, indent=2))

        p = "tr" if split == "train" else "va"
        arrays[f"{p}_X"] = np.asarray(cand_X, dtype=np.float32)
        arrays[f"{p}_mesh"] = np.asarray(cand_mesh, dtype=np.float32)
        arrays[f"{p}_target"] = np.asarray(cand_target, dtype=np.float32)
        arrays[f"{p}_ref_ratio"] = np.asarray(cand_ref_ratio, dtype=np.float32)
        arrays[f"{p}_subject"] = np.asarray(cand_subject, dtype=np.int64)
        arrays[f"{p}_is_base"] = np.asarray(cand_is_base, dtype=np.int64)
        arrays[f"{p}_ctx_idx"] = np.asarray(cand_ctx_idx, dtype=np.int64)
        arrays[f"{p}_u_reg"] = np.asarray(cand_u_reg, dtype=np.float32)
        arrays[f"{p}_u_whole"] = np.asarray(cand_u_whole, dtype=np.float32)
        arrays[f"{p}_u_mask"] = np.asarray(cand_u_mask, dtype=np.float32)
        arrays[f"{p}_instab"] = np.asarray(cand_instab, dtype=np.float32)

    oracle_path = DATA / "counterfactual-8region-oracle.json"
    oracle_path.write_text(json.dumps(oracle_report, indent=2) + "\n", encoding="utf-8")
    npz_path = DATA / "counterfactual-8region-dataset.npz"
    np.savez_compressed(npz_path, **arrays)
    print(f"wrote {oracle_path}")
    print(f"wrote {npz_path} ({npz_path.stat().st_size / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()
