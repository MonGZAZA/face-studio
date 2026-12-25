"""Build the geometric cache for CGF-Net (Stage 1A LOO Coalition + Stage 1B Anisotropic Ray-WLS).

Computes and caches:
  - Canonical cotangent Laplacian L_cot (468 x 468, SPD-safe clamped non-negative cotangents)
  - 1-ring vertex adjacency adj_1ring (468 x 468)
  - Aperture mask (468,) zeroing out palpebral/oral slit micro-triangles
  - For every baseline 5-photo subject (232 train, 11 val):
      * m_full (N, 468, 3): baseline 5-view Face Studio mesh (cm)
      * m_loo  (N, 5, 468, 3): exact 5 leave-one-out 4-view meshes F(V \\ {i})
      * X_views (N, 5, 468, 3): rigid-upper-face-aligned per-view 3D landmarks
      * d_rays  (N, 5, 3): unit camera ray vectors in canonical face frame
      * vis     (N, 5, 468): normal-facing per-vertex visibility weights
  - For ALL counterfactual candidates (baseline + replacements):
      * ISP-invariant 20-dim per-(view, region) features (sharpness dropped;
        3 cross-view geometric disagreement features appended; within-subject
        5-view z-score normalization applied to continuous channels)
      * Preserves exact utility labels U(v, r | C), context ids, and targets.

Output: research-data/cgf-geometric-cache.npz
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SRC_NPZ = DATA / "counterfactual-8region-dataset.npz"
CTX_JSON = DATA / "realdenseface-four-view-contexts.json"
OUT_NPZ = DATA / "cgf-geometric-cache.npz"

# Rigid upper-face anchors (excluding deformable jaw, mouth, and alar flare).
RIGID_UPPER_FACE = np.asarray(
    [168, 6, 197, 195, 9, 151, 10, 33, 133, 263, 362, 234, 454, 127, 356],
    dtype=np.int64,
)

# Palpebral slit & inner lip slit micro-triangle vertices from src/core/landmarks.ts.
EYE_LEFT = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
EYE_RIGHT = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
APERTURE_CORE = sorted(set(EYE_LEFT + EYE_RIGHT + LIPS_INNER))

# Indices from counterfactual-8region-dataset.npz (18 features):
# Drop index 15 (log_sharpness), keep the other 17.
KEEP_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17]
# Within those 17 + 3 new = 20 features, which channels get within-5-view z-score:
# Keep raw sin/cos(yaw, pitch) [0..3] and raw visibility [16] un-zscored; normalize
# continuous magnitude channels across the 5 views so sensor/ISP scale cancels out.
ZSCORE_IDX = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19]


def compute_cotangent_laplacian(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Symmetric positive semi-definite cotangent Laplacian (clamped >= 0)."""
    n = verts.shape[0]
    L = np.zeros((n, n), dtype=np.float64)
    for i, j, k in faces:
        pi, pj, pk = verts[i], verts[j], verts[k]
        for a, b, c, pa, pb, pc in (
            (i, j, k, pi, pj, pk),
            (j, k, i, pj, pk, pi),
            (k, i, j, pk, pi, pj),
        ):
            e1 = pa - pc
            e2 = pb - pc
            cross = np.linalg.norm(np.cross(e1, e2))
            if cross < 1e-10:
                continue
            cot = float(np.dot(e1, e2) / cross)
            w = 0.5 * max(cot, 0.0)
            L[a, b] -= w
            L[b, a] -= w
            L[a, a] += w
            L[b, b] += w
    return L.astype(np.float32)


def compute_adj_1ring(n_verts: int, faces: np.ndarray) -> np.ndarray:
    """Row-normalized 1-ring adjacency (including self)."""
    A = np.eye(n_verts, dtype=np.float64)
    for i, j, k in faces:
        A[i, j] = A[j, i] = 1.0
        A[j, k] = A[k, j] = 1.0
        A[k, i] = A[i, k] = 1.0
    A /= np.maximum(A.sum(axis=1, keepdims=True), 1.0)
    return A.astype(np.float32)


def compute_edges(faces: np.ndarray) -> np.ndarray:
    edges = set()
    for i, j, k in faces:
        for a, b in ((int(i), int(j)), (int(j), int(k)), (int(k), int(i))):
            edges.add((min(a, b), max(a, b)))
    return np.asarray(sorted(edges), dtype=np.int64)


def compute_aperture_mask(n_verts: int, faces: np.ndarray) -> np.ndarray:
    """0.0 on palpebral/oral slit vertices, 0.35 on 1-ring border, 1.0 elsewhere."""
    mask = np.ones(n_verts, dtype=np.float32)
    core = set(APERTURE_CORE)
    for v in core:
        mask[v] = 0.0
    border = set()
    for i, j, k in faces:
        tri = (int(i), int(j), int(k))
        if any(v in core for v in tri):
            for v in tri:
                if v not in core:
                    border.add(v)
    for v in border:
        mask[v] = 0.35
    return mask


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    n = np.zeros_like(verts, dtype=np.float64)
    e1 = verts[faces[:, 1]] - verts[faces[:, 0]]
    e2 = verts[faces[:, 2]] - verts[faces[:, 0]]
    fn = np.cross(e1, e2)
    for c in range(3):
        np.add.at(n, faces[:, c], fn)
    norms = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(norms, 1e-8)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def landmarks_to_canonical_handed(lm: np.ndarray, width: float, height: float) -> np.ndarray:
    """Convert normalized MediaPipe landmarks to canonical-handed 3D points (x*W, -y*H, -z*W)."""
    pts = lm[:468]
    out = np.empty((468, 3), dtype=np.float64)
    out[:, 0] = pts[:, 0] * width
    out[:, 1] = -pts[:, 1] * height
    out[:, 2] = -pts[:, 2] * width
    return out


def align_similarity_to_target(src: np.ndarray, dst: np.ndarray, anchors: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Rigid-upper-face Umeyama similarity mapping src -> dst.

    Returns (aligned_src, d_ray_in_dst_frame, anchor_rmse_cm).
    Note: dst is in canonical face frame; src is in camera frame (looking along +Z toward viewer).
    If dst_i ≈ s * R @ src_i + t, then the camera's +Z viewing ray expressed in dst frame is R[:, 2].
    """
    S = src[anchors]
    D = dst[anchors]
    sc = S.mean(axis=0)
    dc = D.mean(axis=0)
    S0 = S - sc
    D0 = D - dc
    cov = D0.T @ S0 / max(len(anchors), 1)
    u, sig, vt = np.linalg.svd(cov)
    d_mat = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        d_mat[2, 2] = -1.0
    R = u @ d_mat @ vt
    var_s = max(float(np.mean(np.sum(S0 * S0, axis=1))), 1e-10)
    s = float(np.sum(sig * np.diag(d_mat)) / var_s)
    t = dc - s * (R @ sc)
    aligned = s * (src @ R.T) + t
    # Camera +Z axis (toward camera) transformed into canonical face frame:
    d_ray = R[:, 2].copy()
    d_ray /= max(np.linalg.norm(d_ray), 1e-8)
    rmse_cm = float(np.sqrt(np.mean(np.sum((aligned[anchors] - D) ** 2, axis=1))))
    return aligned, d_ray, rmse_cm


def compute_view_geometry(
    views_lm: list[tuple[np.ndarray, float, float]],
    m_full: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Align 5 views onto m_full using rigid upper-face anchors."""
    normals = compute_vertex_normals(m_full, faces)
    n_views = len(views_lm)
    X_views = np.zeros((n_views, 468, 3), dtype=np.float32)
    d_rays = np.zeros((n_views, 3), dtype=np.float32)
    vis = np.zeros((n_views, 468), dtype=np.float32)
    rmses = []
    for i, (lm, w, h) in enumerate(views_lm):
        pts = landmarks_to_canonical_handed(lm, w, h)
        aligned, d_ray, err = align_similarity_to_target(pts, m_full, RIGID_UPPER_FACE)
        X_views[i] = aligned.astype(np.float32)
        d_rays[i] = d_ray.astype(np.float32)
        nz = normals @ d_ray
        vis[i] = (0.03 + 0.97 * smoothstep(-0.05, 0.4, nz)).astype(np.float32)
        rmses.append(err)
    return X_views, d_rays, vis, float(np.mean(rmses))


def compute_disagreement_features(
    X_views: np.ndarray,
    d_rays: np.ndarray,
    m_ref: np.ndarray,
    m_loo: np.ndarray | None,
    region_indices: list[np.ndarray],
) -> np.ndarray:
    """Return (5, 8, 3) cross-view geometric disagreement features:
    [0] regional LOO displacement norm ||M_{-i,r} - M_{full,r}||_2 (cm)
    [1] tangent-projected residual ||(I - d d^T)(X_{i,r} - M_{ref,r})||_2 (cm)
    [2] view ray novelty 1 - max_{j != i} (d_i . d_j)
    """
    n_views = X_views.shape[0]
    n_reg = len(region_indices)
    out = np.zeros((n_views, n_reg, 3), dtype=np.float32)
    for i in range(n_views):
        d = d_rays[i].astype(np.float64)
        d = d / max(np.linalg.norm(d), 1e-8)
        novelty = 1.0 - max(
            float(np.dot(d, d_rays[j])) for j in range(n_views) if j != i
        ) if n_views > 1 else 0.0
        for r, idx in enumerate(region_indices):
            if m_loo is not None:
                loo_disp = float(np.sqrt(np.mean(np.sum((m_loo[i, idx] - m_ref[idx]) ** 2, axis=1))))
                ref_pts = m_loo[i, idx]
            else:
                loo_disp = float(np.sqrt(np.mean(np.sum((X_views[i, idx] - m_ref[idx]) ** 2, axis=1))))
                ref_pts = m_ref[idx]
            diff = (X_views[i, idx] - ref_pts).astype(np.float64)
            proj_along = np.outer(diff @ d, d)
            tan_diff = diff - proj_along
            tan_res = float(np.sqrt(np.mean(np.sum(tan_diff * tan_diff, axis=1))))
            out[i, r, 0] = loo_disp
            out[i, r, 1] = tan_res
            out[i, r, 2] = novelty
    return out


def within_subject_normalize(X: np.ndarray) -> np.ndarray:
    """Apply within-5-view z-score normalization per region on continuous channels."""
    out = X.copy().astype(np.float32)
    for ch in ZSCORE_IDX:
        vals = out[:, :, ch]  # (5, 8)
        mu = vals.mean(axis=0, keepdims=True)
        sd = np.maximum(vals.std(axis=0, keepdims=True), 1e-4)
        out[:, :, ch] = np.clip((vals - mu) / sd, -4.0, 4.0)
    return out


def main():
    print("Loading counterfactual-8region-dataset.npz and four-view contexts...")
    src = np.load(SRC_NPZ, allow_pickle=False)
    template = src["template"].astype(np.float64)
    faces = src["triangles"].astype(np.int64)
    region_labels = src["region_labels"].astype(np.int64)
    region_alpha = src["region_alpha"].astype(np.float32)
    region_names = src["region_names"]
    n_reg = len(region_names)
    region_indices = [np.flatnonzero(region_labels == r) for r in range(n_reg)]

    L_cot = compute_cotangent_laplacian(template, faces)
    adj_1ring = compute_adj_1ring(len(template), faces)
    edges = compute_edges(faces)
    aperture_mask = compute_aperture_mask(len(template), faces)

    ctx_doc = json.loads(CTX_JSON.read_text(encoding="utf-8"))

    out = {
        "template": template.astype(np.float32),
        "triangles": faces.astype(np.int64),
        "edges": edges,
        "L_cot": L_cot,
        "adj_1ring": adj_1ring,
        "aperture_mask": aperture_mask,
        "region_labels": region_labels,
        "region_alpha": region_alpha,
        "region_names": region_names,
    }

    for split, p in (("train", "tr"), ("validation", "va")):
        alt_doc = json.loads((DATA / f"realdenseface-{split}-alternative-five.json").read_text(encoding="utf-8"))
        lm_file = (
            "realdenseface-train-alt-face-studio-landmarks.json"
            if split == "train"
            else "realdenseface-validation-24-face-studio-landmarks.json"
        )
        lm_doc = json.loads((DATA / lm_file).read_text(encoding="utf-8"))
        lm_map = {
            (int(r["subject"]), int(r["view"])): (
                np.asarray(r["landmarks"], dtype=np.float64),
                float(r["width"]),
                float(r["height"]),
            )
            for r in lm_doc["rows"]
            if r["detected"]
        }
        ctx_map = {
            int(r["subject"]): {
                c["id"]: np.asarray(c["positionsCm"], dtype=np.float64).reshape(468, 3)
                for c in r["contexts"]
            }
            for r in ctx_doc["datasets"][split]["rows"]
        }

        old_X = src[f"{p}_X"]  # (N_cand, 5, 8, 18)
        old_mesh = src[f"{p}_mesh"]
        old_target = src[f"{p}_target"]
        old_ref = src[f"{p}_ref_ratio"]
        old_subj = src[f"{p}_subject"]
        old_is_base = src[f"{p}_is_base"]
        old_ctx = src[f"{p}_ctx_idx"]
        old_ureg = src[f"{p}_u_reg"]
        old_uwhole = src[f"{p}_u_whole"]
        old_umask = src[f"{p}_u_mask"]

        # Build baseline geometric arrays (N_subj, ...)
        base_m_full, base_m_loo = [], []
        base_X_views, base_d_rays, base_vis = [], [], []
        base_target, base_ref, base_subj = [], [], []
        base_feats = []
        cand_feats = np.zeros((len(old_X), 5, n_reg, 20), dtype=np.float32)

        cursor = 0
        rmses = []
        for subj_row in alt_doc["datasets"][split]["rows"]:
            sid = int(subj_row["subject"])
            ctxs = ctx_map[sid]
            for cand in subj_row["predictions"]:
                assert int(old_subj[cursor]) == sid
                cid = cand["id"]
                views = [int(v) for v in cand["views"]]
                mesh = old_mesh[cursor].astype(np.float64)
                views_lm = [lm_map[(sid, v)] for v in views]
                xv, dr, vs, err = compute_view_geometry(views_lm, mesh, faces)
                rmses.append(err)

                if cid == "baseline":
                    m_loo_arr = np.stack([ctxs[f"drop{k}"] for k in range(5)], axis=0).astype(np.float32)
                    disagree = compute_disagreement_features(xv, dr, mesh, m_loo_arr, region_indices)
                    raw17 = old_X[cursor][:, :, KEEP_IDX]
                    f20 = within_subject_normalize(np.concatenate([raw17, disagree], axis=-1))
                    cand_feats[cursor] = f20

                    base_m_full.append(mesh.astype(np.float32))
                    base_m_loo.append(m_loo_arr)
                    base_X_views.append(xv)
                    base_d_rays.append(dr)
                    base_vis.append(vs)
                    base_target.append(old_target[cursor])
                    base_ref.append(old_ref[cursor])
                    base_subj.append(sid)
                    base_feats.append(f20)
                else:
                    drop_k = int(cid.split("-")[0].replace("drop", ""))
                    c_mesh = ctxs[f"drop{drop_k}"]
                    disagree = compute_disagreement_features(xv, dr, c_mesh, None, region_indices)
                    raw17 = old_X[cursor][:, :, KEEP_IDX]
                    cand_feats[cursor] = within_subject_normalize(np.concatenate([raw17, disagree], axis=-1))
                cursor += 1

        assert cursor == len(old_X), (cursor, len(old_X))
        mean_rmse = float(np.mean(rmses))
        print(f"{split}: {len(base_subj)} subjects, {cursor} candidates, mean rigid-upper-face anchor RMSE = {mean_rmse:.4f} cm")
        if mean_rmse >= 0.5:
            print(f"WARNING: anchor RMSE {mean_rmse:.4f} cm >= 0.5 cm")

        # Baseline arrays (for Stage 1B geometric fusion & Phase 2/3)
        out[f"{p}_b_m_full"] = np.asarray(base_m_full, dtype=np.float32)
        out[f"{p}_b_m_loo"] = np.asarray(base_m_loo, dtype=np.float32)
        out[f"{p}_b_X_views"] = np.asarray(base_X_views, dtype=np.float32)
        out[f"{p}_b_d_rays"] = np.asarray(base_d_rays, dtype=np.float32)
        out[f"{p}_b_vis"] = np.asarray(base_vis, dtype=np.float32)
        out[f"{p}_b_target"] = np.asarray(base_target, dtype=np.float32)
        out[f"{p}_b_ref_ratio"] = np.asarray(base_ref, dtype=np.float32)
        out[f"{p}_b_subject"] = np.asarray(base_subj, dtype=np.int64)
        out[f"{p}_b_X"] = np.asarray(base_feats, dtype=np.float32)

        # Full counterfactual candidate arrays (for utility & pairwise ranking supervision)
        out[f"{p}_c_X"] = cand_feats
        out[f"{p}_c_subject"] = old_subj
        out[f"{p}_c_is_base"] = old_is_base
        out[f"{p}_c_ctx_idx"] = old_ctx
        out[f"{p}_c_u_reg"] = old_ureg
        out[f"{p}_c_u_whole"] = old_uwhole
        out[f"{p}_c_u_mask"] = old_umask

    np.savez_compressed(OUT_NPZ, **out)
    print(f"wrote {OUT_NPZ} ({OUT_NPZ.stat().st_size / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()
