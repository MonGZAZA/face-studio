from __future__ import annotations
import numpy as np


def topology_guard_blend(raw: np.ndarray, proposal: np.ndarray, faces: np.ndarray,
                         minimum_area_ratio: float = 0.1,
                         maximum_area_ratio: float = 10.0,
                         steps: int = 201) -> tuple[np.ndarray, float, dict]:
    """Take the largest sampled linear correction that preserves raw triangle orientation and area."""
    base = np.asarray(raw, dtype=np.float64).reshape(-1, 3)
    target = np.asarray(proposal, dtype=np.float64).reshape(-1, 3)
    tri_ids = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    base_tri = base[tri_ids]
    base_cross = np.cross(base_tri[:, 1] - base_tri[:, 0], base_tri[:, 2] - base_tri[:, 0])
    base_area2 = np.linalg.norm(base_cross, axis=1)
    if not np.isfinite(base_area2).all() or np.any(base_area2 <= 1e-12):
        raise ValueError("Raw mesh has non-finite or degenerate triangles; cannot use topology guard")
    alpha_selected = None
    for alpha in np.linspace(1.0, 0.0, steps):
        candidate = base + float(alpha) * (target - base)
        tri = candidate[tri_ids]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area2 = np.linalg.norm(cross, axis=1)
        cosine = np.einsum("ij,ij->i", base_cross, cross) / np.maximum(base_area2 * area2, 1e-30)
        ratio = area2 / base_area2
        if (np.isfinite(area2).all() and np.all(cosine >= 0.0) and
                np.all(ratio >= minimum_area_ratio) and np.all(ratio <= maximum_area_ratio)):
            alpha_selected = float(alpha)
            break
    if alpha_selected is None:
        raise RuntimeError("Topology guard could not find even the unchanged raw mesh")
    guarded = base + alpha_selected * (target - base)
    tri = guarded[tri_ids]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    cosine = np.einsum("ij,ij->i", base_cross, cross) / np.maximum(base_area2 * area2, 1e-30)
    ratio = area2 / base_area2
    diagnostics = {"orientationFlips": int((cosine < 0.0).sum()),
                   "degenerateTriangles": int((area2 <= 1e-12).sum()),
                   "areaRatioBelowMinimum": int((ratio < minimum_area_ratio).sum()),
                   "areaRatioAboveMaximum": int((ratio > maximum_area_ratio).sum()),
                   "areaRatioMinimum": float(ratio.min()), "areaRatioMaximum": float(ratio.max())}
    return guarded, alpha_selected, diagnostics
