"""Shared read-only cohort, ROI, SHA-256, and statistical helpers for Agent 1 Landmarker Showdown.

STRICT NON-COLLISION:
- Never modifies scripts/agent2_*, artifacts/agent2_*, scripts/agent3_*, artifacts/agent3_*, src/modules_v2/.
- Never reads vault ground-truth labels during extraction or training.
- Zero Colab L4 usage: 100% local Windows CPU + RTX 5050 Laptop GPU (< 3.0 GB VRAM).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(r"d:\chom\face-studio")
GLR_LOCAL_ART = Path(r"d:\chom\face-studio-glr-local\artifacts\agent2_glr_local")
SHOWDOWN_ART = REPO_ROOT / "artifacts" / "agent1_landmarker_showdown"
WEIGHTS_DIR = SHOWDOWN_ART / "weights"
CACHE_DIR = SHOWDOWN_ART / "caches"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261230

# Verified read-only GLR-Small assets (Apache 2.0)
GLR_SMALL_TFLITE = GLR_LOCAL_ART / "weights" / "v4_0" / "tflite" / "glr_head_small" / "model.tflite"
GLR_SMALL_META = GLR_LOCAL_ART / "weights" / "v4_0" / "tflite" / "glr_head_small" / "metadata.json"
GNM_HEAD_NPZ = GLR_LOCAL_ART / "weights" / "v4_0" / "gnm_head.npz"

GLR_SMALL_NPZ_MAP = {
    "rdf232": GLR_LOCAL_ART / "rdf232.npz",
    "rdf11": GLR_LOCAL_ART / "rdf11.npz",
    "ast96": GLR_LOCAL_ART / "ast96.npz",
    "3dmdlab": GLR_LOCAL_ART / "3dmdlab_2view.npz",
    "multiface": GLR_LOCAL_ART / "multiface8.npz",
    "panshot": GLR_LOCAL_ART / "panshot_staged22.npz",
    "3dwf": GLR_LOCAL_ART / "3dwf92.npz",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gnm_non_tongue_indices() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (non_tongue_mask [729], gnm_vertex_ids [663], template_xyz [663, 3])."""
    meta = json.loads(GLR_SMALL_META.read_text(encoding="utf-8"))
    vertices = np.asarray(meta["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"], dtype=np.int64)
    with np.load(GNM_HEAD_NPZ, allow_pickle=False) as rig:
        names = rig["vertex_group_names"].tolist()
        tongue = rig["vertex_groups"][names.index("tongue"), vertices] > 0
        tmpl = rig["template_vertex_positions"].astype(np.float64)
    keep = ~tongue
    vids = vertices[keep]
    assert len(vertices) == 729 and len(vids) == 663
    return keep, vids, tmpl[vids]


def roi_transform(points_px: np.ndarray, size: int = 448, expansion: float = 0.2) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact Google GNM ROI square-crop transform matching region_of_interest.py."""
    lower = points_px.min(axis=0)
    upper = points_px.max(axis=0)
    side = (1.0 + expansion) * float((upper - lower).max())
    if not np.isfinite(side) or side <= 0.0:
        raise ValueError("Invalid detection box")
    origin = (upper + lower - side) / 2.0
    step = side / float(size)
    transform = np.concatenate((np.eye(2) / step, (-origin / step)[:, None]), axis=1)
    return transform, origin, step


def crop_roi_rgb(rgb: np.ndarray, points_px: np.ndarray, size: int = 448, expansion: float = 0.2) -> tuple[np.ndarray, np.ndarray, float]:
    transform, origin, step = roi_transform(points_px, size=size, expansion=expansion)
    work = rgb
    if step > 2.0:
        prescale = 2.0 / step
        work = cv2.resize(rgb, None, fx=prescale, fy=prescale, interpolation=cv2.INTER_AREA)
        transform = transform.copy()
        transform[:, :2] /= prescale
    crop = cv2.warpAffine(
        work,
        transform,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    return crop, origin, step


def load_cohort_entries(cohort: str) -> list[dict[str, Any]]:
    """Return list of RGB-only entries: {subject, view, path, width, height, mp_xy_px, sha256}.

    Zero ground-truth labels are loaded here.
    """
    entries: list[dict[str, Any]] = []
    if cohort in ("rdf232", "rdf11"):
        base_dir = (
            REPO_ROOT / "research-data" / "realdenseface-av256-train" / "captures"
            if cohort == "rdf232"
            else REPO_ROOT / "research-data" / "realdenseface-av256-validation" / "captures"
        )
        # Reuse exact subject/view order and MediaPipe 2D landmarks from verified GLR-Small NPZ
        npz_path = GLR_SMALL_NPZ_MAP[cohort]
        with np.load(npz_path, allow_pickle=False) as z:
            subjects = z["subject"].tolist()
            views = z["view"].tolist()
            mp_xy = z["mp_xy"].astype(np.float64)
        for s, v, mxy in zip(subjects, views, mp_xy):
            p = base_dir / str(int(s)) / f"{int(v)}.png"
            if not p.exists():
                raise FileNotFoundError(f"Missing {cohort} image: {p}")
            entries.append({
                "subject": str(s),
                "view": int(v),
                "path": p,
                "mp_xy": mxy,
                "sha256": None,
            })
        return entries

    manifest_map = {
        "ast96": (GLR_LOCAL_ART / "ast96_inputs.json", REPO_ROOT / "research-data" / "dense-benchmark" / "uvfacefusion" / "all" / "input"),
        "3dmdlab": (GLR_LOCAL_ART / "3dmdlab_inputs.json", REPO_ROOT / "research-data" / "dense-benchmark" / "uvfacefusion" / "3dmdlab-real-all" / "input"),
        "multiface": (GLR_LOCAL_ART / "multiface8_inputs.json", REPO_ROOT / "research-data"),
        "panshot": (GLR_LOCAL_ART / "panshot_staged_inputs.json", REPO_ROOT / "research-data"),
        "3dwf": (GLR_LOCAL_ART / "3dwf_inputs.json", REPO_ROOT / "data" / "external_bench" / "3dwf"),
    }
    mpath, img_root = manifest_map[cohort]
    rows = json.loads(mpath.read_text(encoding="utf-8"))["rows"]
    for row in rows:
        if not row.get("detected", True):
            continue
        s = str(row["subject"])
        v = int(row["view"])
        rel = row.get("rgb", f"{int(s):03d}_{v}.png")
        p = (img_root / rel).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Missing {cohort} image: {p}")
        w, h = int(row["width"]), int(row["height"])
        pts = np.asarray(row["landmarks"], dtype=np.float64).reshape(-1, 3)[:468, :2] * np.array([w, h])
        entries.append({
            "subject": s,
            "view": v,
            "path": p,
            "width": w,
            "height": h,
            "mp_xy": pts,
            "sha256": row.get("sha256"),
        })
    return entries


def paired_bootstrap_ci(
    cand: np.ndarray,
    base: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = SEED,
) -> dict[str, Any]:
    diff = np.asarray(cand, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0:
        return {"n": 0, "meanDelta": float("nan"), "ci95": [float("nan"), float("nan")], "strictWin": False, "strictLoss": False}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": int(len(diff)),
        "meanDelta": float(diff.mean()),
        "ci95": [float(lo), float(hi)],
        "strictWin": bool(hi < 0.0),
        "strictLoss": bool(lo > 0.0),
    }


def load_rgb_checked(entry: dict[str, Any]) -> np.ndarray:
    raw = entry["path"].read_bytes()
    exp_sha = entry.get("sha256")
    if exp_sha is not None and sha256_bytes(raw) != exp_sha:
        raise ValueError(f"SHA-256 mismatch for {entry['path']}")
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to decode {entry['path']}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
