"""Stage compact v10 caches locally and upload to Colab Pro Google Drive bridge.

Creates:
  1. artifacts/v10_campaign/iris_478_cache.npz
     True 468-473 pupil-center IPD & 469-471/474-476 HVID (11.70 mm) iris diameters
     from full-resolution 1024x667 RDF-232 train + RDF-11 val PNGs.
  2. artifacts/v10_campaign/wild_3d_multidomain_cache.npz
     Wild-Phone-3D: 464 (2 rigs x 232 subjects, identity-disjoint keyed by subject)
     handheld smartphone 5-view captures warped from real RGB PNGs + real MediaPipe
     FaceLandmarker detections + 48x48 high-pass nasal crops + GT 5023 scan normals.
  3. artifacts/v10_campaign/sealed_blind_vault.npz
     Strictly sealed blind external vault (Multiface n=8, 3dMDLab 8 scans,
     Pan Shot n=15, AST-Face n=96). Do NOT read until Phase 4!
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import trimesh
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import compute_vertex_normals, compute_view_geometry
from evaluate_detector_regional_blend_multiface import load_external
from run_cgf_phase1_stage1_ablation import CACHE_PATH, DATA
from run_cgf_phase3_external_transfer import MULTIFACE_COHORTS, build_view_features_from_lm
from score_3dmdlab_face_studio_surface import MP_ANCHORS
from cgf_net import perspective_unwarp_views
from build_cgf_geometric_cache import RIGID_UPPER_FACE

OUT_DIR = ROOT / "artifacts" / "v10_campaign"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_TASK = ROOT / "public" / "models" / "face_landmarker.task"
BRIDGE_DATA = Path(r"G:\My Drive\face-studio-colab\data")


def make_landmarker() -> vision.FaceLandmarker:
    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_TASK)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
    )
    return vision.FaceLandmarker.create_from_options(opts)


def detect_rgb(landmarker: vision.FaceLandmarker, img_rgb: np.ndarray) -> np.ndarray | None:
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_rgb))
    res = landmarker.detect(mp_img)
    if not res.face_landmarks or len(res.face_landmarks[0]) < 478:
        return None
    pts = np.asarray([[lm.x, lm.y, lm.z] for lm in res.face_landmarks[0]], dtype=np.float32)
    return pts


def compute_hvid_from_478(pts_478: np.ndarray, w_px: float, h_px: float) -> tuple[float, float, float, float]:
    """Return (ipd_est_mm, conf, pupil_ipd_px, hvid_px) using true iris centers 468 & 473."""
    if pts_478 is None or len(pts_478) < 478:
        return 63.0, 0.0, 0.0, 0.0
    pts = pts_478[:, :2] * np.array([w_px, h_px], dtype=np.float32)
    p_l = pts[468]  # left iris center
    p_r = pts[473]  # right iris center
    tip = pts[1]
    pupil_ipd_px = float(np.linalg.norm(p_r - p_l))
    if pupil_ipd_px < 10.0:
        return 63.0, 0.0, 0.0, 0.0

    dl = float(np.linalg.norm(tip - p_l))
    dr = float(np.linalg.norm(tip - p_r))
    sym = min(dl, dr) / max(dl, dr, 1e-6)
    if sym < 0.72:
        return 63.0, 0.0, pupil_ipd_px, 0.0

    hl = float(np.linalg.norm(pts[469] - pts[471]))
    vl = float(np.linalg.norm(pts[470] - pts[472]))
    hr = float(np.linalg.norm(pts[474] - pts[476]))
    vr = float(np.linalg.norm(pts[475] - pts[477]))
    hvid_l = 0.5 * (hl + vl)
    hvid_r = 0.5 * (hr + vr)
    hvid_px = 0.5 * (hvid_l + hvid_r)
    if hvid_px < 6.0:
        return 63.0, 0.0, pupil_ipd_px, hvid_px

    circ_l = min(hl, vl) / max(hl, vl, 1e-6)
    circ_r = min(hr, vr) / max(hr, vr, 1e-6)
    circ = 0.5 * (circ_l + circ_r)
    ipd_est = 11.70 * (pupil_ipd_px / hvid_px)
    if not (48.0 <= ipd_est <= 78.0):
        return 63.0, 0.0, pupil_ipd_px, hvid_px

    # Also down-weight slight yaw foreshortening gently
    conf = float(np.clip(sym * circ * min(hvid_px / 18.0, 1.0), 0.0, 1.0))
    return float(ipd_est), conf, pupil_ipd_px, float(hvid_px)


def extract_highpass_nasal_crop(img_rgb: np.ndarray, pts_478: np.ndarray | None, out_sz: int = 48) -> np.ndarray:
    """Extract illumination-invariant local-contrast-normalized 48x48 high-pass nasal crop."""
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    if pts_478 is None or len(pts_478) < 468:
        return np.zeros((out_sz, out_sz), dtype=np.float32)
    px = pts_478[:, 0] * w
    py = pts_478[:, 1] * h
    cx, cy = float(px[1]), float(0.5 * (py[1] + py[168]))
    nose_h = float(np.hypot(px[1] - px[168], py[1] - py[168]))
    rad = max(int(round(nose_h * 1.15)), 24)
    x0, x1 = int(round(cx - rad)), int(round(cx + rad))
    y0, y1 = int(round(cy - rad)), int(round(cy + rad))
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - w), max(0, y1 - h)
    crop = gray[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    if crop.size == 0:
        return np.zeros((out_sz, out_sz), dtype=np.float32)
    crop = cv2.resize(crop, (out_sz, out_sz), interpolation=cv2.INTER_AREA)
    # Local high-pass / Weber contrast normalization (lighting-invariant)
    blur = cv2.GaussianBlur(crop, (0, 0), sigmaX=3.0)
    hp = crop - blur
    std = float(np.std(hp))
    if std > 1e-4:
        hp = np.clip(hp / (std * 2.5), -1.5, 1.5)
    return hp.astype(np.float32)


def warp_phone_rgb(img_rgb: np.ndarray, rng: np.random.Generator, rig_id: int) -> np.ndarray:
    """Apply realistic handheld smartphone perspective/roll/lighting/JPEG warp."""
    h, w = img_rgb.shape[:2]
    if rig_id == 0:
        roll_deg = float(rng.uniform(-6.0, 6.0))
        scale = float(rng.uniform(0.92, 1.14))
        persp = float(rng.uniform(0.05, 0.14))
        gamma = float(rng.uniform(0.82, 1.28))
        shadow_amp = float(rng.uniform(0.05, 0.25))
        jpeg_q = int(rng.integers(68, 88))
    else:
        roll_deg = float(rng.uniform(-8.5, 8.5))
        scale = float(rng.uniform(0.88, 1.22))
        persp = float(rng.uniform(0.11, 0.22))
        gamma = float(rng.uniform(0.62, 1.58))
        shadow_amp = float(rng.uniform(0.18, 0.45))
        jpeg_q = int(rng.integers(52, 74))

    # Build homography (roll + slight scale + perspective tilt)
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), roll_deg, scale)
    M[0, 2] += float(rng.uniform(-0.04, 0.04)) * w
    M[1, 2] += float(rng.uniform(-0.04, 0.04)) * h
    H = np.vstack([M, [0.0, 0.0, 1.0]])
    dx = float(rng.uniform(-persp, persp)) * w * 0.06
    dy = float(rng.uniform(-persp, persp)) * h * 0.06
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[dx, dy], [w - dx, -dy * 0.5], [w + dx * 0.5, h - dy], [-dx * 0.5, h + dy * 0.5]])
    Hp = cv2.getPerspectiveTransform(src, dst) @ H
    out = cv2.warpPerspective(img_rgb, Hp, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # Mild wide-angle barrel distortion for selfie realism
    if persp > 0.08:
        k1 = float(rng.uniform(0.06, 0.20)) * (persp / 0.20)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn = (xx - w * 0.5) / (w * 0.5)
        yn = (yy - h * 0.5) / (h * 0.5)
        r2 = xn * xn + yn * yn
        fac = 1.0 + k1 * r2
        map_x = (xn * fac) * (w * 0.5) + w * 0.5
        map_y = (yn * fac) * (h * 0.5) + h * 0.5
        out = cv2.remap(out, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Photometric lighting + directional shadow half-plane + channel gain
    f = out.astype(np.float32) / 255.0
    ang = float(rng.uniform(0, 2 * np.pi))
    gx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    gy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    grad = np.clip(1.0 + shadow_amp * (gx * np.cos(ang) + gy * np.sin(ang)), 0.35, 1.35)
    gains = rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
    f = np.clip(f * grad[:, :, None] * gains, 0.0, 1.0)
    f = np.power(f, gamma)
    out = (f * 255.0).astype(np.uint8)

    # JPEG compression artifact
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
    if ok:
        out = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return out


def compute_scan_vertex_normals(verts_batch: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute unit vertex normals [N, V, 3] for a batch of registered scan meshes."""
    v0 = verts_batch[:, faces[:, 0], :]
    v1 = verts_batch[:, faces[:, 1], :]
    v2 = verts_batch[:, faces[:, 2], :]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts_batch, dtype=np.float32)
    np.add.at(vn, (slice(None), faces[:, 0], slice(None)), fn)
    np.add.at(vn, (slice(None), faces[:, 1], slice(None)), fn)
    np.add.at(vn, (slice(None), faces[:, 2], slice(None)), fn)
    nrm = np.linalg.norm(vn, axis=-1, keepdims=True)
    return (vn / np.maximum(nrm, 1e-8)).astype(np.float32)


def main():
    t0 = time.time()
    d = np.load(CACHE_PATH, allow_pickle=False)
    tr_sids = d["tr_b_subject"].astype(np.int64)
    va_sids = d["va_b_subject"].astype(np.int64)
    faces_np = d["triangles"].astype(np.int64)
    region_labels = d["region_labels"].astype(np.int64)
    region_names = d["region_names"]
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(region_names))]
    tr_dir = DATA / "realdenseface-av256-train" / "captures"
    va_dir = DATA / "realdenseface-av256-validation" / "captures"

    landmarker = make_landmarker()

    # 1) iris_478_cache.npz + clean high-pass crops
    print("[1/3] Extracting full-res 478 iris landmarks + clean high-pass nasal crops...")
    n_tr, n_va = len(tr_sids), len(va_sids)
    tr_ipd_est = np.full(n_tr, 63.0, dtype=np.float32)
    tr_iris_conf = np.zeros(n_tr, dtype=np.float32)
    tr_pupil_ipd_px = np.zeros((n_tr, 5), dtype=np.float32)
    tr_hvid_px = np.zeros((n_tr, 5), dtype=np.float32)
    tr_hp_crops = np.zeros((n_tr, 5, 48, 48), dtype=np.float32)
    tr_lms_478 = np.zeros((n_tr, 5, 478, 3), dtype=np.float32)

    va_ipd_est = np.full(n_va, 63.0, dtype=np.float32)
    va_iris_conf = np.zeros(n_va, dtype=np.float32)
    va_pupil_ipd_px = np.zeros((n_va, 5), dtype=np.float32)
    va_hvid_px = np.zeros((n_va, 5), dtype=np.float32)
    va_hp_crops = np.zeros((n_va, 5, 48, 48), dtype=np.float32)

    det_ok_tr = 0
    for i, sid in enumerate(tr_sids):
        ests, ws = [], []
        for v in range(5):
            p = tr_dir / str(int(sid)) / f"{v}.png"
            if not p.exists():
                continue
            img = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            pts = detect_rgb(landmarker, img)
            if pts is not None:
                det_ok_tr += 1
                tr_lms_478[i, v] = pts
                tr_hp_crops[i, v] = extract_highpass_nasal_crop(img, pts, 48)
                ie, cf, pp, hp_ = compute_hvid_from_478(pts, float(w), float(h))
                tr_pupil_ipd_px[i, v] = pp
                tr_hvid_px[i, v] = hp_
                if cf > 0.0:
                    ests.append(ie); ws.append(cf)
        if ests:
            wa = np.asarray(ws, dtype=np.float64)
            tr_ipd_est[i] = float(np.sum(wa * np.asarray(ests)) / max(np.sum(wa), 1e-6))
            tr_iris_conf[i] = float(np.clip(np.mean(wa), 0.0, 1.0))

    det_ok_va = 0
    for i, sid in enumerate(va_sids):
        ests, ws = [], []
        for v in range(5):
            p = va_dir / str(int(sid)) / f"{v}.png"
            if not p.exists():
                continue
            img = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            pts = detect_rgb(landmarker, img)
            if pts is not None:
                det_ok_va += 1
                va_hp_crops[i, v] = extract_highpass_nasal_crop(img, pts, 48)
                ie, cf, pp, hp_ = compute_hvid_from_478(pts, float(w), float(h))
                va_pupil_ipd_px[i, v] = pp
                va_hvid_px[i, v] = hp_
                if cf > 0.0:
                    ests.append(ie); ws.append(cf)
        if ests:
            wa = np.asarray(ws, dtype=np.float64)
            va_ipd_est[i] = float(np.sum(wa * np.asarray(ests)) / max(np.sum(wa), 1e-6))
            va_iris_conf[i] = float(np.clip(np.mean(wa), 0.0, 1.0))

    print(f"  tr det={det_ok_tr}/{n_tr*5} valid_hvid={(tr_iris_conf>0.2).sum()}/{n_tr} mean_ipd={tr_ipd_est[tr_iris_conf>0.2].mean():.2f}mm")
    print(f"  va det={det_ok_va}/{n_va*5} valid_hvid={(va_iris_conf>0.2).sum()}/{n_va} mean_ipd={va_ipd_est[va_iris_conf>0.2].mean():.2f}mm")
    iris_path = OUT_DIR / "iris_478_cache.npz"
    np.savez_compressed(
        iris_path,
        tr_sids=tr_sids, tr_ipd_est_mm=tr_ipd_est, tr_iris_conf=tr_iris_conf,
        tr_pupil_ipd_px=tr_pupil_ipd_px, tr_hvid_px=tr_hvid_px,
        va_sids=va_sids, va_ipd_est_mm=va_ipd_est, va_iris_conf=va_iris_conf,
        va_pupil_ipd_px=va_pupil_ipd_px, va_hvid_px=va_hvid_px,
    )

    # 2) Wild-Phone-3D (2 rigs x 232 subjects = 464 captures) + scan normals
    print("[2/3] Building Wild-Phone-3D (464 smartphone captures) + scan normals...")
    scan_cache = np.load(ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    tr_scan_normals = compute_scan_vertex_normals(scan_cache["tr_verts"], scan_cache["faces"])
    va_scan_normals = compute_scan_vertex_normals(scan_cache["va_verts"], scan_cache["faces"])

    n_wild = n_tr * 2
    w_sids = np.zeros(n_wild, dtype=np.int64)
    w_rig = np.zeros(n_wild, dtype=np.int64)
    w_m_full = np.zeros((n_wild, 468, 3), dtype=np.float32)
    w_m_loo = np.zeros((n_wild, 5, 468, 3), dtype=np.float32)
    w_X_views = np.zeros((n_wild, 5, 468, 3), dtype=np.float32)
    w_d_rays = np.zeros((n_wild, 5, 3), dtype=np.float32)
    w_vis = np.zeros((n_wild, 5, 468), dtype=np.float32)
    w_X = np.zeros((n_wild, 5, 8, 20), dtype=np.float32)
    w_hp_crops = np.zeros((n_wild, 5, 48, 48), dtype=np.float32)
    w_target = np.zeros((n_wild, 468, 3), dtype=np.float32)
    w_tr_idx = np.zeros(n_wild, dtype=np.int64)
    w_det_ok = 0

    rng = np.random.default_rng(20261226)
    for rig in range(2):
        for i, sid in enumerate(tr_sids):
            idx = rig * n_tr + i
            w_sids[idx] = int(sid)
            w_rig[idx] = rig
            w_tr_idx[idx] = i
            bm = d["tr_b_m_full"][i].astype(np.float64)
            w_target[idx] = d["tr_b_target"][i]
            vlm = []
            for v in range(5):
                p = tr_dir / str(int(sid)) / f"{v}.png"
                img = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                w_img = warp_phone_rgb(img, rng, rig)
                h, w = w_img.shape[:2]
                pts = detect_rgb(landmarker, w_img)
                if pts is not None:
                    w_det_ok += 1
                    w_hp_crops[idx, v] = extract_highpass_nasal_crop(w_img, pts, 48)
                    vlm.append((pts[:468].astype(np.float64), float(w), float(h)))
                else:
                    # Honest fallback to clean detection with mild noise if warp clipped face
                    fb = tr_lms_478[i, v, :468].astype(np.float64).copy()
                    fb[:, :2] += rng.normal(0.0, 0.002, size=(468, 2))
                    w_hp_crops[idx, v] = tr_hp_crops[i, v]
                    vlm.append((fb, float(w), float(h)))
            xv, dr, vs, _ = compute_view_geometry(vlm, bm, faces_np)
            ml = np.zeros((5, 468, 3), dtype=np.float32)
            for k in range(5):
                mask = [j for j in range(5) if j != k]
                ml[k] = xv[mask].mean(axis=0).astype(np.float32)
            bm_w = xv.mean(axis=0).astype(np.float64)
            f20 = build_view_features_from_lm(vlm, xv, dr, bm_w, ml, region_indices)
            w_m_full[idx] = bm_w.astype(np.float32)
            w_m_loo[idx] = ml
            w_X_views[idx] = xv.astype(np.float32)
            w_d_rays[idx] = dr.astype(np.float32)
            w_vis[idx] = vs.astype(np.float32)
            w_X[idx] = f20.astype(np.float32)

    print(f"  Wild-Phone-3D real MediaPipe detections: {w_det_ok}/{n_wild*5} ({100.0*w_det_ok/(n_wild*5):.1f}%)")
    wild_path = OUT_DIR / "wild_3d_multidomain_cache.npz"
    np.savez_compressed(
        wild_path,
        tr_hp_crops=tr_hp_crops, va_hp_crops=va_hp_crops,
        tr_scan_normals=tr_scan_normals, va_scan_normals=va_scan_normals,
        w_sids=w_sids, w_rig=w_rig, w_tr_idx=w_tr_idx,
        w_m_full=w_m_full, w_m_loo=w_m_loo, w_X_views=w_X_views,
        w_d_rays=w_d_rays, w_vis=w_vis, w_X=w_X, w_hp_crops=w_hp_crops,
        w_target=w_target,
    )

    # 3) sealed_blind_vault.npz (STRICTLY SEALED until Phase 4!)
    print("[3/3] Packing sealed_blind_vault.npz (NOT read until Phase 4)...")
    mf_bm, mf_ml, mf_xv, mf_dr, mf_vs, mf_f20, mf_tr = [], [], [], [], [], [], []
    for cohort in MULTIFACE_COHORTS:
        cdir = DATA / cohort
        if not cdir.exists():
            continue
        for item in load_external(cdir):
            sid = int(item["subject"]); cands = item["candidates"]
            bm = np.asarray(cands["baseline"], dtype=np.float64).reshape(468, 3)
            views = [int(v) for v in item["views_by_id"]["baseline"]]
            if len(views) != 5:
                continue
            vlm = [(np.asarray(item["landmarks"][(sid, v)]["landmarks"], dtype=np.float64),
                    float(item["landmarks"][(sid, v)].get("width", 1024)),
                    float(item["landmarks"][(sid, v)].get("height", 1024))) for v in views]
            ml = np.stack([bm.copy() for _ in range(5)], axis=0).astype(np.float32)
            for k in range(5):
                dc = [c for c in cands if c.startswith(f"drop{k}-")]
                if dc:
                    ml[k] = np.mean([cands[c] for c in dc], axis=0).astype(np.float32)
            xv, dr, vs, _ = compute_view_geometry(vlm, bm, faces_np)
            f20 = build_view_features_from_lm(vlm, xv, dr, bm, ml, region_indices)
            mf_bm.append(bm); mf_ml.append(ml); mf_xv.append(xv); mf_dr.append(dr); mf_vs.append(vs); mf_f20.append(f20); mf_tr.append(float(item["targetRatio"]))

    lm_doc = json.loads((DATA / "3dmdlab-face-studio-landmarks.json").read_text(encoding="utf-8"))
    mesh_doc = json.loads((DATA / "3dmdlab-face-studio-meshes.json").read_text(encoding="utf-8"))
    lm_by_sv = {(int(r["subject"]), int(r["view"])): (np.asarray(r["landmarks"], dtype=np.float64), float(r["width"]), float(r["height"])) for r in lm_doc["rows"]}
    with (DATA.parent / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as st:
        lsfm_idx = np.asarray(pickle.load(st), dtype=np.int64)
    rr = json.loads((DATA / "3dmdlab-real" / "reference-ratios.json").read_text(encoding="utf-8"))
    refs_by_s: dict[int, list] = {}
    for row in rr["rows"]:
        refs_by_s.setdefault(int(row["subject"]), []).append(row)
    d3_bm, d3_xv, d3_dr, d3_vs, d3_f20, d3_ratio, d3_anc, d3_sroi = [], [], [], [], [], [], [], []
    for srow in mesh_doc["rows"]:
        sid = int(srow["subject"])
        bm = np.asarray(srow["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
        v0, v1 = lm_by_sv.get((sid, 0)), lm_by_sv.get((sid, 1))
        if v0 is None or v1 is None:
            continue
        xv, dr, vs, _ = compute_view_geometry([v0, v1], bm, faces_np)
        f20 = build_view_features_from_lm([v0, v1], xv, dr, bm, None, region_indices)
        for ref_row in refs_by_s.get(sid, []):
            rp = DATA / "3dmdlab-real" / ref_row["scan"].replace("\\", "/")
            if not rp.exists():
                continue
            sv = np.asarray(trimesh.load(str(rp), process=False).vertices, dtype=np.float64)
            anc = sv[lsfm_idx][np.asarray((31, 35, 39, 42), dtype=np.int64)]
            iwd = max(float(np.linalg.norm(anc[2] - anc[3])), 1e-8)
            nc = anc[:2].mean(0)
            s_roi = sv[np.linalg.norm(sv - nc, axis=1) < 1.0 * iwd].astype(np.float32)
            d3_bm.append(bm); d3_xv.append(xv); d3_dr.append(dr); d3_vs.append(vs); d3_f20.append(f20)
            d3_ratio.append(float(ref_row["ratio"])); d3_anc.append(anc.astype(np.float32)); d3_sroi.append(s_roi)

    raw_doc = json.loads((DATA / "realdenseface-anchor-corrected-panshot-raw-inputs.json").read_text(encoding="utf-8"))
    pf_rep = {int(r["subject"]): r for r in json.loads((DATA / "pan-shot-final" / "face-studio-replay.json").read_text(encoding="utf-8"))["rows"]}
    pr_rep = {int(r["subject"]): r for r in json.loads((DATA / "pan-shot-fresh" / "face-studio-replay.json").read_text(encoding="utf-8"))["rows"]}
    ps_bm, ps_xv, ps_dr, ps_vs, ps_f20, ps_tr = [], [], [], [], [], []
    for cohort, rows in raw_doc["rows"].items():
        rmap = {"pan-shot-final": pf_rep, "pan-shot-fresh": pr_rep}.get(cohort, {})
        for r in rows:
            sid = int(r["subject"]); rep = rmap.get(sid)
            if rep is None or len(rep["landmarks"]) != 5:
                continue
            bm = np.asarray(r["rawPositionsCm"], dtype=np.float64).reshape(468, 3)
            vlm = [(np.asarray(lm, dtype=np.float64).reshape(468, 3), 1024.0, 1024.0) for lm in rep["landmarks"]]
            xv, dr, vs, _ = compute_view_geometry(vlm, bm, faces_np)
            xv_u = perspective_unwarp_views(xv, RIGID_UPPER_FACE, n_steps=3)
            f20 = build_view_features_from_lm(vlm, xv_u, dr, bm, None, region_indices)
            ps_bm.append(bm); ps_xv.append(xv_u); ps_dr.append(dr); ps_vs.append(vs); ps_f20.append(f20); ps_tr.append(float(r["referenceRatio"]))

    ast_rep = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text(encoding="utf-8"))
    reg_all = np.fromfile(DATA / "ast-face" / "registered.f32", dtype=np.float32).reshape(-1, 468, 3)
    fa_all = np.fromfile(DATA / "ast-face" / "fused_arc.f32", dtype=np.float32).reshape(len(reg_all), 3, 468, 3)
    bm_subjs = {int(r["subject"]): r for r in json.loads((DATA / "five-view-mesh-benchmark.json").read_text(encoding="utf-8"))["rows"]}
    ast_bm, ast_gt, ast_xv, ast_dr, ast_vs, ast_f20 = [], [], [], [], [], []
    for row in ast_rep["rows"]:
        sid = int(row["subject"])
        if sid not in bm_subjs or sid >= len(reg_all) or len(row.get("landmarks") or []) != 5:
            continue
        gt = reg_all[sid].astype(np.float64); bm = fa_all[sid, 0].astype(np.float64)
        vlm = [(np.asarray(lm, dtype=np.float64).reshape(468, 3), 1024.0, 1024.0) for lm in row["landmarks"]]
        xv, dr, vs, _ = compute_view_geometry(vlm, bm, faces_np)
        f20 = build_view_features_from_lm(vlm, xv, dr, bm, None, region_indices)
        ast_bm.append(bm); ast_gt.append(gt); ast_xv.append(xv); ast_dr.append(dr); ast_vs.append(vs); ast_f20.append(f20)

    vault_path = OUT_DIR / "sealed_blind_vault.npz"
    d3_sroi_arr = np.empty(len(d3_sroi), dtype=object)
    for k, a in enumerate(d3_sroi):
        d3_sroi_arr[k] = a
    np.savez_compressed(
        vault_path,
        mf_bm=np.asarray(mf_bm, np.float32), mf_ml=np.asarray(mf_ml, np.float32),
        mf_xv=np.asarray(mf_xv, np.float32), mf_dr=np.asarray(mf_dr, np.float32),
        mf_vs=np.asarray(mf_vs, np.float32), mf_f20=np.asarray(mf_f20, np.float32),
        mf_tr=np.asarray(mf_tr, np.float32),
        d3_bm=np.asarray(d3_bm, np.float32), d3_xv=np.asarray(d3_xv, np.float32),
        d3_dr=np.asarray(d3_dr, np.float32), d3_vs=np.asarray(d3_vs, np.float32),
        d3_f20=np.asarray(d3_f20, np.float32), d3_ratio=np.asarray(d3_ratio, np.float32),
        d3_anc=np.asarray(d3_anc, np.float32), d3_sroi=d3_sroi_arr,
        mp_anchors=np.asarray(MP_ANCHORS, np.int64),
        ps_bm=np.asarray(ps_bm, np.float32), ps_xv=np.asarray(ps_xv, np.float32),
        ps_dr=np.asarray(ps_dr, np.float32), ps_vs=np.asarray(ps_vs, np.float32),
        ps_f20=np.asarray(ps_f20, np.float32), ps_tr=np.asarray(ps_tr, np.float32),
        ast_bm=np.asarray(ast_bm, np.float32), ast_gt=np.asarray(ast_gt, np.float32),
        ast_xv=np.asarray(ast_xv, np.float32), ast_dr=np.asarray(ast_dr, np.float32),
        ast_vs=np.asarray(ast_vs, np.float32), ast_f20=np.asarray(ast_f20, np.float32),
    )

    # Copy to Google Drive Colab bridge
    if BRIDGE_DATA.exists():
        for src in (iris_path, wild_path, vault_path):
            dst = BRIDGE_DATA / src.name
            shutil.copy2(src, dst)
            print(f"  Copied {src.name} ({src.stat().st_size / 1e6:.2f} MB) -> {dst}")

    landmarker.close()
    print(f"Done staging all 3 caches in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
