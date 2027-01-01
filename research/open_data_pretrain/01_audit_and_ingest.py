"""Stage 1 — Commercial-Safe Open-Data Quality Audit & Fast Ingestion Cache.

STRICT LICENSE FIREWALL:
  - Training caches ONLY from research-data/commercial_open_datasets/ (Apache-2.0, CC0-1.0, CC-BY-4.0)
    and research-data/4dmaja-synthetic/.
  - NEVER touches sealed_blind_vault.npz, Texas 3DFRD, or now_benchmark (eval-only in Stage 3).
"""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import trimesh

REPO_ROOT = Path(r"d:\chom\face-studio")
OPEN_ROOT = REPO_ROOT / "research-data" / "commercial_open_datasets"
M4_ROOT = REPO_ROOT / "research-data" / "4dmaja-synthetic" / "extracted" / "4DMaja_synthetic"
OUT_DIR = REPO_ROOT / "artifacts" / "open_data_pretrain"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_pts_file(path: Path) -> np.ndarray:
    pts = []
    in_pts = False
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s == "{":
            in_pts = True
            continue
        if s == "}":
            break
        if in_pts and s:
            parts = s.split()
            if len(parts) >= 2:
                pts.append([float(parts[0]), float(parts[1])])
    return np.asarray(pts, dtype=np.float32)


def audit_4dmaja() -> dict[str, Any]:
    t0 = time.perf_counter()
    gt_dir = M4_ROOT / "Ground_Truth"
    fl_dir = M4_ROOT / "Frames_and_Landmarks"
    objs = sorted(gt_dir.glob("*.obj"))
    sample_stats = []
    for p in objs[:5]:
        mesh = trimesh.load(p, process=False, force="mesh")
        bb_min, bb_max = mesh.bounds
        ext = bb_max - bb_min
        pts_path = fl_dir / f"{p.stem}.pts"
        lm = parse_pts_file(pts_path) if pts_path.exists() else np.zeros((0, 2), dtype=np.float32)
        sample_stats.append({
            "name": p.name,
            "n_verts": int(len(mesh.vertices)),
            "n_faces": int(len(mesh.faces)),
            "extent": [round(float(x), 4) for x in ext],
            "bounds_min": [round(float(x), 4) for x in bb_min],
            "bounds_max": [round(float(x), 4) for x in bb_max],
            "n_landmarks_2d": int(len(lm)),
        })
    # Build lightweight landmark + frame index for Stage 2 & Stage 3 (split 352 train / 88 eval)
    all_stems = [p.stem for p in objs]
    all_lms = []
    valid_stems = []
    for stem in all_stems:
        pp = fl_dir / f"{stem}.pts"
        if pp.exists():
            lm = parse_pts_file(pp)
            if len(lm) >= 60:
                all_lms.append(lm)
                valid_stems.append(stem)
    lm_arr = np.stack(all_lms, axis=0).astype(np.float32) if all_lms else np.zeros((0, 0, 2), dtype=np.float32)
    np.savez_compressed(
        OUT_DIR / "m4dmaja_index.npz",
        stems=np.asarray(valid_stems),
        landmarks_2d=lm_arr,
        train_count=np.asarray([int(len(valid_stems) * 0.8)], dtype=np.int64),
    )
    return {
        "n_objs": len(objs),
        "n_valid_pairs": len(valid_stems),
        "n_train": int(len(valid_stems) * 0.8),
        "n_eval": len(valid_stems) - int(len(valid_stems) * 0.8),
        "landmark_shape": list(lm_arr.shape),
        "samples": sample_stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def audit_and_extract_hsrd100() -> dict[str, Any]:
    t0 = time.perf_counter()
    idx = json.loads((OPEN_ROOT / "datasets_index.json").read_text(encoding="utf-8"))
    scans_meta = idx["datasets"]["hsrd100_lod2_ccby4"]["scans"]
    head_clouds = []
    head_normals = []
    sids = []
    details = []
    rng = np.random.default_rng(42)

    for entry in scans_meta:
        zp = Path(entry["scan_zip"])
        sid = entry["subject_id"]
        with zipfile.ZipFile(zp) as zf:
            obj_names = [n for n in zf.namelist() if n.lower().endswith(".obj")]
            if not obj_names:
                continue
            raw_obj = zf.read(obj_names[0])
            mesh = trimesh.load(io.BytesIO(raw_obj), file_type="obj", process=False, force="mesh")
            verts = np.asarray(mesh.vertices, dtype=np.float32)
            norms = np.asarray(mesh.vertex_normals, dtype=np.float32)
            bb_min, bb_max = verts.min(axis=0), verts.max(axis=0)
            ext = bb_max - bb_min
            # Identify vertical axis (largest extent) and extract top 16% as head crop
            up_ax = int(np.argmax(ext))
            h_min, h_max = float(bb_min[up_ax]), float(bb_max[up_ax])
            head_thr = h_max - 0.16 * (h_max - h_min)
            h_mask = verts[:, up_ax] >= head_thr
            hv = verts[h_mask]
            hn = norms[h_mask]
            # Normalize to cm centered at head centroid (detect meters vs mm)
            span = float(ext[up_ax])
            scale_to_cm = 100.0 if span < 4.0 else (0.1 if span > 400.0 else 1.0)
            hv_cm = (hv - hv.mean(axis=0, keepdims=True)) * scale_to_cm
            # Subsample/pad to 5,023 vertices for uniform dense storage
            if len(hv_cm) >= 5023:
                sel = rng.choice(len(hv_cm), size=5023, replace=False)
            else:
                sel = rng.choice(len(hv_cm), size=5023, replace=True)
            head_clouds.append(hv_cm[sel])
            head_normals.append(hn[sel])
            sids.append(sid)
            details.append({
                "subject_id": sid,
                "n_body_verts": int(len(verts)),
                "n_body_faces": int(len(mesh.faces)),
                "body_height_raw": round(span, 4),
                "up_axis": up_ax,
                "scale_to_cm": scale_to_cm,
                "n_head_verts": int(len(hv)),
                "head_extent_cm": [round(float(x), 2) for x in (hv_cm.max(0) - hv_cm.min(0))],
            })

    np.savez_compressed(
        OUT_DIR / "hsrd100_heads.npz",
        sids=np.asarray(sids),
        head_verts_cm=np.stack(head_clouds, axis=0).astype(np.float32),
        head_normals=np.stack(head_normals, axis=0).astype(np.float32),
    )
    return {
        "n_scans": len(sids),
        "saved": "artifacts/open_data_pretrain/hsrd100_heads.npz",
        "details": details,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def extract_face_depth_3d(sz: int = 64) -> dict[str, Any]:
    """Stream all 10 Apache-2.0 parquet shards -> compact 64x64 RGB + Depth + Normal cache."""
    t0 = time.perf_counter()
    idx = json.loads((OPEN_ROOT / "datasets_index.json").read_text(encoding="utf-8"))
    datasets = ["face_depth_3d_apache2", "male_face_depth_3d_apache2", "female_face_depth_3d_apache2"]
    all_rgb_feats = []
    all_normals = []
    all_curv = []
    all_valid = []
    all_src = []
    stats_per_ds: dict[str, Any] = {}

    for ds_id, ds_name in enumerate(datasets):
        shards = idx["datasets"][ds_name]["parquet_shards"]
        ds_count = 0
        ds_skipped = 0
        sample_dims = None
        for sp in shards:
            pf = pq.ParquetFile(sp)
            for rg_idx in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg_idx, columns=["image", "output_mask"])
                imgs = tbl.column("image").to_pylist()
                depths = tbl.column("output_mask").to_pylist()
                for im_obj, dp_obj in zip(imgs, depths):
                    try:
                        im_b = im_obj["bytes"]
                        dp_b = dp_obj["bytes"]
                        im_pil = Image.open(io.BytesIO(im_b)).convert("RGB")
                        dp_pil = Image.open(io.BytesIO(dp_b))
                        if sample_dims is None:
                            sample_dims = {"rgb": list(im_pil.size), "depth": list(dp_pil.size), "depth_mode": dp_pil.mode}
                        # Convert depth to float32 [0, 1]
                        dp_raw = np.asarray(dp_pil.resize((sz, sz), Image.BILINEAR), dtype=np.float32)
                        if dp_raw.ndim == 3:
                            dp_raw = dp_raw.mean(axis=-1)
                        d_min, d_max = float(dp_raw.min()), float(dp_raw.max())
                        if d_max - d_min < 1e-4:
                            ds_skipped += 1
                            continue
                        dp_n = (dp_raw - d_min) / (d_max - d_min)
                        valid = (dp_n > 0.04).astype(np.float32)
                        if valid.mean() < 0.25:
                            ds_skipped += 1
                            continue

                        # Resize RGB to sz x sz & compute lighting-invariant Weber luminance + Sobel (gx, gy)
                        rgb_arr = np.asarray(im_pil.resize((sz, sz), Image.BILINEAR), dtype=np.float32) / 255.0
                        luma = 0.299 * rgb_arr[..., 0] + 0.587 * rgb_arr[..., 1] + 0.114 * rgb_arr[..., 2]
                        gx = np.zeros_like(luma); gy = np.zeros_like(luma)
                        gx[:, 1:-1] = 0.5 * (luma[:, 2:] - luma[:, :-2])
                        gy[1:-1, :] = 0.5 * (luma[2:, :] - luma[:-2, :])
                        gmag = np.sqrt(gx * gx + gy * gy + 1e-8)
                        # Depth gradients -> surface normals (nx, ny, nz)
                        dzdx = np.zeros_like(dp_n); dzdy = np.zeros_like(dp_n)
                        dzdx[:, 1:-1] = 0.5 * (dp_n[:, 2:] - dp_n[:, :-2]) * 18.0
                        dzdy[1:-1, :] = 0.5 * (dp_n[2:, :] - dp_n[:-2, :]) * 18.0
                        nx = -dzdx; ny = -dzdy; nz = np.ones_like(dp_n)
                        nl = np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
                        nrm = np.stack([nx / nl, ny / nl, nz / nl], axis=-1).astype(np.float16)
                        # Depth Laplacian curvature proxy
                        curv = np.zeros_like(dp_n)
                        curv[1:-1, 1:-1] = (
                            dp_n[:-2, 1:-1] + dp_n[2:, 1:-1] + dp_n[1:-1, :-2] + dp_n[1:-1, 2:] - 4.0 * dp_n[1:-1, 1:-1]
                        ) * 10.0

                        # Store compact 4-ch feature map: [luma, gx, gy, gmag] in float16
                        feat = np.stack([luma, gx, gy, gmag], axis=-1).astype(np.float16)
                        all_rgb_feats.append(feat)
                        all_normals.append(nrm)
                        all_curv.append(curv.astype(np.float16))
                        all_valid.append(valid.astype(np.uint8))
                        all_src.append(ds_id)
                        ds_count += 1
                    except Exception:
                        ds_skipped += 1
        stats_per_ds[ds_name] = {"rows_ingested": ds_count, "rows_skipped": ds_skipped, "sample_dims": sample_dims}
        print(f"  [Face-Depth-3D] {ds_name}: ingested={ds_count}, skipped={ds_skipped}, sample={sample_dims}")

    out_path = OUT_DIR / "face_depth_3d_cache.npz"
    np.savez_compressed(
        out_path,
        rgb_feats=np.stack(all_rgb_feats, axis=0),
        normals=np.stack(all_normals, axis=0),
        curvature=np.stack(all_curv, axis=0),
        valid_mask=np.stack(all_valid, axis=0),
        source_id=np.asarray(all_src, dtype=np.uint8),
    )
    return {
        "total_ingested": len(all_src),
        "cache_path": str(out_path),
        "cache_mb": round(out_path.stat().st_size / 1048576, 2),
        "per_dataset": stats_per_ds,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def pilot_audit_triposr_7z() -> dict[str, Any]:
    """Audit a small pilot (20 heads) from triposr_6748_heads_cc0 via Windows bsdtar without 7GB unpack."""
    t0 = time.perf_counter()
    arc = OPEN_ROOT / "triposr_6748_heads_cc0" / "thispersondoesnotexist_to_triposr_ply.7z"
    if not arc.exists():
        return {"status": "missing"}
    # List first 20 ply files
    proc = subprocess.run(["tar", "-tf", str(arc)], capture_output=True, text=True, timeout=60)
    ply_names = [line.strip() for line in proc.stdout.splitlines() if line.strip().lower().endswith(".ply")]
    pilot_names = ply_names[:16]
    tmp_dir = Path(tempfile.mkdtemp(prefix="triposr_pilot_"))
    stats = []
    try:
        # Extract only the first 16 entries (fast check)
        cmd = ["tar", "-xf", str(arc), "-C", str(tmp_dir)] + pilot_names
        ep = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        for rel in pilot_names:
            fp = tmp_dir / rel
            if not fp.exists():
                continue
            try:
                m = trimesh.load(fp, process=False, force="mesh")
                bb_min, bb_max = m.bounds
                stats.append({
                    "name": Path(rel).name,
                    "n_verts": int(len(m.vertices)),
                    "n_faces": int(len(m.faces)),
                    "is_watertight": bool(m.is_watertight),
                    "extent": [round(float(x), 4) for x in (bb_max - bb_min)],
                })
            except Exception as exc:
                stats.append({"name": Path(rel).name, "error": str(exc)})
        extract_ok = ep.returncode == 0
    except subprocess.TimeoutExpired:
        extract_ok = False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return {
        "total_ply_in_archive": len(ply_names),
        "pilot_extract_ok": extract_ok,
        "n_pilot_loaded": len([s for s in stats if "n_verts" in s]),
        "sample_meshes": stats[:8],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    t_all = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    print(f"[Stage 1 Audit & Ingest] ({started})")
    print("  1) Auditing 4DMaja-synthetic...")
    m4 = audit_4dmaja()
    print(f"     -> {m4['n_valid_pairs']} valid pairs ({m4['n_train']} train / {m4['n_eval']} eval) in {m4['elapsed_s']}s")

    print("  2) Auditing & extracting HSRD-100 real human scans (CC-BY-4.0)...")
    hsrd = audit_and_extract_hsrd100()
    print(f"     -> {hsrd['n_scans']} real human head clouds saved in {hsrd['elapsed_s']}s")

    print("  3) Streaming & extracting Face-Depth-3D (Apache-2.0, 10 shards)...")
    fd3d = extract_face_depth_3d(sz=64)
    print(f"     -> {fd3d['total_ingested']} RGB+Depth+Normal pairs ({fd3d['cache_mb']} MB) in {fd3d['elapsed_s']}s")

    print("  4) Pilot-auditing triposr_6748_heads_cc0 (CC0-1.0, bsdtar)...")
    tsr = pilot_audit_triposr_7z()
    print(f"     -> {tsr['total_ply_in_archive']} PLY entries, pilot_ok={tsr['pilot_extract_ok']}, loaded={tsr['n_pilot_loaded']} in {tsr['elapsed_s']}s")

    report = {
        "created_utc": started,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "license_firewall": "commercial-safe-only (Apache-2.0, CC0-1.0, CC-BY-4.0, MIT); NoW eval-only; sealed_blind_vault untouched; Texas 3DFRD excluded",
        "m4dmaja": m4,
        "hsrd100": hsrd,
        "face_depth_3d": fd3d,
        "triposr_6748_pilot": tsr,
    }
    (OUT_DIR / "stage1_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Stage 1 Complete] Saved {OUT_DIR / 'stage1_audit.json'} in {report['elapsed_s']}s")


if __name__ == "__main__":
    main()
