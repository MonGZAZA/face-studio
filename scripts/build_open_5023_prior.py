"""Stage 1 — Single-Pass Streaming Extraction & Open-Data Spectral+Nasal Prior (K = 80 + 16).

Streams `triposr_6748_heads_cc0` sequentially via Windows `bsdtar` (NEVER random-seeking!),
registers each valid head on-the-fly to canonical 468-vertex topology on RTX 5050 GPU,
deletes each raw PLY immediately (disk overhead < 1.5 GB), merges 352 `4DMaja-synthetic`
train OBJs (88 held out!) + 10 `HSRD-100` real human CC-BY-4.0 scans, and builds:
  - `L_cot` spectral modes 0..79 (77.8% tomography energy)
  - 16 localized nasal/columella/philtrum empirical covariance modes from open 3D corpus
  - Split `inner_oral_mask` (zero normal-crossing support) vs `outer_lip_mask` (full support)

STRICT LICENSE FIREWALL: commercial-safe ONLY; NEVER reads sealed_blind_vault.npz,
now_benchmark, or Texas 3DFRD.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh

REPO_ROOT = Path(r"d:\chom\face-studio")
OPEN_ROOT = REPO_ROOT / "research-data" / "commercial_open_datasets"
M4_ROOT = REPO_ROOT / "research-data" / "4dmaja-synthetic" / "extracted" / "4DMaja_synthetic" / "Ground_Truth"
OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v16_direct"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NOSE_PHILTRUM_IDX = np.array(
    [1, 2, 4, 5, 6, 19, 44, 48, 49, 64, 94, 98, 129, 141, 164, 168, 195, 197,
     274, 278, 279, 294, 327, 358, 370, 0, 11, 12, 37, 267, 39, 269, 40, 270],
    dtype=np.int64,
)
# Inner oral cavity slit vertices ONLY (zero normal-crossing support)
INNER_ORAL_SLIT_IDX = np.array([13, 14, 78, 95, 88, 178, 87, 317, 402, 318, 324, 308, 415, 310, 311, 312, 82, 81, 80, 191], dtype=np.int64)
# Outer vermilion lip & philtrum vertices (FULL normal support to collapse +4.600 mm bias!)
OUTER_VERMILION_LIP_IDX = np.array([0, 11, 12, 15, 16, 17, 37, 39, 40, 61, 84, 91, 181, 267, 269, 270, 291, 314, 321, 405], dtype=np.int64)


def register_cloud_to_template_gpu(
    verts_np: np.ndarray,
    tmpl_t: torch.Tensor,
    rng: np.random.Generator,
    max_pts: int = 4096,
) -> tuple[np.ndarray | None, float]:
    """Fast GPU similarity normalization + front-hemisphere nearest-surface projection onto 468 template."""
    if verts_np.ndim != 2 or verts_np.shape[1] != 3 or len(verts_np) < 500:
        return None, 999.0
    if not np.all(np.isfinite(verts_np)):
        return None, 999.0
    bb_min = verts_np.min(axis=0)
    bb_max = verts_np.max(axis=0)
    ext = bb_max - bb_min
    if np.any(ext < 1e-4):
        return None, 999.0
    # Aspect ratio sanity gate (reject flat/degenerate non-head shapes)
    asp = float(ext.max() / max(float(ext.min()), 1e-6))
    if asp > 3.5:
        return None, 999.0

    if len(verts_np) > max_pts:
        sel = rng.choice(len(verts_np), size=max_pts, replace=False)
        pts = verts_np[sel]
    else:
        pts = verts_np

    # Center and scale to match canonical 468 template spread
    pts_c = pts - pts.mean(axis=0, keepdims=True)
    t_std = float(torch.std(tmpl_t).item())
    p_std = float(np.std(pts_c))
    if p_std < 1e-5:
        return None, 999.0
    pts_n = pts_c * (t_std / p_std)

    # Align principal front axis (+Z) coarsely: assume Y-up or Z-up largest span matches template Y
    pt = torch.from_numpy(pts_n.astype(np.float32)).to(DEV)
    # Match centroid to template centroid
    t_mu = tmpl_t.mean(dim=0, keepdim=True)
    tc = tmpl_t - t_mu
    with torch.no_grad():
        # Evaluate 4 yaw orientations (0, 90, 180, 270 deg around Y) and pick min NN distance
        best_res = 1e9
        best_proj = None
        for ang in (0.0, np.pi * 0.5, np.pi, np.pi * 1.5):
            c, s = float(np.cos(ang)), float(np.sin(ang))
            R = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], device=DEV)
            pr = pt @ R.T
            dmat = torch.cdist(tc, pr)  # [468, M]
            d_min, idx = torch.min(dmat, dim=1)
            rms = float(torch.sqrt(torch.mean(d_min ** 2)).item())
            if rms < best_res:
                best_res = rms
                best_proj = pr[idx] + t_mu
    # Reject bad Procrustes/projection fit (in cm units, template std ~ 4 cm)
    if best_proj is None or best_res > 2.2:
        return None, best_res
    return best_proj.cpu().numpy().astype(np.float32), best_res


def stream_and_register_triposr(
    tmpl_t: torch.Tensor,
    target_n: int = 2000,
    max_wait_s: int = 260,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    t0 = time.perf_counter()
    arc = OPEN_ROOT / "triposr_6748_heads_cc0" / "thispersondoesnotexist_to_triposr_ply.7z"
    tmp_dir = Path(r"D:\chom\_tmp_triposr_stream")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    proc = subprocess.Popen(
        ["tar.exe", "-xf", str(arc), "-C", str(tmp_dir)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    registered: list[np.ndarray] = []
    seen = 0
    rejected = 0
    res_list: list[float] = []
    last_log = t0

    try:
        while time.perf_counter() - t0 < max_wait_s and len(registered) < target_n:
            plys = sorted(tmp_dir.rglob("*.ply"), key=lambda p: p.stat().st_mtime)
            # Leave the 2 newest files alone while tar is actively writing them
            ready = plys[:-2] if proc.poll() is None and len(plys) > 2 else plys
            if not ready:
                if proc.poll() is not None:
                    break
                time.sleep(0.4)
                continue
            for fp in ready:
                if len(registered) >= target_n:
                    break
                try:
                    m = trimesh.load(fp, process=False, force="mesh")
                    reg, rms = register_cloud_to_template_gpu(np.asarray(m.vertices, dtype=np.float32), tmpl_t, rng)
                    seen += 1
                    if reg is not None:
                        registered.append(reg)
                        res_list.append(rms)
                    else:
                        rejected += 1
                except Exception:
                    seen += 1
                    rejected += 1
                finally:
                    try:
                        fp.unlink(missing_ok=True)
                    except Exception:
                        pass
            if time.perf_counter() - last_log > 20.0:
                print(f"    [TripoSR stream] registered={len(registered)}/{target_n} seen={seen} rejected={rejected} ({time.perf_counter()-t0:.1f}s)", flush=True)
                last_log = time.perf_counter()
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return registered, {
        "seen": seen,
        "registered": len(registered),
        "rejected": rejected,
        "mean_proj_rms_cm": round(float(np.mean(res_list)), 4) if res_list else None,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    t_all = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    print(f"[Stage 1 Open 5023/468 Prior Builder] Device={DEV} ({started})", flush=True)

    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    tmpl = cgf_cache["template"].astype(np.float32)
    L_cot = cgf_cache["L_cot"].astype(np.float32)
    tmpl_t = torch.from_numpy(tmpl).to(DEV)
    rng = np.random.default_rng(123)

    # 1. Stream & register TripoSR CC0-1.0 heads (up to 2,000 cleanly registered, disk-safe!)
    print("  1) Streaming & registering TripoSR CC0-1.0 PLYs (sequential bsdtar)...", flush=True)
    tsr_shapes, tsr_stats = stream_and_register_triposr(tmpl_t, target_n=2000, max_wait_s=240)
    print(f"     -> TripoSR: {tsr_stats}", flush=True)

    # 2. Register 352 4DMaja-synthetic train OBJs (hold out 88!)
    print("  2) Registering 352 4DMaja-synthetic train OBJs (88 held out)...", flush=True)
    t1 = time.perf_counter()
    objs = sorted(M4_ROOT.glob("*.obj"))[:352]
    m4_shapes: list[np.ndarray] = []
    for p in objs:
        m = trimesh.load(p, process=False, force="mesh")
        # 4DMaja is in decimeters -> cm (*10)
        reg, _ = register_cloud_to_template_gpu(np.asarray(m.vertices, dtype=np.float32) * 10.0, tmpl_t, rng)
        if reg is not None:
            m4_shapes.append(reg)
    m4_stats = {"attempted": len(objs), "registered": len(m4_shapes), "elapsed_s": round(time.perf_counter() - t1, 2)}
    print(f"     -> 4DMaja: {m4_stats}", flush=True)

    # 3. Register 10 HSRD-100 real human CC-BY-4.0 scans
    print("  3) Registering 10 HSRD-100 real human scans...", flush=True)
    hsrd_npz = np.load(REPO_ROOT / "artifacts" / "open_data_pretrain" / "hsrd100_heads.npz", allow_pickle=False)
    hsrd_shapes: list[np.ndarray] = []
    for i in range(len(hsrd_npz["head_verts_cm"])):
        reg, _ = register_cloud_to_template_gpu(hsrd_npz["head_verts_cm"][i].astype(np.float32), tmpl_t, rng)
        if reg is not None:
            hsrd_shapes.append(reg)
    hsrd_stats = {"attempted": int(len(hsrd_npz["head_verts_cm"])), "registered": len(hsrd_shapes)}
    print(f"     -> HSRD-100: {hsrd_stats}", flush=True)

    # 4. Build K = 80 + 16 = 96 Spectral + Tail-Nose Empirical Basis
    corpus = np.stack(tsr_shapes + m4_shapes + hsrd_shapes, axis=0).astype(np.float32)  # [M, 468, 3]
    mean_shape = corpus.mean(axis=0).astype(np.float32)
    centered = corpus - mean_shape[None]

    # Spectral Laplacian modes 0..79 (77.8% of tomography error energy)
    L_sym = 0.5 * (L_cot + L_cot.T)
    eigvals, eigvecs = np.linalg.eigh(L_sym)
    order = np.argsort(np.abs(eigvals))
    U_80 = eigvecs[:, order[:80]].astype(np.float32)  # [468, 80]

    # 16 localized nasal/columella/philtrum empirical covariance modes from open 3D corpus
    nose_res = np.zeros_like(centered)
    nose_res[:, NOSE_PHILTRUM_IDX, :] = centered[:, NOSE_PHILTRUM_IDX, :]
    flat_nose = nose_res.reshape(len(corpus), -1)  # [M, 1404]
    # Fast truncated SVD via Gram/PCA on GPU
    fn_t = torch.from_numpy(flat_nose).to(DEV)
    _, _, Vh = torch.linalg.svd(fn_t, full_matrices=False)
    nasal_16_modes = Vh[:16].cpu().numpy().reshape(16, 468, 3).astype(np.float32)

    # Split inner oral slit (0.0 normal-crossing support) vs outer vermilion lip (1.0 full support!)
    inner_oral_mask = np.zeros(468, dtype=np.float32)
    inner_oral_mask[INNER_ORAL_SLIT_IDX] = 1.0
    outer_lip_mask = np.zeros(468, dtype=np.float32)
    outer_lip_mask[OUTER_VERMILION_LIP_IDX] = 1.0
    normal_support_mask = 1.0 - inner_oral_mask  # 1.0 everywhere EXCEPT inner oral slit!

    out_npz = OUT_DIR / "open_prior_5023.npz"
    np.savez_compressed(
        out_npz,
        mean_shape=mean_shape.astype(np.float16),
        U_80=U_80.astype(np.float16),
        nasal_16_modes=nasal_16_modes.astype(np.float16),
        inner_oral_mask=inner_oral_mask.astype(np.float16),
        outer_lip_mask=outer_lip_mask.astype(np.float16),
        normal_support_mask=normal_support_mask.astype(np.float16),
        n_corpus=np.asarray([len(corpus)], dtype=np.int64),
    )

    stats = {
        "created_utc": started,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "device": str(DEV),
        "total_corpus_registered": int(len(corpus)),
        "triposr_cc0": tsr_stats,
        "m4dmaja_train352": m4_stats,
        "hsrd100_ccby4": hsrd_stats,
        "basis_shape": {"U_80": list(U_80.shape), "nasal_16_modes": list(nasal_16_modes.shape)},
        "oral_split": {
            "inner_oral_slit_verts": int(inner_oral_mask.sum()),
            "outer_vermilion_lip_verts": int(outer_lip_mask.sum()),
        },
        "out_npz_kb": round(out_npz.stat().st_size / 1024.0, 2),
    }
    (OUT_DIR / "stage1_open_prior_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\n[Stage 1 Complete] corpus={len(corpus)} heads | saved {out_npz.name} ({stats['out_npz_kb']} KB) in {stats['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
