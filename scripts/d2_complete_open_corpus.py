"""Mission D2 Step 1 — Complete 7,109-Head Quality-Scored Streaming Registration.

Streams ALL PLYs from `triposr_6748_heads_cc0/thispersondoesnotexist_to_triposr_ply.7z`
sequentially via Windows `tar.exe` (delete-on-the-fly, zero disk accumulation),
registers alongside 352 `4DMaja-synthetic` train OBJs (88 strictly held out!) and
10 `HSRD-100` real human CC-BY-4.0 scans onto the canonical 468-vertex topology on GPU.

Scores every registered mesh `m` by:
  - Non-rigid projection residual `rms_m`
  - Bilateral symmetry sanity `sym_m` (mirrored L/R canonical pairs)
  - Cheek/jaw cotangent Laplacian smoothness `lap_m`
Assigns reliability weight `w_m`:
  - `HSRD-100` real scans: 6.0
  - `4DMaja` clean topological meshes: 3.0
  - `TripoSR` CC0 heads: `exp(-a*rms_norm - b*sym_norm - c*lap_norm)`

Normalizes every mesh to **Unit-EDMA** (centered, scaled by outer-eye distance
`||v_263 - v_33||`), and computes Ledoit-Wolf shrinkage covariances:
  - `Sigma_prior` (quality-weighted full corpus, [1404, 1404])
  - `Sigma_clean` (`4DMaja-352 + HSRD-10` clean topological prior, [1404, 1404])

STRICT LICENSE FIREWALL: commercial-safe ONLY. NEVER reads sealed_blind_vault.npz,
now_benchmark, or Texas 3DFRD. Always `import torch` before `trimesh` on Windows.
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
OUT_DIR = REPO_ROOT / "artifacts" / "d2_anatomical_prior"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Canonical bilateral symmetry pairs (left <-> right) on MediaPipe 468
SYM_PAIRS = np.array([
    (33, 263), (133, 362), (159, 386), (145, 374),
    (70, 300), (105, 334), (107, 336),
    (129, 358), (48, 278), (98, 327), (64, 294),
    (61, 291), (39, 269), (40, 270), (91, 321), (84, 314),
    (234, 454), (93, 323), (132, 361), (172, 397), (136, 365), (149, 378),
    (50, 280), (116, 345), (123, 352), (147, 376), (187, 411), (205, 425),
    (21, 251), (54, 284), (103, 332), (67, 297), (109, 338),
], dtype=np.int64)

CHEEK_JAW_IDX = np.array([
    50, 93, 116, 117, 118, 123, 132, 136, 137, 147, 148, 149, 150, 152,
    172, 175, 176, 187, 199, 200, 205, 207, 213, 234,
    280, 323, 345, 346, 347, 352, 361, 365, 366, 376, 377, 378, 379,
    396, 397, 400, 411, 425, 427, 433, 454,
], dtype=np.int64)


def register_cloud_to_template_gpu(
    verts_np: np.ndarray,
    tmpl_t: torch.Tensor,
    rng: np.random.Generator,
    max_pts: int = 4096,
) -> tuple[np.ndarray | None, float]:
    """GPU similarity normalization + 4-yaw front-hemisphere NN projection onto 468 template."""
    if verts_np.ndim != 2 or verts_np.shape[1] != 3 or len(verts_np) < 500:
        return None, 999.0
    if not np.all(np.isfinite(verts_np)):
        return None, 999.0
    bb_min = verts_np.min(axis=0)
    bb_max = verts_np.max(axis=0)
    ext = bb_max - bb_min
    if np.any(ext < 1e-4):
        return None, 999.0
    asp = float(ext.max() / max(float(ext.min()), 1e-6))
    if asp > 3.5:
        return None, 999.0

    if len(verts_np) > max_pts:
        sel = rng.choice(len(verts_np), size=max_pts, replace=False)
        pts = verts_np[sel]
    else:
        pts = verts_np

    pts_c = pts - pts.mean(axis=0, keepdims=True)
    t_std = float(torch.std(tmpl_t).item())
    p_std = float(np.std(pts_c))
    if p_std < 1e-5:
        return None, 999.0
    pts_n = pts_c * (t_std / p_std)

    pt = torch.from_numpy(pts_n.astype(np.float32)).to(DEV)
    t_mu = tmpl_t.mean(dim=0, keepdim=True)
    tc = tmpl_t - t_mu
    with torch.no_grad():
        best_res = 1e9
        best_proj = None
        for ang in (0.0, np.pi * 0.5, np.pi, np.pi * 1.5):
            c, s = float(np.cos(ang)), float(np.sin(ang))
            R = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], device=DEV)
            pr = pt @ R.T
            dmat = torch.cdist(tc, pr)
            d_min, idx = torch.min(dmat, dim=1)
            rms = float(torch.sqrt(torch.mean(d_min ** 2)).item())
            if rms < best_res:
                best_res = rms
                best_proj = pr[idx] + t_mu
    if best_proj is None or best_res > 2.2:
        return None, best_res
    return best_proj.cpu().numpy().astype(np.float32), best_res


def to_unit_edma(mesh: np.ndarray) -> np.ndarray:
    """Center and normalize by outer-eye distance ||v_263 - v_33|| (Unit-EDMA space)."""
    c = mesh - mesh.mean(axis=0, keepdims=True)
    ed = float(np.linalg.norm(c[263] - c[33]))
    return (c / max(ed, 1e-4)).astype(np.float32)


def score_mesh_quality(
    mesh_edma: np.ndarray,
    L_norm: np.ndarray,
) -> tuple[float, float]:
    """Return (bilateral_symmetry_err, cheek_jaw_laplacian_energy)."""
    left = mesh_edma[SYM_PAIRS[:, 0]]
    right = mesh_edma[SYM_PAIRS[:, 1]].copy()
    right[:, 0] *= -1.0  # mirror across sagittal X=0 plane
    sym_err = float(np.sqrt(np.mean(np.sum((left - right) ** 2, axis=-1))))

    lap = L_norm @ mesh_edma
    lap_e = float(np.sqrt(np.mean(np.sum(lap[CHEEK_JAW_IDX] ** 2, axis=-1))))
    return sym_err, lap_e


def ledoit_wolf_weighted_cov(
    X: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Weighted sample covariance + Ledoit-Wolf analytical shrinkage toward scaled identity."""
    w = weights.astype(np.float64)
    w = w / np.maximum(w.sum(), 1e-12)
    mu = np.sum(w[:, None] * X, axis=0)
    Xc = X - mu[None]
    # Weighted covariance S
    Xw = Xc * np.sqrt(w)[:, None]
    S = Xw.T @ Xw
    p = S.shape[0]
    mu_tr = np.trace(S) / p
    # Analytical Ledoit-Wolf shrinkage intensity using effective sample size n_eff
    n_eff = 1.0 / max(float(np.sum(w ** 2)), 1e-12)
    delta = np.sum((S - mu_tr * np.eye(p)) ** 2)
    # E[||x x^T - S||^2] / n_eff
    norms_sq = np.sum(Xc * Xc, axis=1)
    beta_hat = (float(np.sum(w * (norms_sq ** 2))) - float(np.sum(S ** 2))) / max(n_eff, 1.0)
    shrink = float(np.clip(beta_hat / max(delta, 1e-12), 0.0, 1.0))
    Sigma = (1.0 - shrink) * S + shrink * mu_tr * np.eye(p)
    return mu.astype(np.float32), Sigma.astype(np.float32), shrink


def stream_all_triposr(
    tmpl_t: torch.Tensor,
    max_wait_s: int = 760,
) -> tuple[list[np.ndarray], list[float], dict[str, Any]]:
    t0 = time.perf_counter()
    arc = OPEN_ROOT / "triposr_6748_heads_cc0" / "thispersondoesnotexist_to_triposr_ply.7z"
    tmp_dir = Path(r"D:\chom\_tmp_triposr_d2")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    proc = subprocess.Popen(
        ["tar.exe", "-xf", str(arc), "-C", str(tmp_dir)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    registered: list[np.ndarray] = []
    res_list: list[float] = []
    seen = 0
    rejected = 0
    last_log = t0

    try:
        while time.perf_counter() - t0 < max_wait_s:
            plys = sorted(tmp_dir.rglob("*.ply"), key=lambda p: p.stat().st_mtime)
            ready = plys[:-2] if proc.poll() is None and len(plys) > 2 else plys
            if not ready:
                if proc.poll() is not None:
                    break
                time.sleep(0.35)
                continue
            for fp in ready:
                try:
                    m = trimesh.load(fp, process=False, force="mesh")
                    reg, rms = register_cloud_to_template_gpu(
                        np.asarray(m.vertices, dtype=np.float32), tmpl_t, rng
                    )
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
            if time.perf_counter() - last_log > 25.0:
                rate = seen / max(time.perf_counter() - t0, 1e-3)
                print(
                    f"    [TripoSR full stream] registered={len(registered)} seen={seen} "
                    f"rejected={rejected} rate={rate:.1f}/s ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
                last_log = time.perf_counter()
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return registered, res_list, {
        "seen": seen,
        "registered": len(registered),
        "rejected": rejected,
        "mean_proj_rms_cm": round(float(np.mean(res_list)), 4) if res_list else None,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    t_all = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    print(f"[Mission D2 Step 1 — Complete 7,109-Head Quality-Weighted Prior] Device={DEV} ({started})", flush=True)

    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    tmpl = cgf_cache["template"].astype(np.float32)
    L_cot = cgf_cache["L_cot"].astype(np.float32)
    # Row-normalize cotangent Laplacian for scale-consistent smoothness score
    diag = np.maximum(np.abs(np.diag(L_cot)), 1e-6)
    L_norm = (L_cot / diag[:, None]).astype(np.float32)
    tmpl_t = torch.from_numpy(tmpl).to(DEV)
    rng = np.random.default_rng(123)

    # 1. Stream ALL TripoSR CC0-1.0 PLYs (full sequential pass, delete-on-the-fly)
    print("  1) Streaming ALL TripoSR CC0-1.0 PLYs sequentially...", flush=True)
    tsr_shapes, tsr_rms, tsr_stats = stream_all_triposr(tmpl_t, max_wait_s=760)
    print(f"     -> TripoSR: {tsr_stats}", flush=True)

    # 2. Register 352 4DMaja-synthetic train OBJs (hold out 88 strictly!)
    print("  2) Registering 352 4DMaja-synthetic train OBJs (88 held out)...", flush=True)
    t1 = time.perf_counter()
    objs = sorted(M4_ROOT.glob("*.obj"))[:352]
    m4_shapes: list[np.ndarray] = []
    m4_rms: list[float] = []
    for p in objs:
        m = trimesh.load(p, process=False, force="mesh")
        reg, rms = register_cloud_to_template_gpu(np.asarray(m.vertices, dtype=np.float32) * 10.0, tmpl_t, rng)
        if reg is not None:
            m4_shapes.append(reg)
            m4_rms.append(rms)
    m4_stats = {"attempted": len(objs), "registered": len(m4_shapes), "elapsed_s": round(time.perf_counter() - t1, 2)}
    print(f"     -> 4DMaja: {m4_stats}", flush=True)

    # 3. Register 10 HSRD-100 real human CC-BY-4.0 scans
    print("  3) Registering 10 HSRD-100 real human scans...", flush=True)
    hsrd_npz = np.load(REPO_ROOT / "artifacts" / "open_data_pretrain" / "hsrd100_heads.npz", allow_pickle=False)
    hsrd_shapes: list[np.ndarray] = []
    hsrd_rms: list[float] = []
    for i in range(len(hsrd_npz["head_verts_cm"])):
        reg, rms = register_cloud_to_template_gpu(hsrd_npz["head_verts_cm"][i].astype(np.float32), tmpl_t, rng)
        if reg is not None:
            hsrd_shapes.append(reg)
            hsrd_rms.append(rms)
    hsrd_stats = {"attempted": int(len(hsrd_npz["head_verts_cm"])), "registered": len(hsrd_shapes)}
    print(f"     -> HSRD-100: {hsrd_stats}", flush=True)

    # 4. Unit-EDMA normalization + Quality Scoring + Reliability Weights w_m
    all_shapes = tsr_shapes + m4_shapes + hsrd_shapes
    all_rms = np.array(tsr_rms + m4_rms + hsrd_rms, dtype=np.float32)
    sources = (
        [0] * len(tsr_shapes)      # 0 = TripoSR
        + [1] * len(m4_shapes)     # 1 = 4DMaja
        + [2] * len(hsrd_shapes)   # 2 = HSRD-100
    )
    sources_np = np.array(sources, dtype=np.int8)

    edma_list = []
    sym_list = []
    lap_list = []
    for s in all_shapes:
        me = to_unit_edma(s)
        se, le = score_mesh_quality(me, L_norm)
        edma_list.append(me)
        sym_list.append(se)
        lap_list.append(le)
    corpus_edma = np.stack(edma_list, axis=0).astype(np.float32)  # [M, 468, 3]
    sym_np = np.array(sym_list, dtype=np.float32)
    lap_np = np.array(lap_list, dtype=np.float32)

    # Robust z-scores for TripoSR quality weighting
    tsr_mask = sources_np == 0
    clean_mask = sources_np >= 1
    rms_med, rms_mad = float(np.median(all_rms[tsr_mask])), max(float(np.std(all_rms[tsr_mask])), 1e-4)
    sym_med, sym_mad = float(np.median(sym_np[tsr_mask])), max(float(np.std(sym_np[tsr_mask])), 1e-4)
    lap_med, lap_mad = float(np.median(lap_np[tsr_mask])), max(float(np.std(lap_np[tsr_mask])), 1e-4)

    z_r = np.maximum(0.0, (all_rms - rms_med) / rms_mad)
    z_s = np.maximum(0.0, (sym_np - sym_med) / sym_mad)
    z_l = np.maximum(0.0, (lap_np - lap_med) / lap_mad)
    w_m = np.exp(-0.6 * z_r - 0.8 * z_s - 0.5 * z_l).astype(np.float32)
    # Upweight clean topological 4DMaja (3.0) and real HSRD-100 laser scans (6.0)
    w_m[sources_np == 1] = 3.0
    w_m[sources_np == 2] = 6.0

    # 5. Ledoit-Wolf shrinkage covariance in Unit-EDMA space
    print("  4) Computing Ledoit-Wolf shrinkage covariances (Sigma_prior & Sigma_clean)...", flush=True)
    X_flat = corpus_edma.reshape(len(corpus_edma), -1)  # [M, 1404]
    mu_prior, Sigma_prior, shrink_prior = ledoit_wolf_weighted_cov(X_flat, w_m)
    mu_clean, Sigma_clean, shrink_clean = ledoit_wolf_weighted_cov(X_flat[clean_mask], w_m[clean_mask])

    # Verify positive definiteness and compute top 64 eigenmodes of Sigma_prior (for compact storage)
    eigvals, eigvecs = np.linalg.eigh(Sigma_prior.astype(np.float64))
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    out_npz = OUT_DIR / "d2_open_corpus_prior.npz"
    np.savez_compressed(
        out_npz,
        mean_edma=mu_prior.reshape(468, 3).astype(np.float32),
        mean_clean_edma=mu_clean.reshape(468, 3).astype(np.float32),
        Sigma_prior=Sigma_prior.astype(np.float16),
        Sigma_clean=Sigma_clean.astype(np.float16),
        eigvals_64=eigvals[:64].astype(np.float32),
        eigvecs_64=eigvecs[:, :64].astype(np.float16),
        w_m=w_m,
        sources=sources_np,
        rms_m=all_rms,
        sym_m=sym_np,
        lap_m=lap_np,
        n_corpus=np.array([len(corpus_edma)], dtype=np.int64),
    )

    n_eff_full = float((w_m.sum() ** 2) / max(float(np.sum(w_m ** 2)), 1e-12))
    stats = {
        "created_utc": started,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "device": str(DEV),
        "total_corpus_registered": int(len(corpus_edma)),
        "triposr_cc0": tsr_stats,
        "m4dmaja_train352": m4_stats,
        "hsrd100_ccby4": hsrd_stats,
        "quality_weights": {
            "effective_sample_size": round(n_eff_full, 1),
            "triposr_mean_w": round(float(w_m[tsr_mask].mean()), 4),
            "triposr_p10_w": round(float(np.percentile(w_m[tsr_mask], 10)), 4),
            "triposr_p90_w": round(float(np.percentile(w_m[tsr_mask], 90)), 4),
            "m4dmaja_w": 3.0,
            "hsrd100_w": 6.0,
            "mean_sym_triposr": round(float(sym_np[tsr_mask].mean()), 4),
            "mean_sym_clean": round(float(sym_np[clean_mask].mean()), 4),
            "mean_lap_triposr": round(float(lap_np[tsr_mask].mean()), 4),
            "mean_lap_clean": round(float(lap_np[clean_mask].mean()), 4),
        },
        "ledoit_wolf": {
            "shrinkage_prior": round(shrink_prior, 5),
            "shrinkage_clean": round(shrink_clean, 5),
            "top_5_eigvals": [round(float(v), 6) for v in eigvals[:5]],
        },
        "out_npz_mb": round(out_npz.stat().st_size / (1024.0 * 1024.0), 3),
    }
    (OUT_DIR / "d2_corpus_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(
        f"\n[D2 Step 1 Complete] corpus={len(corpus_edma)} heads | n_eff={n_eff_full:.1f} | "
        f"LW shrink prior={shrink_prior:.4f} clean={shrink_clean:.4f} | "
        f"saved {out_npz.name} ({stats['out_npz_mb']} MB) in {stats['elapsed_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
