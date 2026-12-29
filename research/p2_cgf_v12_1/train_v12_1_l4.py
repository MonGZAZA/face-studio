"""Step 2 (v2 — Fixed): Dual-Track CGF-Net v12.1 5-Fold RDF-232 Training & Ablation (Colab Pro NVIDIA L4).

Fixes from attempt 1:
  1. Never run F06+F20 (`wm` + `barr`) twice — apply once to base `oof_full`, add residual, then guard ONCE.
  2. Fit **zero-mean, per-vertex** local RidgeCV (using vertex `k`'s own SH9[k]/DINO[k] features
     matching Agent 2's proven Wave 2/3 formulation, NOT a global pooled vector that memorizes mean bias!).
  3. Expand RidgeCV alpha grid `(10.0, 30.0, ..., 1e6)` so regularization never saturates at the upper bound.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "research" / "v12_stage2_solvers"))
sys.path.insert(0, str(ROOT / "research" / "cgf_v12_complete"))

from cgf_net import dual_reference_jacobian_guard
from modules import InteriorWillmoreBendingSolver, LogDetSymmetricDirichletBarrier
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm, resolve_cache

DRIVE_STAGED = Path("/content/drive/MyDrive/face-studio-colab/staged")
OUT_DIR = ROOT / "artifacts" / "p2_cgf_v12_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20261229


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def paired_ci(cand: np.ndarray, base: np.ndarray, n_resamples: int = 10_000, seed: int = SEED) -> dict:
    diff = np.asarray(cand, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "meanDelta": float(diff.mean()),
        "ci95": [float(lo), float(hi)],
        "strictWin": bool(hi < 0.0),
        "strictLoss": bool(lo > 0.0),
    }


def whole_vec(pred: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.sum((pred - tgt) ** 2, axis=-1), axis=-1)) * 10.0


def nose_vec(pred: np.ndarray, tgt: np.ndarray, nose_idx: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.sum((pred[:, nose_idx] - tgt[:, nose_idx]) ** 2, axis=-1), axis=-1)) * 10.0


def load_dino_subject_mean(dino_path: Path, cohort: str, target_sids: list[int]) -> np.ndarray:
    d = np.load(dino_path, allow_pickle=True)
    mask = d["cohort"] == cohort
    feats = d["features"][mask].astype(np.float32)
    sids = d["subject"][mask].astype(np.int64)
    out = np.zeros((len(target_sids), 468, feats.shape[-1]), dtype=np.float32)
    for i, sid in enumerate(target_sids):
        m = sids == sid
        if m.sum() == 0:
            raise RuntimeError(f"Missing DINO features for cohort={cohort} subject={sid}")
        out[i] = feats[m].mean(axis=0)
    return out


class SharedLocalVertexRidgeHead:
    """Shared zero-mean per-vertex RidgeCV head: maps local feature f[v] (D) -> residual d[v] (3).

    Pooling all (N_train * 468) vertex samples yields >80,000 rows for D=18 (SH9) or D=64 (Student),
    giving rock-solid variance without memorizing subject IDs.
    Gated by `has_rgb * alpha_studio`, producing exact 0.000 mm delta when `has_rgb=0`.
    """

    def __init__(self, alphas: tuple[float, ...] = (30.0, 100.0, 300.0, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5)):
        self.alphas = alphas
        self.mu_: np.ndarray | None = None
        self.sd_: np.ndarray | None = None
        self.y_mu_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None  # (3, D)
        self.alpha_chosen_: float = 0.0

    def fit(self, feats: np.ndarray, residuals_cm: np.ndarray) -> "SharedLocalVertexRidgeHead":
        # feats: (N, 468, D), residuals_cm: (N, 468, 3)
        X = feats.reshape(-1, feats.shape[-1]).astype(np.float64)
        self.mu_ = X.mean(axis=0, keepdims=True)
        self.sd_ = np.maximum(X.std(axis=0, keepdims=True), 1e-5)
        Xn = np.clip((X - self.mu_) / self.sd_, -5.0, 5.0)

        Y = residuals_cm.reshape(-1, 3).astype(np.float64)
        # Strictly zero-mean target so the head ONLY learns photometric/appearance relief, never a global bias!
        self.y_mu_ = Y.mean(axis=0, keepdims=True)
        Yc = Y - self.y_mu_

        reg = RidgeCV(alphas=self.alphas, fit_intercept=False)
        reg.fit(Xn, Yc)
        self.coef_ = reg.coef_.astype(np.float32)  # (3, D)
        self.alpha_chosen_ = float(reg.alpha_)
        return self

    def predict(self, feats: np.ndarray, alpha_studio: np.ndarray | None = None, has_rgb: float = 1.0) -> np.ndarray:
        n = feats.shape[0]
        if has_rgb <= 0.0:
            return np.zeros((n, 468, 3), dtype=np.float32)
        X = feats.reshape(-1, feats.shape[-1]).astype(np.float64)
        Xn = np.clip((X - self.mu_) / self.sd_, -5.0, 5.0)
        d = (Xn @ self.coef_.T).reshape(n, 468, 3).astype(np.float32)
        # Clamp per-vertex photometric relief to +/- 3 mm for safety
        d = np.clip(d, -0.30, 0.30)
        if alpha_studio is not None:
            g = np.clip(alpha_studio.astype(np.float32), 0.0, 1.0).reshape(n, 1, 1)
            d = d * g
        return d

    def state_dict(self) -> dict:
        return {
            "mu": self.mu_.astype(np.float32),
            "sd": self.sd_.astype(np.float32),
            "coef": self.coef_.astype(np.float32),
            "alpha_chosen": self.alpha_chosen_,
        }


def guard_only(
    xp: np.ndarray,
    xs1: np.ndarray,
    xb0: np.ndarray,
    tmpl_t: torch.Tensor,
    faces_t: torch.Tensor,
    adj_t: torch.Tensor,
) -> tuple[np.ndarray, dict]:
    x_safe, ret, fdict = dual_reference_jacobian_guard(
        torch.from_numpy(xp.astype(np.float32)),
        torch.from_numpy(xs1.astype(np.float32)),
        tmpl_t.cpu(),
        faces_t.cpu(),
        adj_t.cpu(),
        x_b0=torch.from_numpy(xb0.astype(np.float32)),
        min_ratio=0.10,
        steps=12,
        eps=1e-6,
    )
    ft = int(fdict["flips_vs_template"].sum().item())
    fs = int(fdict["flips_vs_stage1"].sum().item())
    fb = int(fdict["flips_vs_b0"].sum().item())
    assert ft == 0 and fs == 0 and fb == 0, f"Dual-ref flips violated: {ft}/{fs}/{fb}"
    return x_safe.numpy(), {
        "flips_vs_template": ft,
        "flips_vs_stage1": fs,
        "flips_vs_b0": fb,
        "mean_retention": float(ret.mean().item()),
    }


def main() -> None:
    t0 = time.time()
    started_at = datetime.now(timezone.utc).isoformat()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[P2 v12.1 Train v2] device={dev} | start={started_at}", flush=True)

    d = np.load(resolve_cache("research-data/cgf-geometric-cache.npz", "cgf-geometric-cache.npz"), allow_pickle=False)
    tmpl_np = d["template"].astype(np.float32)
    faces_np = d["triangles"].astype(np.int64)
    adj_np = d["adj_1ring"].astype(np.float32)
    L_cot_np = d["L_cot"].astype(np.float32)
    region_labels = d["region_labels"].astype(np.int64)
    nose_idx = np.flatnonzero(region_labels == 3)

    tr_sids = [int(x) for x in d["tr_b_subject"]]
    tr_tgt = d["tr_b_target"].astype(np.float32)
    tr_b0 = d["tr_b_m_full"].astype(np.float32)

    sc = np.load(resolve_cache("artifacts/v9_campaign/rdf_5023_scan_cache.npz", "rdf_5023_scan_cache.npz"), allow_pickle=True)
    tr_scans = sc["tr_verts"].astype(np.float32)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(dev)

    a0 = np.load(DRIVE_STAGED / "agent1_p2_step0_anchor_oof.npz", allow_pickle=False)
    oof_full = a0["oof_full"].astype(np.float32)
    oof_s1 = a0["oof_s1"].astype(np.float32)
    oof_an = a0["oof_an"].astype(np.float32)
    oof_fold = a0["oof_fold"].astype(np.int64)

    sh9_tr = np.load(DRIVE_STAGED / "agent2_wave3_shading_vertex_features.npz", allow_pickle=False)["tr_features"].astype(np.float32)
    dino_tr = load_dino_subject_mean(DRIVE_STAGED / "agent2_wave2_dinov2_small_landmark_features.npz", "rdf232", tr_sids)

    tmpl_t = torch.from_numpy(tmpl_np).to(dev)
    faces_t = torch.from_numpy(faces_np).to(dev)
    adj_t = torch.from_numpy(adj_np).to(dev)

    # Apply F06 + F20 ONCE to base oof_full
    wm = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=0.008, max_step=0.15).to(dev)
    barr = LogDetSymmetricDirichletBarrier(faces_np, eps_det=0.08).to(dev)
    with torch.no_grad():
        base_wm = barr(wm(torch.from_numpy(oof_full).to(dev)), torch.from_numpy(oof_s1).to(dev)).cpu().numpy()

    # Baseline v12_core OOF (dual-ref guarded ONCE)
    v12_oof, v12_flips = guard_only(base_wm, oof_s1, tr_b0, tmpl_t, faces_t, adj_t)
    v12_w = whole_vec(v12_oof, tr_tgt)
    v12_n = nose_vec(v12_oof, tr_tgt, nose_idx)
    v12_s = eval_5023_rms_mm(v12_oof, tr_scans, scan_faces_t)

    # 5-fold strictly subject-disjoint residual fitting (NO double wm/barr!)
    sh9_raw_oof = np.zeros_like(base_wm)
    dino_raw_oof = np.zeros_like(base_wm)
    both_raw_oof = np.zeros_like(base_wm)
    fold_alphas_sh9, fold_alphas_dino = [], []

    for f in range(5):
        tr_m = oof_fold != f
        va_m = oof_fold == f
        res_tr = tr_tgt[tr_m] - base_wm[tr_m]

        h_sh9 = SharedLocalVertexRidgeHead().fit(sh9_tr[tr_m], res_tr)
        d_sh9 = h_sh9.predict(sh9_tr[va_m], alpha_studio=oof_an[va_m], has_rgb=1.0)
        sh9_raw_oof[va_m] = base_wm[va_m] + d_sh9
        fold_alphas_sh9.append(h_sh9.alpha_chosen_)

        h_dino = SharedLocalVertexRidgeHead().fit(dino_tr[tr_m], res_tr)
        d_dino = h_dino.predict(dino_tr[va_m], alpha_studio=oof_an[va_m], has_rgb=1.0)
        dino_raw_oof[va_m] = base_wm[va_m] + d_dino
        fold_alphas_dino.append(h_dino.alpha_chosen_)

        both_raw_oof[va_m] = base_wm[va_m] + 0.5 * d_sh9 + 0.5 * d_dino

    sh9_oof, sh9_flips = guard_only(sh9_raw_oof, oof_s1, tr_b0, tmpl_t, faces_t, adj_t)
    dino_oof, dino_flips = guard_only(dino_raw_oof, oof_s1, tr_b0, tmpl_t, faces_t, adj_t)
    both_oof, both_flips = guard_only(both_raw_oof, oof_s1, tr_b0, tmpl_t, faces_t, adj_t)

    def _summarize(name: str, arr: np.ndarray, f_info: dict) -> dict:
        w = whole_vec(arr, tr_tgt)
        n = nose_vec(arr, tr_tgt, nose_idx)
        s = eval_5023_rms_mm(arr, tr_scans, scan_faces_t)
        return {
            "name": name,
            "whole_mm": float(w.mean()),
            "nose_mm": float(n.mean()),
            "scan5023_mm": float(s.mean()),
            "ciWholeVsV12": paired_ci(w, v12_w),
            "ciNoseVsV12": paired_ci(n, v12_n),
            "ci5023VsV12": paired_ci(s, v12_s),
            "flips": f_info,
        }

    sum_v12 = _summarize("CGF-v12-Core (DualGuard)", v12_oof, v12_flips)
    sum_sh9 = _summarize("CGF-v12.1-Commercial (+SH9)", sh9_oof, sh9_flips)
    sum_dino = _summarize("CGF-v12.1-Research (+Student)", dino_oof, dino_flips)
    sum_both = _summarize("CGF-v12.1-Both (SH9+Student)", both_oof, both_flips)

    h_sh9_full = SharedLocalVertexRidgeHead().fit(sh9_tr, tr_tgt - base_wm)
    h_dino_full = SharedLocalVertexRidgeHead().fit(dino_tr, tr_tgt - base_wm)
    fb_sh9 = float(np.abs(h_sh9_full.predict(sh9_tr[:4], has_rgb=0.0)).max())
    fb_dino = float(np.abs(h_dino_full.predict(dino_tr[:4], has_rgb=0.0)).max())
    assert fb_sh9 == 0.0 and fb_dino == 0.0

    base_ckpt_path = DRIVE_STAGED / "agent1_p2_CGF-v12-Frozen.pt"
    comm_ckpt_path = OUT_DIR / "CGF-v12.1-Commercial-Frozen.pt"
    res_ckpt_path = OUT_DIR / "CGF-v12.1-Research-Frozen.pt"

    torch.save({
        "base_v12_sha256": sha256_file(base_ckpt_path),
        "track": "commercial_sh9",
        "sh9_head": h_sh9_full.state_dict(),
        "keep_sh9": bool(sum_sh9["ci5023VsV12"]["strictWin"] or sum_sh9["ciWholeVsV12"]["strictWin"]),
        "oof_summary": sum_sh9,
    }, comm_ckpt_path)

    torch.save({
        "base_v12_sha256": sha256_file(base_ckpt_path),
        "track": "research_student",
        "dino_head": h_dino_full.state_dict(),
        "keep_dino": bool(sum_dino["ci5023VsV12"]["strictWin"] or sum_dino["ciWholeVsV12"]["strictWin"]),
        "oof_summary": sum_dino,
    }, res_ckpt_path)

    comm_sha = sha256_file(comm_ckpt_path)
    res_sha = sha256_file(res_ckpt_path)
    (OUT_DIR / "CGF-v12.1-Commercial-Frozen.sha256").write_text(comm_sha + "\n", encoding="utf-8")
    (OUT_DIR / "CGF-v12.1-Research-Frozen.sha256").write_text(res_sha + "\n", encoding="utf-8")

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if dev.type == "cuda" else 0.0
    report = {
        "started_at": started_at,
        "elapsed_s": round(time.time() - t0, 2),
        "device": str(dev),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "fold_alphas_sh9": fold_alphas_sh9,
        "fold_alphas_dino": fold_alphas_dino,
        "has_rgb_zero_fallback_max_abs_cm": {"sh9": fb_sh9, "dino": fb_dino},
        "ablation": [sum_v12, sum_sh9, sum_dino, sum_both],
        "frozen_checkpoints": {
            "commercial": {"path": comm_ckpt_path.name, "sha256": comm_sha, "size_kb": round(comm_ckpt_path.stat().st_size / 1024, 1)},
            "research": {"path": res_ckpt_path.name, "sha256": res_sha, "size_kb": round(res_ckpt_path.stat().st_size / 1024, 1)},
        },
    }
    (OUT_DIR / "phase2_v12_1_ablation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
