"""Step 1 & 2 — Build Native GLR-663 5-View Leave-One-Out (LOO) Coalition Bank (RDF-232 dev only).

Retains ALL 663 dense GLR outer-face landmarks (alar rim, nostril sill, eyelid, cheek, jawline)
plus exact per-vertex LOO jackknife dispersion, jackknife bias vector, normalized Cramer-Rao
ray observability lambda_min, and zero-offset bridged 468 meshes (P_full_468 & P_loo_468).

ZERO vault reads! Computes RDF-232 dev cache ONLY.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_landmarker_showdown"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_glr"))

from common import GLR_SMALL_NPZ_MAP, SEED
_s2 = import_module("02_stage1_glr_native")

V13_ART = REPO_ROOT / "artifacts" / "cgf_v13_glr"
OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_1_glr"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_subject_glr663_loo(
    xy_cal: np.ndarray,
    var_cal: np.ndarray,
    canon_663: np.ndarray,
    rigid_idx: np.ndarray,
    tmpl_468: np.ndarray,
    W_bridge: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run full N-view Stage1-GLR-663 + all N Leave-One-Out coalitions (exact S_N symmetric)."""
    N = xy_cal.shape[0]
    full = _s2.stage1_glr_ray_wls(xy_cal, var_cal, canon_663, rigid_idx)
    P_full_663 = full["P_663"]  # (663, 3)
    lam_663 = full["lam_min_663"]  # (663,)
    z_cam = full["z_cam_raw"]  # (8,)

    P_loo_663 = np.zeros((N, 663, 3), dtype=np.float32)
    if N >= 3:
        for i in range(N):
            mask = np.ones(N, dtype=bool)
            mask[i] = False
            loo = _s2.stage1_glr_ray_wls(xy_cal[mask], var_cal[mask], canon_663, rigid_idx)
            P_loo_663[i] = loo["P_663"]
    else:
        for i in range(N):
            P_loo_663[i] = P_full_663

    jack_std = np.std(P_loo_663, axis=0).astype(np.float32)  # (663, 3)
    jack_bias = (P_full_663 - np.mean(P_loo_663, axis=0)).astype(np.float32)  # (663, 3)
    P_full_468 = (tmpl_468 + W_bridge @ (P_full_663 - canon_663)).astype(np.float32)
    P_loo_468 = np.stack([(tmpl_468 + W_bridge @ (P_loo_663[i] - canon_663)).astype(np.float32) for i in range(N)], axis=0)
    lam_468 = (W_bridge @ lam_663).astype(np.float32)

    return {
        "P_full_663": P_full_663,
        "P_loo_663": P_loo_663,
        "jack_std_663": jack_std,
        "jack_bias_663": jack_bias,
        "lam_663": lam_663,
        "P_full_468": P_full_468,
        "P_loo_468": P_loo_468,
        "lam_468": lam_468,
        "z_cam_raw": z_cam,
    }


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    tmpl_468 = cgf_cache["template"].astype(np.float64)
    tr_sids = cgf_cache["tr_b_subject"].astype(np.int64)

    t663 = np.load(V13_ART / "canonical_663_template.npz", allow_pickle=False)
    canon_663 = t663["canon_663"].astype(np.float64)
    rigid_idx = t663["rigid_idx"].astype(np.int64)
    W_bridge = np.load(V13_ART / "W_663_to_468.npz", allow_pickle=False)["W"].astype(np.float32)
    cal_ck = torch.load(V13_ART / "per_view_calibrator.pt", map_location="cpu", weights_only=False)
    zs = np.load(GLR_SMALL_NPZ_MAP["rdf232"], allow_pickle=False)

    n = len(tr_sids)
    P_full_663 = np.zeros((n, 663, 3), dtype=np.float32)
    P_loo_663 = np.zeros((n, 5, 663, 3), dtype=np.float32)
    jack_std_663 = np.zeros((n, 663, 3), dtype=np.float32)
    jack_bias_663 = np.zeros((n, 663, 3), dtype=np.float32)
    lam_663 = np.zeros((n, 663), dtype=np.float32)
    P_full_468 = np.zeros((n, 468, 3), dtype=np.float32)
    P_loo_468 = np.zeros((n, 5, 468, 3), dtype=np.float32)
    lam_468 = np.zeros((n, 468), dtype=np.float32)
    z_cam = np.zeros((n, 8), dtype=np.float32)

    perm_max_mm = 0.0
    for i, sid in enumerate(tr_sids):
        m = zs["subject"] == str(int(sid))
        assert m.sum() == 5
        oi = np.argsort(zs["view"][m])
        xy_c, var_c = _s2.apply_per_view_calibrator(
            zs["xy"][m][oi].astype(np.float64),
            zs["variance"][m][oi].astype(np.float64),
            zs["origin"][m][oi].astype(np.float64),
            zs["step"][m][oi].astype(np.float64),
            cal_ck,
        )
        res = compute_subject_glr663_loo(xy_c, var_c, canon_663, rigid_idx, tmpl_468, W_bridge)
        if i == 0:
            rng = np.random.default_rng(SEED)
            for _ in range(5):
                p = rng.permutation(5)
                rp = compute_subject_glr663_loo(xy_c[p], var_c[p], canon_663, rigid_idx, tmpl_468, W_bridge)
                perm_max_mm = max(perm_max_mm, float(np.max(np.abs(rp["jack_std_663"] - res["jack_std_663"])) * 10.0))

        P_full_663[i] = res["P_full_663"]
        P_loo_663[i] = res["P_loo_663"]
        jack_std_663[i] = res["jack_std_663"]
        jack_bias_663[i] = res["jack_bias_663"]
        lam_663[i] = res["lam_663"]
        P_full_468[i] = res["P_full_468"]
        P_loo_468[i] = res["P_loo_468"]
        lam_468[i] = res["lam_468"]
        z_cam[i] = res["z_cam_raw"]
        if (i + 1) % 50 == 0 or (i + 1) == n:
            print(f"  [LOO Bank] {i+1}/{n} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    out_npz = OUT_DIR / "glr663_loo_dev_cache.npz"
    np.savez_compressed(
        out_npz,
        tr_sids=tr_sids,
        P_full_663=P_full_663,
        P_loo_663=P_loo_663,
        jack_std_663=jack_std_663,
        jack_bias_663=jack_bias_663,
        lam_663=lam_663,
        P_full_468=P_full_468,
        P_loo_468=P_loo_468,
        lam_468=lam_468,
        z_cam_raw=z_cam,
    )
    meta = {
        "started_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_subjects": n,
        "mean_jack_std_mm": float(np.mean(jack_std_663) * 10.0),
        "max_jack_std_mm": float(np.max(jack_std_663) * 10.0),
        "perm_invariance_jack_std_mm": perm_max_mm,
        "cache_mb": round(out_npz.stat().st_size / 1e6, 2),
    }
    (OUT_DIR / "step1_2_loo_bank.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("[LOO Bank] DONE:", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
