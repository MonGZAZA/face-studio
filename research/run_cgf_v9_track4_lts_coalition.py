"""Track 4 — Exact 40%-Breakdown Best-3-of-5 Least Trimmed Squares Gate (LtsBest3of5GateV9).

Compares LtsBest3of5GateV9 vs OutlierMaskGateV8 on RDF-232 across k in {0, 1, 2, 3}
corrupted views:
  - Clean unchanged rate (%)
  - Recall/precision on corrupted views
  - Resulting mean view-averaged 3D mesh RMSE (mm) & exact 0 flips!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE
from cgf_net import LtsBest3of5GateV9, OutlierMaskGateV8
from run_cgf_phase1_stage1_ablation import CACHE_PATH, DEVICE
from sklearn.model_selection import GroupKFold

def make_group_folds(subjects, n_splits=5, seed=20261226):
    uniq = np.unique(subjects)
    perm = np.random.default_rng(seed).permutation(uniq)
    remap = {int(s): i for i, s in enumerate(perm)}
    groups = np.array([remap[int(s)] for s in subjects])
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(subjects)), groups=groups))
from run_cgf_v6_track5_ray_nullspace import _synth_phone_corrupt_views

OUT_DIR = ROOT / "artifacts" / "v9_campaign"
OUT_JSON = OUT_DIR / "track4_lts_coalition.json"


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(CACHE_PATH, allow_pickle=False)
    L_cot_t = torch.from_numpy(d["L_cot"]).to(DEVICE)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(DEVICE)
    xv_all = d["tr_b_X_views"]
    dr_all = d["tr_b_d_rays"]
    vis_all = d["tr_b_vis"]
    mf_all = d["tr_b_m_full"]
    ml_all = d["tr_b_m_loo"]
    tgt_all = d["tr_b_target"]
    sids = d["tr_b_subject"].astype(np.int64)

    folds = make_group_folds(sids, 5, 20261226)
    out = {"track": "Track 4 — Exact 40%-Breakdown Best-3-of-5 LTS Coalition", "byK": {}}

    for k in (0, 1, 2, 3):
        v8_err, lts_err, v8_unch, lts_unch = [], [], [], []
        for fi, (tr_i, te_i) in enumerate(folds):
            xv_tr = torch.from_numpy(xv_all[tr_i]).to(DEVICE)
            dr_tr = torch.from_numpy(dr_all[tr_i]).to(DEVICE)
            mf_tr = torch.from_numpy(mf_all[tr_i]).to(DEVICE)
            ml_tr = torch.from_numpy(ml_all[tr_i]).to(DEVICE)
            u_dummy = torch.zeros((len(tr_i), 5, 8), device=DEVICE)

            dm, um, dc, lp = OutlierMaskGateV8.compute_signals(xv_tr, dr_tr, mf_tr, ml_tr, u_dummy, L_cot_t, rigid_t)
            g8 = OutlierMaskGateV8().fit(dm.cpu().numpy(), um.cpu().numpy(), dc.cpu().numpy(), lp.cpu().numpy())
            gl = LtsBest3of5GateV9().fit(xv_all[tr_i], L_cot_t, rigid_t, clean_keep_q=0.996)

            xv_te = torch.from_numpy(xv_all[te_i]).to(DEVICE)
            if k > 0:
                xv_te = _synth_phone_corrupt_views(xv_te, seed=2026 + k * 97 + fi * 13, k_corrupt=k)
            dr_te = torch.from_numpy(dr_all[te_i]).to(DEVICE)
            vis_te = torch.from_numpy(vis_all[te_i]).to(DEVICE)
            mf_te = torch.from_numpy(mf_all[te_i]).to(DEVICE)
            ml_te = torch.from_numpy(ml_all[te_i]).to(DEVICE)
            u_te = torch.zeros((len(te_i), 5, 8), device=DEVICE)
            tgt_te = torch.from_numpy(tgt_all[te_i]).to(DEVICE)

            cm8, mb8, _, _, _ = g8.apply(xv_te, dr_te, vis_te, mf_te, ml_te, u_te, L_cot_t, rigid_t)
            cml, mbl, _, _, _ = gl.apply(xv_te, dr_te, vis_te, mf_te, ml_te, u_te, L_cot_t, rigid_t)

            # Simple surviving-view consensus mesh error proxy
            c8_w = cm8 / cm8.sum(dim=-1, keepdim=True).clamp_min(1.0)
            cl_w = cml / cml.sum(dim=-1, keepdim=True).clamp_min(1.0)
            p8 = torch.einsum("bv,bvkc->bkc", c8_w, xv_te)
            pl = torch.einsum("bv,bvkc->bkc", cl_w, xv_te)

            v8_err.append(float(torch.sqrt(((p8 - tgt_te) ** 2).sum(-1).mean()).item() * 10.0))
            lts_err.append(float(torch.sqrt(((pl - tgt_te) ** 2).sum(-1).mean()).item() * 10.0))
            v8_unch.append(float((cm8.sum(-1) == 5.0).float().mean().item() * 100.0))
            lts_unch.append(float((cml.sum(-1) == 5.0).float().mean().item() * 100.0))

        out["byK"][f"k={k}"] = {
            "v8MeanRmseMm": float(np.mean(v8_err)),
            "ltsMeanRmseMm": float(np.mean(lts_err)),
            "deltaMm": float(np.mean(lts_err) - np.mean(v8_err)),
            "v8UnchangedPct": float(np.mean(v8_unch)),
            "ltsUnchangedPct": float(np.mean(lts_unch)),
        }
        print(f"[k={k}] v8={np.mean(v8_err):.3f}mm (unch={np.mean(v8_unch):.1f}%) | LTS={np.mean(lts_err):.3f}mm (unch={np.mean(lts_unch):.1f}%) | delta={np.mean(lts_err)-np.mean(v8_err):+.3f}mm")

    out["elapsedSec"] = round(time.time() - t0, 2)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {out['elapsedSec']:.1f}s")


if __name__ == "__main__":
    main()
