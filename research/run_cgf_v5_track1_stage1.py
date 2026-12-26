"""Track 1: Projective Ray-Cone, Grazing-Rim Precision & View-Multiplicity Gating (Stage 1 v5).

Strictly evaluates on FULL 5-fold subject-disjoint RDF-232 CV + locked RDF-11 val
(ZERO external peeking for component promotion):
  - T1_0: v3-Stage1 baseline
  - T1_1: + Grazing-Rim 3-axis silhouette-march suppression
  - T1_2: + N_eff & ray-skew spectral damping gate
  - T1_3: + Self-calibrated perspective ray fans
  - T1_4: + 1-step IRLS utility-weighted rigid re-alignment
  - T1_E3: Unsupervised attention inside winning v5 Stage 1

Output: artifacts/v5_campaign/track_1_stage1.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV3,
    DiffAnisoCounterfactualFusionV5,
    local_jacobian_topology_guard,
)
from run_cgf_phase1_stage1_ablation import (
    BASE_SEED,
    CACHE_PATH,
    DEVICE,
    build_pairs,
    eval_utility,
    evaluate,
    paired_boot,
)

OUT_DIR = ROOT / "artifacts" / "v5_campaign"
OUT_JSON = OUT_DIR / "track_1_stage1.json"


def irls_rigid_realign_batch(
    X_views: torch.Tensor,
    m_ref: torch.Tensor,
    u_hat: torch.Tensor,
    alpha_t: torch.Tensor,
    rigid_idx_t: torch.Tensor,
) -> torch.Tensor:
    """1-step utility-weighted rigid Procrustes re-alignment per view (batched, no grad)."""
    bsz, V, _, _ = X_views.shape
    w_r = torch.sigmoid(u_hat) + 0.1                                    # [B, V, 8]
    w_v = torch.einsum("bvr,kr->bvk", w_r, alpha_t)[:, :, rigid_idx_t]  # [B, V, R]
    w_v = w_v / w_v.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    Xr = X_views[:, :, rigid_idx_t, :]                                  # [B, V, R, 3]
    Qr = m_ref[:, rigid_idx_t, :].unsqueeze(1).expand(-1, V, -1, -1)    # [B, V, R, 3]
    pc = (w_v.unsqueeze(-1) * Xr).sum(dim=2, keepdim=True)              # [B, V, 1, 3]
    qc = (w_v.unsqueeze(-1) * Qr).sum(dim=2, keepdim=True)
    P0 = Xr - pc
    Q0 = Qr - qc
    H = torch.einsum("bvr,bvrc,bvrd->bvcd", w_v, Q0, P0)                # [B, V, 3, 3]
    # Fast per-view Umeyama rotation on CPU-safe float32 batched SVD (B*V <= 1160)
    U, S, Vt = torch.linalg.svd(H.reshape(-1, 3, 3).float())
    det = torch.linalg.det(U @ Vt)
    D = torch.eye(3, device=X_views.device).unsqueeze(0).repeat(U.shape[0], 1, 1)
    D[:, 2, 2] = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    R = (U @ D @ Vt).reshape(bsz, V, 3, 3)
    num = (S * D.diagonal(dim1=-2, dim2=-1)).sum(dim=-1).reshape(bsz, V)
    den = (w_v * (P0 ** 2).sum(dim=-1)).sum(dim=-1).clamp_min(1e-8)
    s = (num / den).clamp(0.7, 1.4).view(bsz, V, 1, 1)
    return s * torch.einsum("bvcd,bvkd->bvkc", R, X_views - pc) + qc


def train_t1_stage1(
    name: str,
    b_tr: dict,
    c_tr: dict,
    L_cot_t: torch.Tensor,
    normals_t: torch.Tensor,
    alpha_t: torch.Tensor,
    rigid_t: torch.Tensor,
    use_rim: bool = False,
    use_neff: bool = False,
    use_persp: bool = False,
    use_irls: bool = False,
    is_e3: bool = False,
    seed: int = BASE_SEED,
    lambda_u: float = 0.25,
):
    torch.manual_seed(seed); np.random.seed(seed)
    enc = CounterfactualUtilityEncoder(b_tr["X"].shape[-1], 8, 32).to(DEVICE)
    if name == "T1_0_v3_Stage1":
        fus = DiffAnisoCounterfactualFusionV3(468, 8, L_cot=L_cot_t.cpu(), use_coalition=True).to(DEVICE)
    else:
        fus = DiffAnisoCounterfactualFusionV5(
            468, 8, L_cot=L_cot_t.cpu(), vertex_normals=normals_t.cpu(),
            use_coalition=True, use_rim=use_rim, use_neff_gate=use_neff, use_persp_rays=use_persp,
        ).to(DEVICE)

    t_bX = torch.from_numpy(b_tr["X"]).to(DEVICE)
    t_bXv = torch.from_numpy(b_tr["X_views"]).to(DEVICE)
    t_bd = torch.from_numpy(b_tr["d_rays"]).to(DEVICE)
    t_bvis = torch.from_numpy(b_tr["vis"]).to(DEVICE)
    t_bm = torch.from_numpy(b_tr["m_full"]).to(DEVICE)
    t_bloo = torch.from_numpy(b_tr["m_loo"]).to(DEVICE)
    t_btgt = torch.from_numpy(b_tr["target"]).to(DEVICE)
    n = len(t_bX)

    if not is_e3:
        t_cX = torch.from_numpy(c_tr["X"]).to(DEVICE)
        t_cu = torch.from_numpy(c_tr["u_reg"]).to(DEVICE)
        t_cm = torch.from_numpy(c_tr["u_mask"]).to(DEVICE)
        pa, pb = build_pairs(c_tr["subject"], c_tr["ctx_idx"], c_tr["u_reg"], max_per_ctx=8, seed=seed)
        t_pa = torch.from_numpy(pa).to(DEVICE); t_pb = torch.from_numpy(pb).to(DEVICE)
        opt_u = torch.optim.AdamW(enc.parameters(), lr=3e-3, weight_decay=1e-4)
        enc.train()
        for _ in range(25):
            perm = torch.randperm(len(t_cX), device=DEVICE)
            for s in range(0, len(t_cX), 256):
                ix = perm[s:s + 256]
                _, u_h = enc(t_cX[ix])
                m3 = t_cm[ix].unsqueeze(-1).expand_as(u_h)
                lu = (F.smooth_l1_loss(u_h, t_cu[ix], reduction="none", beta=0.5) * m3).sum() / m3.sum().clamp_min(1.0)
                opt_u.zero_grad(); lu.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt_u.step()
            if len(t_pa) > 0:
                po = torch.randperm(len(t_pa), device=DEVICE)[:1536]
                for s in range(0, len(po), 256):
                    sl = po[s:s + 256]
                    _, ua = enc(t_cX[t_pa[sl]]); _, ub = enc(t_cX[t_pb[sl]])
                    dp = ua[:, 4, :] - ub[:, 4, :]; dt = t_cu[t_pa[sl], 4, :] - t_cu[t_pb[sl], 4, :]
                    valid = (dt.abs() > 0.05).float()
                    lr_ = (F.softplus(-torch.sign(dt) * dp) * valid).sum() / valid.sum().clamp_min(1.0)
                    opt_u.zero_grad(); (0.5 * lr_).backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt_u.step()

        opt_j = torch.optim.AdamW([
            {"params": enc.parameters(), "lr": 4e-4, "weight_decay": 1e-4},
            {"params": fus.parameters(), "lr": 0.04, "weight_decay": 0.0},
        ])
        enc.train(); fus.train()
        bs = 64  # keeps peak VRAM well under 1.0 GB
        for _ in range(90):
            perm = torch.randperm(n, device=DEVICE)
            for s in range(0, n, bs):
                ix = perm[s:s + bs]
                _, u_b = enc(t_bX[ix])
                xv_in = irls_rigid_realign_batch(t_bXv[ix], t_bm[ix], u_b.detach(), alpha_t, rigid_t) if use_irls else t_bXv[ix]
                x_s1 = fus(xv_in, t_bd[ix], t_bvis[ix], t_bm[ix], t_bloo[ix], u_b, alpha_t)[0]
                l_rec = ((x_s1 - t_btgt[ix]) ** 2).mean()
                cx_ix = torch.randint(0, len(t_cX), (128,), device=DEVICE)
                _, u_c = enc(t_cX[cx_ix]); m3 = t_cm[cx_ix].unsqueeze(-1).expand_as(u_c)
                lu = (F.smooth_l1_loss(u_c, t_cu[cx_ix], reduction="none", beta=0.5) * m3).sum() / m3.sum().clamp_min(1.0)
                lr_ = torch.tensor(0.0, device=DEVICE)
                if len(t_pa) > 0:
                    ps = torch.randint(0, len(t_pa), (128,), device=DEVICE)
                    _, ua = enc(t_cX[t_pa[ps]]); _, ub = enc(t_cX[t_pb[ps]])
                    dp = ua[:, 4, :] - ub[:, 4, :]; dt = t_cu[t_pa[ps], 4, :] - t_cu[t_pb[ps], 4, :]
                    valid = (dt.abs() > 0.05).float()
                    lr_ = (F.softplus(-torch.sign(dt) * dp) * valid).sum() / valid.sum().clamp_min(1.0)
                loss = l_rec + lambda_u * (lu + 0.5 * lr_)
                opt_j.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(fus.parameters()), 1.0)
                opt_j.step()
    else:
        opt = torch.optim.AdamW(list(enc.parameters()) + list(fus.parameters()), lr=3e-3, weight_decay=1e-4)
        enc.train(); fus.train()
        for _ in range(90):
            perm = torch.randperm(n, device=DEVICE)
            for s in range(0, n, 64):
                ix = perm[s:s + 64]
                _, u_b = enc(t_bX[ix])
                xv_in = irls_rigid_realign_batch(t_bXv[ix], t_bm[ix], u_b.detach(), alpha_t, rigid_t) if use_irls else t_bXv[ix]
                x_s1 = fus(xv_in, t_bd[ix], t_bvis[ix], t_bm[ix], t_bloo[ix], u_b, alpha_t)[0]
                loss = ((x_s1 - t_btgt[ix]) ** 2).mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(fus.parameters()), 1.0)
                opt.step()

    enc.eval(); fus.eval()
    return enc, fus


@torch.no_grad()
def infer_t1(enc, fus, b_ev, alpha_t, faces_t, adj_t, rigid_t, use_irls=False):
    tX = torch.from_numpy(b_ev["X"]).to(DEVICE)
    tXv = torch.from_numpy(b_ev["X_views"]).to(DEVICE)
    tdr = torch.from_numpy(b_ev["d_rays"]).to(DEVICE)
    tvs = torch.from_numpy(b_ev["vis"]).to(DEVICE)
    tmf = torch.from_numpy(b_ev["m_full"]).to(DEVICE)
    tml = torch.from_numpy(b_ev["m_loo"]).to(DEVICE)
    _, u = enc(tX)
    xv_in = irls_rigid_realign_batch(tXv, tmf, u, alpha_t, rigid_t) if use_irls else tXv
    xs1 = fus(xv_in, tdr, tvs, tmf, tml, u, alpha_t)[0]
    xs, rt, fl = local_jacobian_topology_guard(tmf, xs1 - tmf, faces_t, adj_t, 0.10, 12)
    assert int(fl.sum().item()) == 0
    return xs.cpu().numpy(), rt.cpu().numpy(), fl.cpu().numpy()


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(CACHE_PATH, allow_pickle=False)
    faces_np = d["triangles"].astype(np.int64)
    normals_np = compute_vertex_normals(d["template"].astype(np.float64), faces_np).astype(np.float32)
    normals_t = torch.from_numpy(normals_np).to(DEVICE)
    faces_t = torch.from_numpy(faces_np).to(DEVICE)
    L_cot_t = torch.from_numpy(d["L_cot"]).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE)
    alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(DEVICE)
    region_labels = d["region_labels"]
    region_names = d["region_names"]
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(region_names))]

    def sb(p, ix=None):
        keys = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")
        return {k: (d[f"{p}_b_{k}"][ix] if ix is not None else d[f"{p}_b_{k}"]) for k in keys}

    def sc(p, ix=None):
        keys = ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")
        return {k: (d[f"{p}_c_{k}"][ix] if ix is not None else d[f"{p}_c_{k}"]) for k in keys}

    tr_b = sb("tr"); va_b = sb("va"); tr_c = sc("tr"); va_c = sc("va")
    folds = list(GroupKFold(n_splits=5).split(tr_b["X"], groups=tr_b["subject"]))

    configs = (
        ("T1_0_v3_Stage1", False, False, False, False, False),
        ("T1_1_Rim", True, False, False, False, False),
        ("T1_2_Rim_Neff", True, True, False, False, False),
        ("T1_3_Rim_Neff_Persp", True, True, True, False, False),
        ("T1_4_All_IRLS", True, True, True, True, False),
        ("T1_E3_All", True, True, True, False, True),
    )

    cv_res, cv_ps, val_res = {}, {}, {}
    for name, u_rim, u_neff, u_persp, u_irls, is_e3 in configs:
        oof = np.zeros_like(tr_b["m_full"]); oof_rt = np.zeros(len(tr_b["X"])); oof_fl = np.zeros(len(tr_b["X"])); rhos = []
        for fi, (tr_bi, te_bi) in enumerate(folds):
            tr_s = set(tr_b["subject"][tr_bi].tolist()); te_s = set(tr_b["subject"][te_bi].tolist())
            tr_ci = np.flatnonzero(np.isin(tr_c["subject"], list(tr_s)))
            te_ci = np.flatnonzero(np.isin(tr_c["subject"], list(te_s)))
            enc, fus = train_t1_stage1(name, sb("tr", tr_bi), sc("tr", tr_ci), L_cot_t, normals_t, alpha_t, rigid_t, u_rim, u_neff, u_persp, u_irls, is_e3, seed=BASE_SEED + fi)
            xp, rt, fl = infer_t1(enc, fus, sb("tr", te_bi), alpha_t, faces_t, adj_t, rigid_t, use_irls=u_irls)
            oof[te_bi] = xp; oof_rt[te_bi] = rt; oof_fl[te_bi] = fl
            rhos.append(eval_utility(enc, sc("tr", te_ci))[0])
        ev = evaluate(oof, tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, oof_rt, oof_fl)
        ev["utilitySpearman"] = float(np.mean(rhos))
        cv_res[name] = {k: v for k, v in ev.items() if k != "_perSubject"}
        cv_ps[name] = ev["_perSubject"]

        enc, fus = train_t1_stage1(name, tr_b, tr_c, L_cot_t, normals_t, alpha_t, rigid_t, u_rim, u_neff, u_persp, u_irls, is_e3, seed=BASE_SEED)
        xp_v, rt_v, fl_v = infer_t1(enc, fus, va_b, alpha_t, faces_t, adj_t, rigid_t, use_irls=u_irls)
        ev_v = evaluate(xp_v, va_b["target"], va_b["ref_ratio"], region_indices, region_names, rt_v, fl_v)
        val_res[name] = {k: v for k, v in ev_v.items() if k != "_perSubject"}
        print(
            f"[CV {name:20s}] whole={ev['wholeRmseMm']:.3f}mm nose={ev['noseRmseMm']:.3f}mm "
            f"tip={ev['tipProjSlope']:.3f} alar={ev['alarSlope']:.3f} "
            f"ref={ev['refRatioMapePercent']:.3f}% tgt={ev['targetRatioMapePercent']:.3f}% "
            f"uRs={ev['utilitySpearman']:.3f} ret={ev['meanDisplacementRetention']:.3f} flips={ev['totalTopologyFlips']}"
        )

    comps = {}
    for name in ("T1_1_Rim", "T1_2_Rim_Neff", "T1_3_Rim_Neff_Persp", "T1_4_All_IRLS"):
        comps[f"{name}_minus_v3"] = {m: paired_boot(cv_ps[name][m], cv_ps["T1_0_v3_Stage1"][m]) for m in ("whole", "nose")}

    report = {
        "track": "Track 1 — Projective Ray-Cone, Grazing-Rim Precision & View-Multiplicity Gating",
        "fiveFoldCV_n232": cv_res,
        "lockedValidation_n11": val_res,
        "pairedBootstrapCV_n232": comps,
        "peakVramMb": float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0,
        "runtimeSeconds": float(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} in {time.time() - t0:.1f}s (peak VRAM {report['peakVramMb']:.1f} MB)")


if __name__ == "__main__":
    main()
