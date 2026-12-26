"""Phase 1: Trace-Normalized Rayleigh-Wiener Spectral Stereo Fusion (CGF-v4-Stage1).

Compares on 5-fold RDF-232 CV + locked RDF-11 val + zero-shot AST-Face (n=96),
3dMDLab (8 scans), Multiface (n=8), and Pan Shot (n=15):
  - B0
  - v3-Stage1 (static isotropic mu_k I_3)
  - v4-S1-E3-Control (unsupervised attention inside v4 rational operator)
  - v4-Stage1-Rational (W_k = P~^2 (P~^2 + kappa^2 I)^-1)
  - v4-Stage1-Spectral (explicit symmetric 3x3 eigendecomposition)

Also runs View-Count & Baseline Scaling Study (N in {2, 3, 4, 5} views and narrow vs wide yaw)
on locked RDF-11 val using the winning Stage 1 operator.

Output: artifacts/v4_campaign/phase_1_stage1.json
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_view_geometry
from cgf_net import (
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV3,
    DiffAnisoCounterfactualFusionV4,
    local_jacobian_topology_guard,
    perspective_unwarp_views,
)
from evaluate_detector_regional_blend_multiface import load_external
from run_cgf_phase1_stage1_ablation import (
    BASE_SEED,
    CACHE_PATH,
    DATA,
    DEVICE,
    build_pairs,
    eval_utility,
    evaluate,
    mesh_ratio,
    paired_boot,
    whole_rmse_mm,
)
from run_cgf_phase3_external_transfer import MULTIFACE_COHORTS, build_view_features_from_lm
from score_3dmdlab_face_studio_surface import MP_ANCHORS

OUT_DIR = ROOT / "artifacts" / "v4_campaign"
OUT_JSON = OUT_DIR / "phase_1_stage1.json"


def train_s1(
    kind: str,
    b_tr: dict,
    c_tr: dict,
    L_cot_t: torch.Tensor,
    alpha_t: torch.Tensor,
    seed: int = BASE_SEED,
    lambda_u: float = 0.25,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    in_feat = b_tr["X"].shape[-1]
    enc = CounterfactualUtilityEncoder(in_features=in_feat, n_regions=8, embed_dim=32).to(DEVICE)
    if kind == "v3-Stage1":
        fusion = DiffAnisoCounterfactualFusionV3(468, 8, L_cot=L_cot_t.cpu(), use_coalition=True).to(DEVICE)
    elif kind == "v4-Stage1-Spectral":
        fusion = DiffAnisoCounterfactualFusionV4(468, 8, L_cot=L_cot_t.cpu(), use_coalition=True, filter_mode="spectral").to(DEVICE)
    else:
        fusion = DiffAnisoCounterfactualFusionV4(468, 8, L_cot=L_cot_t.cpu(), use_coalition=True, filter_mode="rational").to(DEVICE)

    t_bX = torch.from_numpy(b_tr["X"]).to(DEVICE)
    t_bXv = torch.from_numpy(b_tr["X_views"]).to(DEVICE)
    t_bd = torch.from_numpy(b_tr["d_rays"]).to(DEVICE)
    t_bvis = torch.from_numpy(b_tr["vis"]).to(DEVICE)
    t_bm = torch.from_numpy(b_tr["m_full"]).to(DEVICE)
    t_bloo = torch.from_numpy(b_tr["m_loo"]).to(DEVICE)
    t_btgt = torch.from_numpy(b_tr["target"]).to(DEVICE)

    if kind == "v4-S1-E3-Control":
        opt = torch.optim.AdamW(list(enc.parameters()) + list(fusion.parameters()), lr=3e-3, weight_decay=1e-4)
        enc.train(); fusion.train()
        for _ in range(90):
            _, u_hat = enc(t_bX)
            x_s1 = fusion(t_bXv, t_bd, t_bvis, t_bm, t_bloo, u_hat, alpha_t)[0]
            loss = ((x_s1 - t_btgt) ** 2).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(fusion.parameters()), 1.0)
            opt.step()
    else:
        t_cX = torch.from_numpy(c_tr["X"]).to(DEVICE)
        t_cu = torch.from_numpy(c_tr["u_reg"]).to(DEVICE)
        t_cm = torch.from_numpy(c_tr["u_mask"]).to(DEVICE)
        pa, pb = build_pairs(c_tr["subject"], c_tr["ctx_idx"], c_tr["u_reg"], max_per_ctx=8, seed=seed)
        t_pa = torch.from_numpy(pa).to(DEVICE)
        t_pb = torch.from_numpy(pb).to(DEVICE)

        opt_u = torch.optim.AdamW(enc.parameters(), lr=3e-3, weight_decay=1e-4)
        enc.train()
        for _ in range(25):
            perm = torch.randperm(len(t_cX), device=DEVICE)
            for s in range(0, len(t_cX), 256):
                ix = perm[s:s + 256]
                _, u_hat = enc(t_cX[ix])
                mask3 = t_cm[ix].unsqueeze(-1).expand_as(u_hat)
                loss_u = (F.smooth_l1_loss(u_hat, t_cu[ix], reduction="none", beta=0.5) * mask3).sum() / mask3.sum().clamp_min(1.0)
                opt_u.zero_grad(); loss_u.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt_u.step()
            if len(t_pa) > 0:
                po = torch.randperm(len(t_pa), device=DEVICE)[:1536]
                for s in range(0, len(po), 256):
                    sl = po[s:s + 256]
                    _, ua = enc(t_cX[t_pa[sl]])
                    _, ub = enc(t_cX[t_pb[sl]])
                    dp = ua[:, 4, :] - ub[:, 4, :]
                    dt = t_cu[t_pa[sl], 4, :] - t_cu[t_pb[sl], 4, :]
                    valid = (dt.abs() > 0.05).float()
                    loss_r = (F.softplus(-torch.sign(dt) * dp) * valid).sum() / valid.sum().clamp_min(1.0)
                    opt_u.zero_grad(); (0.5 * loss_r).backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt_u.step()

        opt_j = torch.optim.AdamW([
            {"params": enc.parameters(), "lr": 4e-4, "weight_decay": 1e-4},
            {"params": fusion.parameters(), "lr": 0.04, "weight_decay": 0.0},
        ])
        enc.train(); fusion.train()
        for _ in range(90):
            _, u_base = enc(t_bX)
            x_s1 = fusion(t_bXv, t_bd, t_bvis, t_bm, t_bloo, u_base, alpha_t)[0]
            loss_rec = ((x_s1 - t_btgt) ** 2).mean()
            cx_ix = torch.randint(0, len(t_cX), (256,), device=DEVICE)
            _, u_c = enc(t_cX[cx_ix])
            mask3 = t_cm[cx_ix].unsqueeze(-1).expand_as(u_c)
            loss_u = (F.smooth_l1_loss(u_c, t_cu[cx_ix], reduction="none", beta=0.5) * mask3).sum() / mask3.sum().clamp_min(1.0)
            loss_r = torch.tensor(0.0, device=DEVICE)
            if len(t_pa) > 0:
                ps = torch.randint(0, len(t_pa), (256,), device=DEVICE)
                _, ua = enc(t_cX[t_pa[ps]])
                _, ub = enc(t_cX[t_pb[ps]])
                dp = ua[:, 4, :] - ub[:, 4, :]
                dt = t_cu[t_pa[ps], 4, :] - t_cu[t_pb[ps], 4, :]
                valid = (dt.abs() > 0.05).float()
                loss_r = (F.softplus(-torch.sign(dt) * dp) * valid).sum() / valid.sum().clamp_min(1.0)
            loss = loss_rec + lambda_u * (loss_u + 0.5 * loss_r)
            opt_j.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(fusion.parameters()), 1.0)
            opt_j.step()

    enc.eval(); fusion.eval()
    return enc, fusion


@torch.no_grad()
def infer_s1(enc, fusion, b_eval: dict, alpha_t, faces_t, adj_t):
    t_bX = torch.from_numpy(b_eval["X"]).to(DEVICE)
    t_bXv = torch.from_numpy(b_eval["X_views"]).to(DEVICE)
    t_bd = torch.from_numpy(b_eval["d_rays"]).to(DEVICE)
    t_bvis = torch.from_numpy(b_eval["vis"]).to(DEVICE)
    t_bm = torch.from_numpy(b_eval["m_full"]).to(DEVICE)
    t_bloo = torch.from_numpy(b_eval["m_loo"]).to(DEVICE)
    _, u = enc(t_bX)
    x_s1 = fusion(t_bXv, t_bd, t_bvis, t_bm, t_bloo, u, alpha_t)[0]
    x_safe, ret, flips = local_jacobian_topology_guard(t_bm, x_s1 - t_bm, faces_t, adj_t, min_ratio=0.10, steps=12)
    return x_safe.cpu().numpy(), ret.cpu().numpy(), flips.cpu().numpy()


@torch.no_grad()
def infer_s1_single(enc, fusion, f20, xv, dr, vs, m_full, m_loo, alpha_t, faces_t, adj_t):
    tX = torch.from_numpy(f20[None]).float().to(DEVICE)
    tXv = torch.from_numpy(xv[None]).float().to(DEVICE)
    tdr = torch.from_numpy(dr[None]).float().to(DEVICE)
    tvs = torch.from_numpy(vs[None]).float().to(DEVICE)
    tmf = torch.from_numpy(m_full[None]).float().to(DEVICE)
    tml = torch.from_numpy(m_loo[None]).float().to(DEVICE) if m_loo is not None else None
    _, u = enc(tX)
    x_s1 = fusion(tXv, tdr, tvs, tmf, tml, u, alpha_t)[0]
    x_safe, ret, flips = local_jacobian_topology_guard(tmf, x_s1 - tmf, faces_t, adj_t, min_ratio=0.10, steps=12)
    return x_safe[0].cpu().numpy().astype(np.float64), float(ret.item()), int(flips.item())


def eval_externals(models, region_indices, faces_np, alpha_t, faces_t, adj_t):
    ext = {"multiface_n8": {}, "ibug3dmdlab_8scans": {}, "panshot_n15": {}, "astFace_n96": {}}

    # Multiface
    mf_samples = []
    for cohort in MULTIFACE_COHORTS:
        cdir = DATA / cohort
        if not cdir.exists(): continue
        for item in load_external(cdir):
            sid = int(item["subject"])
            cands = item["candidates"]
            base_m = np.asarray(cands["baseline"], dtype=np.float64).reshape(468, 3)
            views = [int(v) for v in item["views_by_id"]["baseline"]]
            if len(views) != 5: continue
            vlm = [(np.asarray(item["landmarks"][(sid, v)]["landmarks"], dtype=np.float64),
                    float(item["landmarks"][(sid, v)].get("width", 1024)),
                    float(item["landmarks"][(sid, v)].get("height", 1024))) for v in views]
            m_loo = np.stack([base_m.copy() for _ in range(5)], axis=0).astype(np.float32)
            for k in range(5):
                dc = [c for c in cands if c.startswith(f"drop{k}-")]
                if dc: m_loo[k] = np.mean([cands[c] for c in dc], axis=0).astype(np.float32)
            xv, dr, vs, _ = compute_view_geometry(vlm, base_m, faces_np)
            f20 = build_view_features_from_lm(vlm, xv, dr, base_m, m_loo, region_indices)
            mf_samples.append((base_m, m_loo, xv, dr, vs, f20, float(item["targetRatio"])))

    # 3dMDLab
    lm_doc = json.loads((DATA / "3dmdlab-face-studio-landmarks.json").read_text(encoding="utf-8"))
    mesh_doc = json.loads((DATA / "3dmdlab-face-studio-meshes.json").read_text(encoding="utf-8"))
    lm_by_sv = {(int(r["subject"]), int(r["view"])): (np.asarray(r["landmarks"], dtype=np.float64), float(r["width"]), float(r["height"])) for r in lm_doc["rows"]}
    with (DATA.parent / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as st:
        lsfm_idx = np.asarray(pickle.load(st), dtype=np.int64)
    rr = json.loads((DATA / "3dmdlab-real" / "reference-ratios.json").read_text(encoding="utf-8"))
    refs_by_s: dict[int, list] = {}
    for row in rr["rows"]: refs_by_s.setdefault(int(row["subject"]), []).append(row)

    def chamfer_pct(pred_m, scan_v, scan_anc):
        P = pred_m[np.asarray(MP_ANCHORS)]; Q = scan_anc
        pc = P.mean(axis=0); qc = Q.mean(axis=0); P0 = P - pc; Q0 = Q - qc
        u, sig, vt = np.linalg.svd(Q0.T @ P0); dm = np.eye(3)
        if np.linalg.det(u @ vt) < 0: dm[2, 2] = -1.0
        R = u @ dm @ vt; s = float(np.sum(sig * np.diag(dm)) / max(np.sum(P0 * P0), 1e-10))
        p_al = s * (pred_m @ R.T) + (qc - s * (R @ pc))
        iwd = max(float(np.linalg.norm(scan_anc[2] - scan_anc[3])), 1e-8)
        nc = scan_anc[:2].mean(axis=0)
        s_roi = scan_v[np.linalg.norm(scan_v - nc, axis=1) < 0.9 * iwd]
        if len(s_roi) < 100: s_roi = scan_v
        p_surf = trimesh.Trimesh(vertices=p_al, faces=faces_np, process=False).sample(8000, seed=42)
        p_roi = p_surf[np.linalg.norm(p_surf - nc, axis=1) < 0.9 * iwd]
        if len(p_roi) < 100: p_roi = p_surf
        return float(0.5 * (cKDTree(s_roi).query(p_roi)[0].mean() + cKDTree(p_roi).query(s_roi)[0].mean()) / iwd * 100.0)

    # PanShot
    raw_doc = json.loads((DATA / "realdenseface-anchor-corrected-panshot-raw-inputs.json").read_text(encoding="utf-8"))
    pf_rep = {int(r["subject"]): r for r in json.loads((DATA / "pan-shot-final" / "face-studio-replay.json").read_text(encoding="utf-8"))["rows"]}
    pr_rep = {int(r["subject"]): r for r in json.loads((DATA / "pan-shot-fresh" / "face-studio-replay.json").read_text(encoding="utf-8"))["rows"]}
    replays = {"pan-shot-final": pf_rep, "pan-shot-fresh": pr_rep}
    ps_samples = []
    for cohort, rows in raw_doc["rows"].items():
        rmap = replays.get(cohort, {})
        for r in rows:
            sid = int(r["subject"]); rep = rmap.get(sid)
            if rep is None or len(rep["landmarks"]) != 5: continue
            base_m = np.asarray(r["rawPositionsCm"], dtype=np.float64).reshape(468, 3)
            vlm = [(np.asarray(lm, dtype=np.float64).reshape(468, 3), 1024.0, 1024.0) for lm in rep["landmarks"]]
            xv, dr, vs, _ = compute_view_geometry(vlm, base_m, faces_np)
            xv_u = perspective_unwarp_views(xv, RIGID_UPPER_FACE, n_steps=3)
            f20 = build_view_features_from_lm(vlm, xv_u, dr, base_m, None, region_indices)
            ps_samples.append((base_m, xv_u, dr, vs, f20, float(r["referenceRatio"])))

    # AST-Face
    ast_rep = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text(encoding="utf-8"))
    reg_all = np.fromfile(DATA / "ast-face" / "registered.f32", dtype=np.float32).reshape(-1, 468, 3)
    fa_all = np.fromfile(DATA / "ast-face" / "fused_arc.f32", dtype=np.float32).reshape(len(reg_all), 3, 468, 3)
    bm = json.loads((DATA / "five-view-mesh-benchmark.json").read_text(encoding="utf-8"))
    bm_subjs = {int(r["subject"]): r for r in bm["rows"]}
    ast_samples = []
    for row in ast_rep["rows"]:
        sid = int(row["subject"])
        if sid not in bm_subjs or sid >= len(reg_all) or len(row["landmarks"]) != 5: continue
        gt = reg_all[sid].astype(np.float64); base_m = fa_all[sid, 0].astype(np.float64)
        vlm = [(np.asarray(lm, dtype=np.float64).reshape(468, 3), 1024.0, 1024.0) for lm in row["landmarks"]]
        xv, dr, vs, _ = compute_view_geometry(vlm, base_m, faces_np)
        f20 = build_view_features_from_lm(vlm, xv, dr, base_m, None, region_indices)
        ast_samples.append((base_m, gt, xv, dr, vs, f20))

    nose_idx = region_indices[3]
    for name in ("B0", "v3-Stage1", "v4-S1-E3-Control", "v4-Stage1-Rational", "v4-Stage1-Spectral"):
        # MF
        apes, flips = [], 0
        for base_m, m_loo, xv, dr, vs, f20, tr_r in mf_samples:
            pred, fl = (base_m, 0) if name == "B0" else infer_s1_single(*models[name], f20, xv, dr, vs, base_m, m_loo, alpha_t, faces_t, adj_t)[::2]
            apes.append(abs(mesh_ratio(pred) / tr_r - 1.0) * 100.0); flips += fl
        ext["multiface_n8"][name] = {"refRatioMape": float(np.mean(apes)), "totalFlips": int(flips)}

        # 3dMDLab
        rats, surfs, flips = [], [], 0
        for srow in mesh_doc["rows"]:
            sid = int(srow["subject"])
            base_m = np.asarray(srow["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
            v0, v1 = lm_by_sv.get((sid, 0)), lm_by_sv.get((sid, 1))
            if v0 is None or v1 is None: continue
            xv, dr, vs, _ = compute_view_geometry([v0, v1], base_m, faces_np)
            f20 = build_view_features_from_lm([v0, v1], xv, dr, base_m, None, region_indices)
            pred, fl = (base_m, 0) if name == "B0" else infer_s1_single(*models[name], f20, xv, dr, vs, base_m, None, alpha_t, faces_t, adj_t)[::2]
            flips += fl
            for ref_row in refs_by_s.get(sid, []):
                rp = DATA / "3dmdlab-real" / ref_row["scan"].replace("\\", "/")
                if not rp.exists(): continue
                sv = np.asarray(trimesh.load(str(rp), process=False).vertices, dtype=np.float64)
                anc = sv[lsfm_idx][np.asarray((31, 35, 39, 42), dtype=np.int64)]
                rats.append(abs(mesh_ratio(pred) / float(ref_row["ratio"]) - 1.0) * 100.0)
                surfs.append(chamfer_pct(pred, sv, anc))
        ext["ibug3dmdlab_8scans"][name] = {"ratioMape": float(np.mean(rats)), "nasalSurfaceIwd": float(np.mean(surfs)), "totalFlips": int(flips)}

        # PanShot
        apes, flips = [], 0
        for base_m, xv, dr, vs, f20, tr_r in ps_samples:
            pred, fl = (base_m, 0) if name == "B0" else infer_s1_single(*models[name], f20, xv, dr, vs, base_m, None, alpha_t, faces_t, adj_t)[::2]
            apes.append(abs(mesh_ratio(pred) / tr_r - 1.0) * 100.0); flips += fl
        ext["panshot_n15"][name] = {"ratioMape": float(np.mean(apes)), "totalFlips": int(flips)}

        # AST-Face
        wholes, noses, flips = [], [], 0
        for base_m, gt, xv, dr, vs, f20 in ast_samples:
            pred, fl = (base_m, 0) if name == "B0" else infer_s1_single(*models[name], f20, xv, dr, vs, base_m, None, alpha_t, faces_t, adj_t)[::2]
            wholes.append(whole_rmse_mm(pred, gt))
            noses.append(float(np.sqrt(np.mean(np.sum((pred[nose_idx] - gt[nose_idx]) ** 2, axis=1))) * 10.0))
            flips += fl
        ext["astFace_n96"][name] = {"wholeRmseMm": float(np.mean(wholes)), "noseRmseMm": float(np.mean(noses)), "totalFlips": int(flips)}

        print(
            f"[EXT {name:18s}] AST={ext['astFace_n96'][name]['wholeRmseMm']:.3f}/{ext['astFace_n96'][name]['noseRmseMm']:.3f}mm "
            f"3dMD={ext['ibug3dmdlab_8scans'][name]['ratioMape']:.3f}%/{ext['ibug3dmdlab_8scans'][name]['nasalSurfaceIwd']:.3f}%IWD "
            f"MF={ext['multiface_n8'][name]['refRatioMape']:.3f}% PS={ext['panshot_n15'][name]['ratioMape']:.3f}%"
        )
    return ext


def view_count_scaling_study(enc, fus, va_b, alpha_t, faces_t, adj_t, region_indices, region_names):
    """Evaluate winning Stage 1 across N in {2, 3, 4, 5} views + narrow vs wide yaw on RDF-11."""
    out = {}
    n_subj = len(va_b["subject"])
    for k in (2, 3, 4, 5):
        preds_all = []
        for i in range(n_subj):
            # Pick k views maximizing yaw spread (greedy farthest-point on d_rays)
            dr = va_b["d_rays"][i]
            sel = [0]
            while len(sel) < k:
                dists = np.min(1.0 - np.abs(dr @ dr[sel].T), axis=1)
                for s in sel: dists[s] = -1.0
                sel.append(int(np.argmax(dists)))
            p, _, _ = infer_s1_single(
                enc, fus,
                va_b["X"][i, sel], va_b["X_views"][i, sel], dr[sel], va_b["vis"][i, sel],
                va_b["m_full"][i], None, alpha_t, faces_t, adj_t,
            )
            preds_all.append(p)
        preds_arr = np.stack(preds_all, axis=0)
        ev = evaluate(preds_arr, va_b["target"], va_b["ref_ratio"], region_indices, region_names)
        out[f"N={k}_wide"] = {"wholeRmseMm": ev["wholeRmseMm"], "noseRmseMm": ev["noseRmseMm"], "tipSlope": ev["tipProjSlope"], "alarSlope": ev["alarSlope"]}

    # Narrow 3-view subset (closest 3 rays to view 0)
    preds_n = []
    for i in range(n_subj):
        dr = va_b["d_rays"][i]
        sims = np.abs(dr @ dr[0])
        sel = np.argsort(-sims)[:3].tolist()
        p, _, _ = infer_s1_single(enc, fus, va_b["X"][i, sel], va_b["X_views"][i, sel], dr[sel], va_b["vis"][i, sel], va_b["m_full"][i], None, alpha_t, faces_t, adj_t)
        preds_n.append(p)
    evn = evaluate(np.stack(preds_n, axis=0), va_b["target"], va_b["ref_ratio"], region_indices, region_names)
    out["N=3_narrow"] = {"wholeRmseMm": evn["wholeRmseMm"], "noseRmseMm": evn["noseRmseMm"], "tipSlope": evn["tipProjSlope"], "alarSlope": evn["alarSlope"]}
    print("View-count scaling (RDF-11):", json.dumps(out, indent=2))
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(CACHE_PATH, allow_pickle=False)
    faces_np = d["triangles"].astype(np.int64)
    faces_t = torch.from_numpy(faces_np).to(DEVICE)
    L_cot_t = torch.from_numpy(d["L_cot"]).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE)
    alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    region_labels = d["region_labels"]
    region_names = d["region_names"]
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(region_names))]

    def slice_b(p, ix=None):
        keys = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")
        return {k: (d[f"{p}_b_{k}"][ix] if ix is not None else d[f"{p}_b_{k}"]) for k in keys}

    def slice_c(p, ix=None):
        keys = ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")
        return {k: (d[f"{p}_c_{k}"][ix] if ix is not None else d[f"{p}_c_{k}"]) for k in keys}

    tr_b = slice_b("tr"); va_b = slice_b("va")
    tr_c = slice_c("tr"); va_c = slice_c("va")
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(tr_b["X"], groups=tr_b["subject"]))

    cv_res, val_res, cv_ps, full_models = {}, {}, {}, {}
    b0_cv = evaluate(tr_b["m_full"], tr_b["target"], tr_b["ref_ratio"], region_indices, region_names)
    b0_va = evaluate(va_b["m_full"], va_b["target"], va_b["ref_ratio"], region_indices, region_names)
    cv_res["B0"] = {k: v for k, v in b0_cv.items() if k != "_perSubject"}
    cv_ps["B0"] = b0_cv["_perSubject"]
    val_res["B0"] = {k: v for k, v in b0_va.items() if k != "_perSubject"}

    kinds = ("v3-Stage1", "v4-S1-E3-Control", "v4-Stage1-Rational", "v4-Stage1-Spectral")
    for kind in kinds:
        oof = np.zeros_like(tr_b["m_full"])
        oof_ret = np.zeros(len(tr_b["X"]))
        oof_fl = np.zeros(len(tr_b["X"]))
        rhos = []
        for fi, (tr_bi, te_bi) in enumerate(folds):
            tr_subjs = set(tr_b["subject"][tr_bi].tolist())
            te_subjs = set(tr_b["subject"][te_bi].tolist())
            tr_ci = np.flatnonzero(np.isin(tr_c["subject"], list(tr_subjs)))
            te_ci = np.flatnonzero(np.isin(tr_c["subject"], list(te_subjs)))
            enc, fus = train_s1(kind, slice_b("tr", tr_bi), slice_c("tr", tr_ci), L_cot_t, alpha_t, seed=BASE_SEED + fi)
            xp, rt, fl = infer_s1(enc, fus, slice_b("tr", te_bi), alpha_t, faces_t, adj_t)
            oof[te_bi] = xp; oof_ret[te_bi] = rt; oof_fl[te_bi] = fl
            rhos.append(eval_utility(enc, slice_c("tr", te_ci))[0])
        ev = evaluate(oof, tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, oof_ret, oof_fl)
        ev["utilitySpearman"] = float(np.mean(rhos))
        cv_res[kind] = {k: v for k, v in ev.items() if k != "_perSubject"}
        cv_ps[kind] = ev["_perSubject"]
        print(
            f"[CV {kind:18s}] whole={ev['wholeRmseMm']:.3f}mm nose={ev['noseRmseMm']:.3f}mm "
            f"tipSlope={ev['tipProjSlope']:.3f} alarSlope={ev['alarSlope']:.3f} "
            f"ref={ev['refRatioMapePercent']:.3f}% tgt={ev['targetRatioMapePercent']:.3f}% "
            f"uRs={ev['utilitySpearman']:.3f} ret={ev['meanDisplacementRetention']:.3f} flips={ev['totalTopologyFlips']}"
        )

        # Full 232-train -> RDF-11 val + external eval
        enc, fus = train_s1(kind, tr_b, tr_c, L_cot_t, alpha_t, seed=BASE_SEED)
        xp_va, rt_va, fl_va = infer_s1(enc, fus, va_b, alpha_t, faces_t, adj_t)
        ev_v = evaluate(xp_va, va_b["target"], va_b["ref_ratio"], region_indices, region_names, rt_va, fl_va)
        ev_v["utilitySpearman"] = eval_utility(enc, va_c)[0]
        val_res[kind] = {k: v for k, v in ev_v.items() if k != "_perSubject"}
        full_models[kind] = (enc, fus)
        print(f"[VA {kind:18s}] whole={ev_v['wholeRmseMm']:.3f}mm nose={ev_v['noseRmseMm']:.3f}mm tipSlope={ev_v['tipProjSlope']:.3f} alarSlope={ev_v['alarSlope']:.3f} flips={ev_v['totalTopologyFlips']}")

    ext = eval_externals(full_models, region_indices, faces_np, alpha_t, faces_t, adj_t)
    scaling = view_count_scaling_study(*full_models["v4-Stage1-Rational"], va_b, alpha_t, faces_t, adj_t, region_indices, region_names)

    comps = {
        "v4_Rational_minus_v3": {m: paired_boot(cv_ps["v4-Stage1-Rational"][m], cv_ps["v3-Stage1"][m]) for m in ("whole", "nose")},
        "v4_Rational_minus_E3": {m: paired_boot(cv_ps["v4-Stage1-Rational"][m], cv_ps["v4-S1-E3-Control"][m]) for m in ("whole", "nose")},
        "v4_Spectral_minus_v4_Rational": {m: paired_boot(cv_ps["v4-Stage1-Spectral"][m], cv_ps["v4-Stage1-Rational"][m]) for m in ("whole", "nose")},
    }

    report = {
        "phase": "Phase 1 — Trace-Normalized Rayleigh-Wiener Spectral Stereo Fusion",
        "fiveFoldCV_n232": cv_res,
        "lockedValidation_n11": val_res,
        "externalZeroShot": ext,
        "viewCountBaselineScaling_RDF11": scaling,
        "pairedBootstrapCV_n232": comps,
        "peakVramMb": float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0,
        "runtimeSeconds": float(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} in {time.time() - t0:.1f}s (peak VRAM {report['peakVramMb']:.1f} MB)")


if __name__ == "__main__":
    main()
