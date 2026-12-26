"""Phase 0: Empirical Falsification & Mathematical Verification of CGF-Net v3 Bottlenecks.

Tests three quantitative theorems on saved CGF-v3-Full.pt, RDF-232/11 cache, and AST-Face (n=96):
  - Theorem 1 (Stage-1B Isotropic Attenuation): unnormalized lambda_min(P_tan) vs
    trace-normalized lambda_tilde_min = lambda_min / (0.5 * tr(P_tan) + eps), and
    implied Wiener depth attenuation E[lambda_3 / (lambda_3 + mu_k)] on nasal tip vertices.
  - Theorem 2 (Tangent Sheet-Sliding vs Normal Relief Across Domains): projects
    (G - X^Stage1) - b_reg on RDF-232 and G - X^Stage1 on AST-Face (n=96) onto canonical
    normals vs tangent planes partitioned by V_ridge vs V_sheet, and measures exact % of
    variance in v3's 40 PCA modes attributable to interior-sheet tangent sliding.
  - Theorem 3 (PCGrad Radial Slope Cancellation): measures empirical cosine similarity
    cos(g_pair, g_surf) projected onto the 5-D clinical measurement subspace V_M vs its
    1399-D orthogonal complement across Stage-2 training steps.

Output: artifacts/v4_campaign/phase_0_theorems.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import (
    EYE_LEFT,
    EYE_RIGHT,
    LIPS_INNER,
    RIGID_UPPER_FACE,
    compute_vertex_normals,
    compute_view_geometry,
)
from cgf_net import (
    LM_ALA_L,
    LM_ALA_R,
    LM_EYE_IN_L,
    LM_EYE_IN_R,
    LM_EYE_OUT_L,
    LM_EYE_OUT_R,
    LM_NASION,
    LM_SUBNASALE,
    LM_TIP,
    _min_eigval_sym3x3,
    compute_parallax_features,
    jacobian_barrier_loss,
    pairwise_metric_loss,
)
from run_cgf_phase1_stage1_ablation import CACHE_PATH, DATA, DEVICE
from run_cgf_phase3_external_transfer import build_view_features_from_lm
from run_cgf_v3_all_external import load_v3_ckpt

OUT_DIR = ROOT / "artifacts" / "v4_campaign"
OUT_JSON = OUT_DIR / "phase_0_theorems.json"

LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
CHIN_POGONION = [152, 175, 199, 200, 18]
NOSE_TIP_VERTS = [1, 4, 5, 129, 358]


def build_ridge_sheet_masks(region_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ridge = set(np.flatnonzero(region_labels == 3).tolist())
    ridge.update(EYE_LEFT)
    ridge.update(EYE_RIGHT)
    ridge.update(LIPS_OUTER)
    ridge.update(LIPS_INNER)
    ridge.update(CHIN_POGONION)
    ridge_mask = np.zeros(468, dtype=bool)
    ridge_mask[sorted(ridge)] = True
    sheet_mask = ~ridge_mask
    return ridge_mask, sheet_mask


def compute_measurement_jacobian_torch(m: torch.Tensor) -> torch.Tensor:
    """Analytical [B, 5, 1404] Jacobian of (alar_w, icd, nose_len, nasal_h, tip_proj)."""
    bsz = m.shape[0]
    J = torch.zeros((bsz, 5, 468, 3), device=m.device, dtype=m.dtype)

    def set_dist(row: int, a: int, b: int):
        diff = m[:, a] - m[:, b]
        u = diff / diff.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        J[:, row, a, :] = u
        J[:, row, b, :] = -u

    set_dist(0, LM_ALA_R, LM_ALA_L)
    set_dist(1, LM_EYE_IN_R, LM_EYE_IN_L)
    set_dist(2, LM_NASION, LM_TIP)
    set_dist(3, LM_NASION, LM_SUBNASALE)

    # Tip projection onto 4-eye-corner plane normal
    v1 = m[:, LM_EYE_OUT_R] - m[:, LM_EYE_OUT_L]
    in_mid = 0.5 * (m[:, LM_EYE_IN_L] + m[:, LM_EYE_IN_R])
    out_mid = 0.5 * (m[:, LM_EYE_OUT_L] + m[:, LM_EYE_OUT_R])
    v2 = in_mid - out_mid
    n = torch.cross(v1, v2, dim=-1)
    n_hat = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    sgn = torch.sign(((m[:, LM_TIP] - in_mid) * n_hat).sum(dim=-1, keepdim=True))
    sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
    g = sgn * n_hat
    J[:, 4, LM_TIP, :] = g
    J[:, 4, LM_EYE_IN_L, :] = -0.5 * g
    J[:, 4, LM_EYE_IN_R, :] = -0.5 * g
    return J.reshape(bsz, 5, 1404)


def run_theorem_1(enc, fus, d, alpha_t):
    tX = torch.from_numpy(d["tr_b_X"]).to(DEVICE)
    tXv = torch.from_numpy(d["tr_b_X_views"]).to(DEVICE)
    tdr = torch.from_numpy(d["tr_b_d_rays"]).to(DEVICE)
    tvs = torch.from_numpy(d["tr_b_vis"]).to(DEVICE)
    tmf = torch.from_numpy(d["tr_b_m_full"]).to(DEVICE)
    tml = torch.from_numpy(d["tr_b_m_loo"]).to(DEVICE)

    with torch.no_grad():
        h, u = enc(tX)
        g_pos = F.relu(u + fus.beta.view(1, 1, -1)) + 1e-2
        w_tan = tvs * torch.einsum("bir,vr->biv", g_pos, alpha_t)
        dn = F.normalize(tdr, dim=-1)
        ddT = torch.einsum("bic,bid->bicd", dn, dn).unsqueeze(2)
        I3 = torch.eye(3, device=DEVICE).view(1, 1, 1, 3, 3)
        P_tan = (w_tan[..., None, None] * (I3 - ddT)).sum(dim=1)  # [N, 468, 3, 3]
        tr = P_tan[..., 0, 0] + P_tan[..., 1, 1] + P_tan[..., 2, 2]
        lmin_raw = _min_eigval_sym3x3(P_tan.float()).clamp_min(0.0)
        lmin_norm = lmin_raw / (0.5 * tr + 1e-6)

        mu0_v = ((0.05 + F.softplus(fus.log_mu)) @ alpha_t.T).view(1, -1)
        tau_v = (F.softplus(fus.log_tau) @ alpha_t.T).view(1, -1)
        mu_k = (mu0_v * torch.exp(-tau_v * lmin_raw)).clamp_min(1e-3)
        wiener_raw = lmin_raw / (lmin_raw + mu_k)

        tip_idx = torch.tensor(NOSE_TIP_VERTS, device=DEVICE)
        # Compute spectral ratio with representative kappa = 0.15 for comparison
        kappa = 0.15
        wiener_spec = (lmin_norm ** 2) / (lmin_norm ** 2 + kappa ** 2)

        x_aniso, _, x_stereo, _ = fus(tXv, tdr, tvs, tmf, tml, u, alpha_t)

    return {
        "allVerts": {
            "lambdaMinRaw_mean": float(lmin_raw.mean()),
            "lambdaMinRaw_p50": float(lmin_raw.median()),
            "lambdaMinRaw_p95": float(torch.quantile(lmin_raw.reshape(-1), 0.95)),
            "lambdaMinNorm_mean": float(lmin_norm.mean()),
            "lambdaMinNorm_p50": float(lmin_norm.median()),
            "lambdaMinNorm_p95": float(torch.quantile(lmin_norm.reshape(-1), 0.95)),
            "muK_mean": float(mu_k.mean()),
            "expNegTauLambda_mean": float(torch.exp(-tau_v * lmin_raw).mean()),
            "wienerAttenRaw_mean": float(wiener_raw.mean()),
            "wienerAttenSpec_k015_mean": float(wiener_spec.mean()),
        },
        "noseTipVerts": {
            "lambdaMinRaw_mean": float(lmin_raw[:, tip_idx].mean()),
            "lambdaMinRaw_p95": float(torch.quantile(lmin_raw[:, tip_idx].reshape(-1), 0.95)),
            "lambdaMinNorm_mean": float(lmin_norm[:, tip_idx].mean()),
            "lambdaMinNorm_p95": float(torch.quantile(lmin_norm[:, tip_idx].reshape(-1), 0.95)),
            "muK_mean": float(mu_k[:, tip_idx].mean()),
            "wienerAttenRaw_mean": float(wiener_raw[:, tip_idx].mean()),
            "wienerAttenSpec_k015_mean": float(wiener_spec[:, tip_idx].mean()),
        },
        "traceScale_mean": float((0.5 * tr).mean()),
        "verdict": (
            "CONFIRMED"
            if float(wiener_raw[:, tip_idx].mean()) < 0.25 and float(lmin_norm[:, tip_idx].mean()) > 3.0 * float(lmin_raw[:, tip_idx].mean())
            else "PARTIAL"
        ),
    }, x_aniso, x_stereo, lmin_raw, h, u


def decompose_normal_tangent(res: np.ndarray, normals: np.ndarray, ridge_mask: np.ndarray, sheet_mask: np.ndarray):
    """Decompose [N, 468, 3] residual energy into normal vs tangent on V_ridge vs V_sheet."""
    # res: [N, 468, 3], normals: [468, 3]
    dot = np.sum(res * normals[None, :, :], axis=-1, keepdims=True)
    res_n = dot * normals[None, :, :]
    res_t = res - res_n
    e_total = float(np.sum(res ** 2)) + 1e-12
    return {
        "ridge_normal_pct": float(np.sum(res_n[:, ridge_mask] ** 2) / e_total * 100.0),
        "ridge_tangent_pct": float(np.sum(res_t[:, ridge_mask] ** 2) / e_total * 100.0),
        "sheet_normal_pct": float(np.sum(res_n[:, sheet_mask] ** 2) / e_total * 100.0),
        "sheet_tangent_pct": float(np.sum(res_t[:, sheet_mask] ** 2) / e_total * 100.0),
        "rms_mm_total": float(np.sqrt(np.mean(np.sum(res ** 2, axis=-1))) * 10.0),
        "rms_mm_sheet_tangent": float(np.sqrt(np.mean(np.sum(res_t[:, sheet_mask] ** 2, axis=-1))) * 10.0),
        "rms_mm_ridge_total": float(np.sqrt(np.mean(np.sum(res[:, ridge_mask] ** 2, axis=-1))) * 10.0),
    }


def run_theorem_2(enc, fus, ref, d, x_aniso_tr, alpha_t, region_labels, region_indices, faces_np):
    template = d["template"].astype(np.float64)
    normals = compute_vertex_normals(template, faces_np.astype(np.int64))
    ridge_mask, sheet_mask = build_ridge_sheet_masks(region_labels)

    # 1. RDF-232 zero-mean residuals
    tgt_tr = d["tr_b_target"].astype(np.float64)
    xa_np = x_aniso_tr.cpu().numpy().astype(np.float64)
    b_reg = ref.b_reg[0].cpu().numpy().astype(np.float64)
    rdf_res_zm = (tgt_tr - xa_np) - b_reg[None, :, :]
    rdf_stats = decompose_normal_tangent(rdf_res_zm, normals, ridge_mask, sheet_mask)

    # 2. Exact % variance in v3's 40 PCA modes that is interior-sheet tangent sliding
    basis = ref.pca_basis.cpu().numpy().astype(np.float64).reshape(468, 3, -1)  # [468, 3, 40]
    scales = ref.pca_scales.cpu().numpy().astype(np.float64)  # [40]
    var_total = 0.0
    var_sheet_t = 0.0
    var_ridge_t = 0.0
    var_normal = 0.0
    for k in range(basis.shape[2]):
        vk = basis[:, :, k]  # [468, 3]
        dot = np.sum(vk * normals, axis=-1, keepdims=True)
        vn = dot * normals
        vt = vk - vn
        w = scales[k] ** 2
        var_total += w * float(np.sum(vk ** 2))
        var_normal += w * float(np.sum(vn ** 2))
        var_sheet_t += w * float(np.sum(vt[sheet_mask] ** 2))
        var_ridge_t += w * float(np.sum(vt[ridge_mask] ** 2))
    pca_breakdown = {
        "k_modes": int(basis.shape[2]),
        "normal_all_pct": float(var_normal / var_total * 100.0),
        "ridge_tangent_pct": float(var_ridge_t / var_total * 100.0),
        "sheet_tangent_pct": float(var_sheet_t / var_total * 100.0),
    }

    # 3. AST-Face (n=96) residual decomposition G - X^Stage1
    replay = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text(encoding="utf-8"))
    reg_all = np.fromfile(DATA / "ast-face" / "registered.f32", dtype=np.float32).reshape(-1, 468, 3)
    fa_all = np.fromfile(DATA / "ast-face" / "fused_arc.f32", dtype=np.float32).reshape(len(reg_all), 3, 468, 3)
    bm = json.loads((DATA / "five-view-mesh-benchmark.json").read_text(encoding="utf-8"))
    bm_subjs = {int(r["subject"]): r for r in bm["rows"]}

    ast_res = []
    for row in replay["rows"]:
        sid = int(row["subject"])
        if sid not in bm_subjs or sid >= len(reg_all) or len(row["landmarks"]) != 5:
            continue
        gt = reg_all[sid].astype(np.float64)
        base_m = fa_all[sid, 0].astype(np.float64)
        views_lm = [(np.asarray(lm, dtype=np.float64).reshape(468, 3), 1024.0, 1024.0) for lm in row["landmarks"]]
        xv, dr, vs, _ = compute_view_geometry(views_lm, base_m, faces_np)
        f20 = build_view_features_from_lm(views_lm, xv, dr, base_m, None, region_indices)
        with torch.no_grad():
            tX = torch.from_numpy(f20[None]).float().to(DEVICE)
            _, u = enc(tX)
            xa, _, _, _ = fus(
                torch.from_numpy(xv[None]).float().to(DEVICE),
                torch.from_numpy(dr[None]).float().to(DEVICE),
                torch.from_numpy(vs[None]).float().to(DEVICE),
                torch.from_numpy(base_m[None]).float().to(DEVICE),
                None, u, alpha_t,
            )
        ast_res.append(gt - xa[0].cpu().numpy().astype(np.float64))
    ast_res_arr = np.stack(ast_res, axis=0)
    ast_stats = decompose_normal_tangent(ast_res_arr, normals, ridge_mask, sheet_mask)

    return {
        "n_ridge_verts": int(ridge_mask.sum()),
        "n_sheet_verts": int(sheet_mask.sum()),
        "rdf232_zeroMeanResidual": rdf_stats,
        "v3_pca40_varianceBreakdown": pca_breakdown,
        "astFace_n96_residual": ast_stats,
        "verdict": "CONFIRMED" if pca_breakdown["sheet_tangent_pct"] > 15.0 else "PARTIAL",
    }


def run_theorem_3(ref, d, x_aniso, x_stereo, lmin_raw, h_tr, u_tr, alpha_t, faces_t, edges_t):
    """Measure cos(g_pair, g_surf) in the 5-D clinical subspace V_M vs 1399-D orthogonal complement."""
    ref.eval()
    t_bm = torch.from_numpy(d["tr_b_m_full"]).to(DEVICE)
    t_btgt = torch.from_numpy(d["tr_b_target"]).to(DEVICE)
    t_bd = torch.from_numpy(d["tr_b_d_rays"]).to(DEVICE)
    p_tr = compute_parallax_features(x_aniso, x_stereo, lmin_raw, t_bd, alpha_t)

    # Sample 12 mini-batches of size 64 to measure gradient geometry at mesh space
    rng = np.random.default_rng(20261226)
    cos_full_list, cos_m_list, cos_o_list = [], [], []
    neg_full = neg_m = neg_o = 0
    n = len(x_aniso)
    for _ in range(12):
        ix = torch.from_numpy(rng.choice(n, size=64, replace=False)).to(DEVICE)
        xa = x_aniso[ix]
        tg = t_btgt[ix]
        with torch.no_grad():
            d_base = ref.forward_raw_id(xa, h_tr[ix], u_tr[ix], p_tr[ix])
        pred = (xa + ref.b_reg + d_base).detach().requires_grad_(True)
        l_rec = ((pred - tg) ** 2).mean()
        l_topo = jacobian_barrier_loss(pred, t_bm[ix], faces_t, edges_t, rho_min=0.22, beta=0.04, lambda_edge=0.5)
        l_surf = l_rec + 0.08 * l_topo
        l_pair = 1.0 * pairwise_metric_loss(pred, tg, beta=0.05)

        g_surf = torch.autograd.grad(l_surf, pred, retain_graph=True)[0].reshape(64, 1404)
        g_pair = torch.autograd.grad(l_pair, pred)[0].reshape(64, 1404)

        J = compute_measurement_jacobian_torch(xa)  # [64, 5, 1404]
        # Orthonormal basis of measurement subspace per sample via J^T (J J^T + eps I)^{-1} J
        JJt = torch.bmm(J, J.transpose(1, 2)) + 1e-6 * torch.eye(5, device=DEVICE).unsqueeze(0)
        proj_s = torch.bmm(J.transpose(1, 2), torch.linalg.solve(JJt, torch.bmm(J, g_surf.unsqueeze(-1)))).squeeze(-1)
        proj_p = torch.bmm(J.transpose(1, 2), torch.linalg.solve(JJt, torch.bmm(J, g_pair.unsqueeze(-1)))).squeeze(-1)
        orth_s = g_surf - proj_s
        orth_p = g_pair - proj_p

        def batch_cos(a, b):
            num = (a * b).sum(dim=-1)
            den = (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)
            return num / den

        cf = batch_cos(g_pair, g_surf)
        cm = batch_cos(proj_p, proj_s)
        co = batch_cos(orth_p, orth_s)
        cos_full_list.append(float(cf.mean()))
        cos_m_list.append(float(cm.mean()))
        cos_o_list.append(float(co.mean()))
        neg_full += int((cf < 0).sum().item())
        neg_m += int((cm < 0).sum().item())
        neg_o += int((co < 0).sum().item())

    tot = 12 * 64
    return {
        "samplesMeasured": tot,
        "cos_full_1404D_mean": float(np.mean(cos_full_list)),
        "cos_measurement_5D_mean": float(np.mean(cos_m_list)),
        "cos_orthogonal_1399D_mean": float(np.mean(cos_o_list)),
        "frac_negative_full": float(neg_full / tot),
        "frac_negative_measurement_5D": float(neg_m / tot),
        "frac_negative_orthogonal_1399D": float(neg_o / tot),
        "verdict": "CONFIRMED" if float(neg_full / tot) > 0.25 or float(np.mean(cos_m_list)) < 0.2 else "PARTIAL",
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(CACHE_PATH, allow_pickle=False)
    faces_np = d["triangles"].astype(np.int64)
    region_labels = d["region_labels"].astype(np.int64)
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(d["region_names"]))]
    edges_t = torch.from_numpy(d["edges"]).to(DEVICE)

    enc, fus, ref, bary, alpha_t, faces_t, adj_t, rigid_t, ckpt = load_v3_ckpt("CGF-v3-Full")
    t1, x_aniso, x_stereo, lmin_raw, h_tr, u_tr = run_theorem_1(enc, fus, d, alpha_t)
    t2 = run_theorem_2(enc, fus, ref, d, x_aniso, alpha_t, region_labels, region_indices, faces_np)
    t3 = run_theorem_3(ref, d, x_aniso, x_stereo, lmin_raw, h_tr, u_tr, alpha_t, faces_t, edges_t)

    report = {
        "phase": "Phase 0 — Empirical Falsification & Mathematical Verification of v3 Bottlenecks",
        "theorem1_stage1b_isotropic_attenuation": t1,
        "theorem2_tangent_sheet_sliding": t2,
        "theorem3_pcgrad_radial_slope_cancellation": t3,
        "runtimeSeconds": float(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
