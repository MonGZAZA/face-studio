"""Export winning CGF-v9.1/v10 checkpoint to browser TypeScript JSON (< 8.5 MB) + fixture."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    LM_ALA_L,
    LM_ALA_R,
    LM_TIP,
    CGFNetV8Refiner,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV5,
    LtsBest3of5GateV91,
    PnCurvedAnthropometricReadout,
    TestTimeRayNullspaceGateV91,
    build_fiber_bundle_masks,
    build_v8_gate_zfeat,
    compute_harmonic_coupling_Hsr,
    compute_inter_view_disp_v8,
    compute_parallax_features_v8,
    compute_perspective_kappa_est_v8,
    compute_profile_and_frontal_chords_v8,
    local_jacobian_topology_guard,
)
from run_cgf_v5_1_paper_lock import build_2ring_mask

DATA = ROOT / "research-data"
CACHE = DATA / "cgf-geometric-cache.npz"
OUT_ART = ROOT / "artifacts" / "cgf_v10_model_export.json"
OUT_DATA = DATA / "cgf-v10-model-export.json"
OUT_PUB = ROOT / "public" / "models" / "cgf-net-production.json"
OUT_FIX = DATA / "cgf-v10-ts-fixture.json"


def _rnd(obj, digits=6):
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, list):
        return [_rnd(x, digits) for x in obj]
    return obj


def _lin(m):
    return {"weight": _rnd(m.weight.detach().tolist(), 6), "bias": _rnd(m.bias.detach().tolist(), 6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt) if args.ckpt else None
    if ckpt_path is None:
        summary = json.loads((ROOT / "artifacts" / "cgf_v10_summary.json").read_text(encoding="utf-8"))
        winner = summary["winner"]
        if winner == "CGF-v10-Full":
            ckpt_path = ROOT / "artifacts" / "cgf_v10_checkpoints" / "CGF-v10-Full.pt"
        else:
            ckpt_path = ROOT / "artifacts" / "cgf_v9_1_checkpoints" / "CGF-v9.1-Full.pt"
    print(f"Exporting winner checkpoint: {ckpt_path}")

    cache = np.load(CACHE, allow_pickle=False)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = ckpt["locked_hyperparams"]

    template = cache["template"]
    faces_np = cache["triangles"].astype(np.int64)
    normals_np = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    L_cot_np = cache["L_cot"]
    region_labels = cache["region_labels"].astype(np.int64)
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)

    L_cot = torch.from_numpy(L_cot_np)
    normals = torch.from_numpy(normals_np)
    alpha = torch.from_numpy(cache["region_alpha"])
    faces = torch.from_numpy(faces_np)
    adj = torch.from_numpy(cache["adj_1ring"])
    rigid_idx = torch.from_numpy(RIGID_UPPER_FACE)

    inv_loc = torch.linalg.inv(torch.eye(468) + 1.5 * L_cot.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).view(468, 1)
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T

    in_features = int(cache["tr_b_X"].shape[-1])
    k_modes = int(hp["k_modes"])
    enc = CounterfactualUtilityEncoder(in_features, 8, 32)
    enc.load_state_dict(ckpt["enc"]); enc.eval()
    fus = DiffAnisoCounterfactualFusionV5(
        468, 8, L_cot=L_cot, vertex_normals=normals,
        use_coalition=True, use_rim=True, use_neff_gate=True, use_persp_rays=True,
    )
    fus.load_state_dict(ckpt["fus"]); fus.eval()
    ref = CGFNetV8Refiner(
        torch.zeros(1404, k_modes), torch.ones(k_modes), normals, ridge_mask, H_sr,
        torch.zeros(468, 3), torch.zeros(23), torch.ones(23), S_ala, S_tip,
        k_modes=k_modes, in_dim=8 * 33 + 468 * 3 + 23, n_heads=3,
        drop_p=float(hp["drop_p"]), shrink_tau=float(hp["shrink_tau"]),
    )
    ref.load_state_dict(ckpt["ref"]); ref.eval()
    lts_gate = LtsBest3of5GateV91.from_dict(ckpt["lts_gate"])
    ray_gate = TestTimeRayNullspaceGateV91.from_dict(ckpt["ray_gate"])
    bary_raw = {
        "tri_ids": ckpt["bary_readout"]["tri_ids"].tolist(),
        "bary": ckpt["bary_readout"]["bary"].tolist(),
    }
    pn_raw = {
        "steps": int(ckpt["pn_readout"]["steps"]),
        "triLists": [np.asarray(x, dtype=np.int64).tolist() for x in ckpt["pn_readout"]["triLists"]],
        "scaleBias": float(ckpt["pn_readout"]["scaleBias"]),
    }
    ro_pn = PnCurvedAnthropometricReadout(steps=pn_raw["steps"])
    ro_pn.tri_lists = [np.asarray(x, dtype=np.int64) for x in pn_raw["triLists"]]
    ro_pn.scale_bias = pn_raw["scaleBias"]
    q90_scale = float(ckpt["conformal_q90_scale"])

    lcot_sparse = []
    rows, cols = np.nonzero(np.abs(L_cot_np) > 1e-8)
    for r, c in zip(rows.tolist(), cols.tolist()):
        lcot_sparse.append([r, c, round(float(L_cot_np[r, c]), 5)])

    export = {
        "format": "cgf-net-v10",
        "version": str(ckpt.get("model", "CGF-Net v10")),
        "vertexCount": 468,
        "nRegions": 8,
        "inFeatures": in_features,
        "embedDim": 32,
        "kModes": k_modes,
        "featDim": 23,
        "shrinkTau": float(ref.shrink_tau),
        "shrinkEps": float(ref.shrink_eps),
        "conformalQ90Scale": round(q90_scale, 6),
        "rigidIdx": RIGID_UPPER_FACE.tolist(),
        "ridgeIdx": np.flatnonzero(ridge_mask).tolist(),
        "sheetIdx": np.flatnonzero(~ridge_mask).tolist(),
        "vertexNormals": _rnd(normals_np.tolist(), 5),
        "HSr": _rnd(H_sr.tolist(), 4),
        "enc": {
            "regEmb": _rnd(enc.reg_emb.weight.detach().tolist(), 6),
            "view0": _lin(enc.view_enc[0]), "view2": _lin(enc.view_enc[2]),
            "util0": _lin(enc.utility_head[0]), "util2": _lin(enc.utility_head[2]),
        },
        "fusion": {
            "logGamma": _rnd(fus.log_gamma.detach().tolist(), 6),
            "theta": _rnd(fus.theta.detach().tolist(), 6),
            "beta": _rnd(fus.beta.detach().tolist(), 6),
            "logitRay": _rnd(fus.logit_ray.detach().tolist(), 6),
            "logMu": _rnd(fus.log_mu.detach().tolist(), 6),
            "logTau": _rnd(fus.log_tau.detach().tolist(), 6),
            "logitRim": _rnd(fus.logit_rim.detach().tolist(), 6),
            "logAlphaMult": round(float(fus.log_alpha_mult.item()), 6),
            "logAlphaSkew": round(float(fus.log_alpha_skew.item()), 6),
            "logitKappaCam": round(float(fus.logit_kappa_cam.item()), 6),
        },
        "refiner": {
            "basis": _rnd(ref.basis.detach().tolist(), 5),
            "scales": _rnd(ref.scales.detach().tolist(), 6),
            "bReg": _rnd(ref.b_reg[0].detach().tolist(), 6),
            "deltaShapeMean": _rnd(ref.delta_shape_mean[0].detach().tolist(), 6),
            "deltaScaleMean": round(float(ref.delta_scale_mean.item()), 6),
            "pMean": _rnd(ref.p_mean[0].detach().tolist(), 6),
            "pStd": _rnd(ref.p_std[0].detach().tolist(), 6),
            "heads": [
                {"m0": _lin(h.mlp[0]), "m3": _lin(h.mlp[3]), "pcaH": _lin(h.pca_h), "scaleH": _lin(h.scale_h), "logVar": _lin(h.log_var)}
                for h in ref.heads
            ],
        },
        "ltsGate": lts_gate.to_dict(),
        "rayGate": ray_gate.to_dict(),
        "baryReadout": {"tri_ids": bary_raw["tri_ids"], "bary": _rnd(bary_raw["bary"], 6)},
        "pnReadout": pn_raw,
        "regionAlpha": _rnd(cache["region_alpha"].tolist(), 4),
        "triangles": faces_np.tolist(),
        "poissonInv": _rnd(fus.poisson_inv.detach().tolist(), 4),
        "lCotSparse": lcot_sparse,
        "adj1Ring": _rnd(cache["adj_1ring"].tolist(), 4),
    }

    blob = json.dumps(export, separators=(",", ":"))
    OUT_ART.parent.mkdir(parents=True, exist_ok=True)
    OUT_PUB.parent.mkdir(parents=True, exist_ok=True)
    for dst in (OUT_ART, OUT_DATA, OUT_PUB):
        dst.write_text(blob, encoding="utf-8")
        print(f"wrote {dst} ({dst.stat().st_size / (1024 * 1024):.2f} MB)")

    subjects = []
    I3 = torch.eye(3).view(1, 1, 3, 3)
    for idx in range(3):
        f20 = cache["va_b_X"][idx]; xv0 = cache["va_b_X_views"][idx]
        dr = cache["va_b_d_rays"][idx]; vs = cache["va_b_vis"][idx]
        mf = cache["va_b_m_full"][idx]; ml = cache["va_b_m_loo"][idx]
        with torch.no_grad():
            tX = torch.from_numpy(f20[None]); tXv = torch.from_numpy(xv0[None])
            tDr = torch.from_numpy(dr[None]); tVs = torch.from_numpy(vs[None])
            tMf = torch.from_numpy(mf[None]); tMl = torch.from_numpy(ml[None])
            hv, ub = enc(tX)
            cm, mb, vis_e, loo_e, u_e = lts_gate.apply(tXv, tDr, tVs, tMf, tMl, ub, L_cot, rigid_idx)
            xs1, _, xst, lm, _, _ = fus(tXv, tDr, vis_e, mb, loo_e, u_e, alpha)
            par = compute_parallax_features_v8(xs1, xst, lm, tDr, alpha, cm)
            ch4 = compute_profile_and_frontal_chords_v8(tXv, tDr, vis_e, cm)
            pch = torch.cat([par, ch4], dim=-1)
            dn = F.normalize(tDr, dim=-1)
            Pp = I3.unsqueeze(2) - torch.einsum("bvc,bvd->bvcd", dn, dn).unsqueeze(2)
            rv = torch.einsum("bvkcd,bvkd->bvkc", Pp, xs1.unsqueeze(1) - tXv)
            ev = (vis_e * rv.norm(dim=-1)).sum(dim=1) / vis_e.sum(dim=1).clamp_min(1e-4)
            er = torch.einsum("bk,kr->br", ev, alpha) / alpha.sum(dim=0).clamp_min(1e-6).unsqueeze(0)
            disp = compute_inter_view_disp_v8(tXv, xs1, cm)
            kap = compute_perspective_kappa_est_v8(tXv, xs1, rigid_idx, cm)
            zf = build_v8_gate_zfeat(pch, er, disp, kap, ref.p_mean, ref.p_std, cm)
            an = ray_gate.score_alpha_null(tXv, vis_e, zf, disp, kap, cm)
            d_sh, d_sc, d_std, _ = ref.forward_shrunk_parts(xs1, hv, u_e, pch, alpha_null=an, clean_mask=cm)
            ds = d_sc.view(-1, 1, 1) * (xs1 - xs1.mean(dim=1, keepdim=True))
            pi90_mm = d_std[0].numpy() * 10.0 * q90_scale
            dg_rdf, ao_rdf, an_rdf = ray_gate.apply_torch(xs1, ref.b_reg + d_sh + ds, tXv, tDr, vis_e, alpha, zf, disp, kap, cm)
            xr_rdf, rt_rdf, fl_rdf = local_jacobian_topology_guard(xs1, dg_rdf, faces, adj, 0.10, 12)
            dg_can, ao_can, an_can = ray_gate.apply_torch(xs1, d_sh + ds, tXv, tDr, vis_e, alpha, zf, disp, kap, cm)
            xr_can, rt_can, fl_can = local_jacobian_topology_guard(xs1, dg_can, faces, adj, 0.10, 12)
            _, pn_rdf = ro_pn.predict_ratios(xr_rdf.numpy(), faces_np, use_bias=True)
            _, pn_can = ro_pn.predict_ratios(xr_can.numpy(), faces_np, use_bias=True)

        subjects.append({
            "subjectIndex": idx,
            "X": f20.tolist(), "X_views": xv0.tolist(), "d_rays": dr.tolist(),
            "vis": vs.tolist(), "m_full": mf.tolist(), "m_loo": ml.tolist(),
            "expected": {
                "u_hat": u_e[0].numpy().tolist(),
                "cleanMask": cm[0].numpy().tolist(),
                "x_stage1": xs1[0].numpy().tolist(),
                "pi90Mm": pi90_mm.tolist(),
                "rdf": {
                    "x_safe": xr_rdf[0].numpy().tolist(), "retention": float(rt_rdf[0].item()), "flips": int(fl_rdf[0].item()),
                    "alphaObs": float(ao_rdf[0].item()), "alphaNull": float(an_rdf[0].item()), "pnCurvedRatio": float(pn_rdf[0]),
                },
                "canonical": {
                    "x_safe": xr_can[0].numpy().tolist(), "retention": float(rt_can[0].item()), "flips": int(fl_can[0].item()),
                    "alphaObs": float(ao_can[0].item()), "alphaNull": float(an_can[0].item()), "pnCurvedRatio": float(pn_can[0]),
                },
            },
        })

    OUT_FIX.write_text(json.dumps({"subjects": subjects}, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT_FIX} ({len(subjects)} subjects, {OUT_FIX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
