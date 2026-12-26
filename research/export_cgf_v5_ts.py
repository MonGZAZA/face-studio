"""Export frozen CGF-v5-Full checkpoint to JSON (< 10 MB) + multi-subject TS parity fixture."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE
from cgf_net import (
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV5,
    DualSpaceConformalOodGate,
    compute_parallax_features,
    compute_profile_and_frontal_chords,
    compute_rigid_epipolar_residual,
    local_jacobian_topology_guard,
)
from run_cgf_v5_grand_synthesis import CGFNetV5Refiner
from run_cgf_v5_track1_stage1 import irls_rigid_realign_batch

DATA = ROOT / "research-data"
CKPT = ROOT / "artifacts" / "cgf_v5_checkpoints" / "CGF-v5-Full.pt"
CACHE = DATA / "cgf-geometric-cache.npz"
OUT_ART = ROOT / "artifacts" / "cgf_v5_model_export.json"
OUT_DATA = DATA / "cgf-v5-model-export.json"
OUT_FIX = DATA / "cgf-v5-ts-fixture.json"


def _rnd(obj, digits=6):
    if isinstance(obj, float): return round(obj, digits)
    if isinstance(obj, list): return [_rnd(x, digits) for x in obj]
    return obj


def main():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    L_cot = torch.from_numpy(ckpt["L_cot"])
    normals = torch.from_numpy(ckpt["vertex_normals"])
    alpha = torch.from_numpy(ckpt["region_alpha"])
    faces = torch.from_numpy(ckpt["triangles"])
    adj = torch.from_numpy(ckpt["adj_1ring"])
    rigid_idx = torch.from_numpy(ckpt["rigid_idx"])
    ridge_mask = ckpt["ridge_mask"]
    H_sr = ckpt["H_sr"]

    enc = CounterfactualUtilityEncoder(int(ckpt["in_features"]), 8, 32)
    enc.load_state_dict(ckpt["enc_state"]); enc.eval()

    fus = DiffAnisoCounterfactualFusionV5(468, 8, L_cot=L_cot, vertex_normals=normals, use_coalition=True, use_rim=True, use_neff_gate=True, use_persp_rays=True)
    fus.load_state_dict(ckpt["fusion_state"]); fus.eval()

    ref = CGFNetV5Refiner(
        torch.zeros(1404, 40), torch.ones(40), normals, ridge_mask, H_sr,
        torch.zeros(468, 3), torch.zeros(23), torch.ones(23), k_modes=40, in_dim=8 * 33 + 468 * 3 + 23, n_heads=3,
    )
    ref.load_state_dict(ckpt["refiner_state"]); ref.eval()
    ref.ood_gate = DualSpaceConformalOodGate.from_dict(ckpt["ood_gate"])

    def lin(m):
        return {"weight": _rnd(m.weight.detach().tolist(), 6), "bias": _rnd(m.bias.detach().tolist(), 6)}

    export = {
        "format": "cgf-net-v5",
        "vertexCount": 468, "nRegions": 8, "inFeatures": int(ckpt["in_features"]),
        "embedDim": 32, "kModes": 40, "featDim": 23,
        "rigidIdx": ckpt["rigid_idx"].tolist(),
        "ridgeIdx": np.flatnonzero(ridge_mask).tolist(),
        "sheetIdx": np.flatnonzero(~ridge_mask).tolist(),
        "vertexNormals": _rnd(ckpt["vertex_normals"].tolist(), 6),
        "HSr": _rnd(H_sr.tolist(), 5),
        "enc": {
            "regEmb": _rnd(enc.reg_emb.weight.detach().tolist(), 6),
            "view0": lin(enc.view_enc[0]), "view2": lin(enc.view_enc[2]),
            "util0": lin(enc.utility_head[0]), "util2": lin(enc.utility_head[2]),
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
            "deltaIdMean": _rnd(ref.delta_id_mean[0].detach().tolist(), 6),
            "pMean": _rnd(ref.p_mean[0].detach().tolist(), 6),
            "pStd": _rnd(ref.p_std[0].detach().tolist(), 6),
            "heads": [{"m0": lin(h.mlp[0]), "m3": lin(h.mlp[3]), "pcaH": lin(h.pca_h), "scaleH": lin(h.scale_h), "logVar": lin(h.log_var)} for h in ref.heads],
            "oodGate": ckpt["ood_gate"],
        },
        "baryReadout": ckpt["bary_readout"],
        "regionAlpha": _rnd(ckpt["region_alpha"].tolist(), 4),
        "triangles": ckpt["triangles"].tolist(),
        "poissonInv": _rnd(fus.poisson_inv.detach().tolist(), 4),
        "adj1Ring": _rnd(ckpt["adj_1ring"].tolist(), 4),
    }
    blob = json.dumps(export, separators=(",", ":"))
    OUT_ART.parent.mkdir(parents=True, exist_ok=True)
    OUT_ART.write_text(blob, encoding="utf-8")
    OUT_DATA.write_text(blob, encoding="utf-8")
    print(f"wrote {OUT_ART} ({OUT_ART.stat().st_size / (1024 * 1024):.2f} MB)")

    cache = np.load(CACHE, allow_pickle=False)
    subjects = []
    for idx in range(3):
        f20 = cache["va_b_X"][idx]; xv0 = cache["va_b_X_views"][idx]
        dr = cache["va_b_d_rays"][idx]; vs = cache["va_b_vis"][idx]
        mf = cache["va_b_m_full"][idx]; ml = cache["va_b_m_loo"][idx]
        with torch.no_grad():
            tX = torch.from_numpy(f20[None]); tXv = torch.from_numpy(xv0[None])
            tDr = torch.from_numpy(dr[None]); tVs = torch.from_numpy(vs[None])
            tMf = torch.from_numpy(mf[None]); tMl = torch.from_numpy(ml[None])
            h, u = enc(tX)
            xv = irls_rigid_realign_batch(tXv, tMf, u, alpha, rigid_idx)
            xa, _, xst, lm, _, _ = fus(xv, tDr, tVs, tMf, tMl, u, alpha)
            pch = torch.cat([compute_parallax_features(xa, xst, lm, tDr, alpha), compute_profile_and_frontal_chords(xv, tDr, tVs)], dim=-1)
            er = compute_rigid_epipolar_residual(xv, tDr, xa, rigid_idx)
            dt_rdf, cf_rdf = ref(xa, h, u, pch, er, domain="rdf", use_ood=True)
            xr_rdf, rt_rdf, fl_rdf = local_jacobian_topology_guard(tMf, xa + dt_rdf - tMf, faces, adj)
            dt_can, cf_can = ref(xa, h, u, pch, er, domain="canonical", use_ood=True)
            xr_can, rt_can, fl_can = local_jacobian_topology_guard(tMf, xa + dt_can - tMf, faces, adj)
        subjects.append({
            "subjectIndex": idx,
            "X": f20.tolist(), "X_views": xv0.tolist(), "d_rays": dr.tolist(),
            "vis": vs.tolist(), "m_full": mf.tolist(), "m_loo": ml.tolist(),
            "expected": {
                "u_hat": u[0].numpy().tolist(),
                "x_stage1": xa[0].numpy().tolist(),
                "e_rigid": float(er.item()),
                "rdf": {"x_safe": xr_rdf[0].numpy().tolist(), "retention": float(rt_rdf.item()), "flips": int(fl_rdf.item()), "confGate": float(cf_rdf.item())},
                "canonical": {"x_safe": xr_can[0].numpy().tolist(), "retention": float(rt_can.item()), "flips": int(fl_can.item()), "confGate": float(cf_can.item())},
            },
        })
    OUT_FIX.write_text(json.dumps({"subjects": subjects}), encoding="utf-8")
    print(f"wrote {OUT_FIX} ({OUT_FIX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
