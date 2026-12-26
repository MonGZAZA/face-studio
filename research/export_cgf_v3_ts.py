"""Export frozen CGF-v3-Full checkpoint to JSON + deterministic parity fixture for TypeScript."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cgf_net import (
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV3,
    TopologySafePCABiharmonicRefinerV3,
    compute_parallax_features,
    compute_rigid_epipolar_residual,
    local_jacobian_topology_guard,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
CKPT = ROOT / "artifacts" / "cgf_v3_checkpoints" / "CGF-v3-Full.pt"
CACHE = DATA / "cgf-geometric-cache.npz"
OUT_MODEL_ART = ROOT / "artifacts" / "cgf_v3_model_export.json"
OUT_MODEL_DATA = DATA / "cgf-v3-model-export.json"
OUT_FIXTURE = DATA / "cgf-v3-ts-fixture.json"


def _round_nested(obj, digits=6):
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, list):
        return [_round_nested(x, digits) for x in obj]
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eta-perp", type=float, default=0.0)
    args = ap.parse_args()

    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    L_cot = torch.from_numpy(ckpt["L_cot"])
    alpha = torch.from_numpy(ckpt["region_alpha"])
    faces = torch.from_numpy(ckpt["triangles"])
    adj = torch.from_numpy(ckpt["adj_1ring"])
    aperture = torch.from_numpy(ckpt["aperture_mask"])
    rigid_idx = torch.from_numpy(ckpt["rigid_idx"])

    enc = CounterfactualUtilityEncoder(int(ckpt["in_features"]), 8, 32)
    enc.load_state_dict(ckpt["enc_state"]); enc.eval()

    fus = DiffAnisoCounterfactualFusionV3(468, 8, L_cot=L_cot, use_coalition=True)
    fus.load_state_dict(ckpt["fusion_state"]); fus.eval()

    zeros_v = torch.zeros(468, 3)
    pdim = int(ckpt.get("parallax_dim", 19))
    ref = TopologySafePCABiharmonicRefinerV3(
        torch.from_numpy(ckpt["pca_basis"]),
        torch.from_numpy(ckpt["pca_scales"]),
        L_cot, aperture, zeros_v, zeros_v, zeros_v,
        torch.zeros(pdim), torch.ones(pdim),
        embed_dim=32, n_regions=8, parallax_dim=pdim, eta_ref=3.0,
    )
    ref.load_state_dict(ckpt["refiner_state"]); ref.eval()

    def lin(m):
        return {"weight": _round_nested(m.weight.detach().tolist(), 6), "bias": _round_nested(m.bias.detach().tolist(), 6)}

    export = {
        "format": "cgf-net-v3",
        "vertexCount": 468,
        "nRegions": 8,
        "inFeatures": int(ckpt["in_features"]),
        "embedDim": 32,
        "parallaxDim": pdim,
        "pcaModes": int(ckpt["pca_basis"].shape[1]),
        "defaultEtaPerp": float(args.eta_perp),
        "rigidIdx": ckpt["rigid_idx"].tolist(),
        "enc": {
            "regEmb": _round_nested(enc.reg_emb.weight.detach().tolist(), 6),
            "view0": lin(enc.view_enc[0]),
            "view2": lin(enc.view_enc[2]),
            "util0": lin(enc.utility_head[0]),
            "util2": lin(enc.utility_head[2]),
        },
        "fusion": {
            "logGamma": _round_nested(fus.log_gamma.detach().tolist(), 6),
            "theta": _round_nested(fus.theta.detach().tolist(), 6),
            "beta": _round_nested(fus.beta.detach().tolist(), 6),
            "logitRay": _round_nested(fus.logit_ray.detach().tolist(), 6),
            "logMu": _round_nested(fus.log_mu.detach().tolist(), 6),
            "logTau": _round_nested(fus.log_tau.detach().tolist(), 6),
        },
        "refiner": {
            "pcaBasis": _round_nested(ckpt["pca_basis"].tolist(), 5),
            "pcaScales": _round_nested(ckpt["pca_scales"].tolist(), 6),
            "apertureMask": _round_nested(ckpt["aperture_mask"].tolist(), 4),
            "bReg": _round_nested(ref.b_reg[0].detach().tolist(), 6),
            "bPerp": _round_nested(ref.b_perp[0].detach().tolist(), 6),
            "bPara": _round_nested(ref.b_para[0].detach().tolist(), 6),
            "deltaIdMean": _round_nested(ref.delta_id_mean[0].detach().tolist(), 6),
            "parallaxMean": _round_nested(ref.parallax_mean[0].detach().tolist(), 6),
            "parallaxStd": _round_nested(ref.parallax_std[0].detach().tolist(), 6),
            "oodQ95": round(float(ref.ood_q95.detach().item()), 6),
            "oodIqr": round(float(ref.ood_iqr.detach().item()), 6),
            "oodGamma": round(float(ref.ood_gamma.detach().item()), 6),
            "feat0": lin(ref.feat_net[0]),
            "feat3": lin(ref.feat_net[3]),
            "pcaHead": lin(ref.pca_head),
            "localHead": lin(ref.local_head),
        },
        "baryReadout": ckpt["bary_readout"],
        "regionAlpha": _round_nested(ckpt["region_alpha"].tolist(), 4),
        "triangles": ckpt["triangles"].tolist(),
        "poissonInv": _round_nested(fus.poisson_inv.detach().tolist(), 4),
        "biharmInv": _round_nested(ref.biharm_inv.detach().tolist(), 4),
        "adj1Ring": _round_nested(ckpt["adj_1ring"].tolist(), 4),
    }
    blob = json.dumps(export)
    OUT_MODEL_ART.parent.mkdir(parents=True, exist_ok=True)
    OUT_MODEL_ART.write_text(blob, encoding="utf-8")
    OUT_MODEL_DATA.write_text(blob, encoding="utf-8")
    print(f"wrote {OUT_MODEL_ART} & {OUT_MODEL_DATA} ({OUT_MODEL_ART.stat().st_size / (1024 * 1024):.2f} MB)")

    cache = np.load(CACHE, allow_pickle=False)
    f20 = cache["va_b_X"][0]
    xv = cache["va_b_X_views"][0]
    dr = cache["va_b_d_rays"][0]
    vs = cache["va_b_vis"][0]
    mf = cache["va_b_m_full"][0]
    ml = cache["va_b_m_loo"][0]

    with torch.no_grad():
        tX = torch.from_numpy(f20[None])
        tXv = torch.from_numpy(xv[None])
        tDr = torch.from_numpy(dr[None])
        tVs = torch.from_numpy(vs[None])
        tMf = torch.from_numpy(mf[None])
        tMl = torch.from_numpy(ml[None])
        h, u = enc(tX)
        xa, xc, xs_st, lmin = fus(tXv, tDr, tVs, tMf, tMl, u, alpha)
        p = compute_parallax_features(xa, xs_st, lmin, tDr, alpha)
        er = compute_rigid_epipolar_residual(tXv, tDr, xa, rigid_idx)

        d2_rdf, _, conf_rdf = ref(xa, h, u, p, er, domain="rdf", eta_perp=0.0, use_ood_gate=True)
        xr_rdf = xa + d2_rdf
        xs_rdf, ret_rdf, fl_rdf = local_jacobian_topology_guard(tMf, xr_rdf - tMf, faces, adj)

        d2_can, _, conf_can = ref(xa, h, u, p, er, domain="canonical", eta_perp=args.eta_perp, use_ood_gate=True)
        xr_can = xa + d2_can
        xs_can, ret_can, fl_can = local_jacobian_topology_guard(tMf, xr_can - tMf, faces, adj)

    fixture = {
        "X": f20.tolist(),
        "X_views": xv.tolist(),
        "d_rays": dr.tolist(),
        "vis": vs.tolist(),
        "m_full": mf.tolist(),
        "m_loo": ml.tolist(),
        "etaPerp": float(args.eta_perp),
        "expected": {
            "u_hat": u[0].numpy().tolist(),
            "x_coal": xc[0].numpy().tolist(),
            "x_aniso": xa[0].numpy().tolist(),
            "x_stereo": xs_st[0].numpy().tolist(),
            "lambda_min": lmin[0].numpy().tolist(),
            "parallax": p[0].numpy().tolist(),
            "e_rigid": float(er.item()),
            "rdf": {
                "x_safe": xs_rdf[0].numpy().tolist(),
                "retention": float(ret_rdf.item()),
                "flips": int(fl_rdf.item()),
                "confGate": float(conf_rdf.item()),
            },
            "canonical": {
                "x_safe": xs_can[0].numpy().tolist(),
                "retention": float(ret_can.item()),
                "flips": int(fl_can.item()),
                "confGate": float(conf_can.item()),
            },
        },
    }
    OUT_FIXTURE.write_text(json.dumps(fixture), encoding="utf-8")
    print(f"wrote {OUT_FIXTURE} ({OUT_FIXTURE.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
