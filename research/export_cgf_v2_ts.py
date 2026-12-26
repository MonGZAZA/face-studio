"""Export frozen CGF-v2-Full checkpoint to JSON + deterministic parity fixture for TypeScript."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from cgf_net import (
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusion,
    TopologySafePCABiharmonicRefiner,
    local_jacobian_topology_guard,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
CKPT = DATA / "cgf-v2-checkpoints" / "CGF-v2-Full.pt"
CACHE = DATA / "cgf-geometric-cache.npz"
OUT_MODEL = DATA / "cgf-v2-model-export.json"
OUT_FIXTURE = DATA / "cgf-v2-ts-fixture.json"


def _round_nested(obj, digits=6):
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, list):
        return [_round_nested(x, digits) for x in obj]
    return obj


def main():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    L_cot = torch.from_numpy(ckpt["L_cot"])
    alpha = torch.from_numpy(ckpt["region_alpha"])
    faces = torch.from_numpy(ckpt["triangles"])
    adj = torch.from_numpy(ckpt["adj_1ring"])
    aperture = torch.from_numpy(ckpt["aperture_mask"])

    enc = CounterfactualUtilityEncoder(int(ckpt["in_features"]), 8, 32)
    enc.load_state_dict(ckpt["enc_state"]); enc.eval()

    fus = DiffAnisoCounterfactualFusion(468, 8, L_cot=L_cot, use_coalition=True)
    fus.load_state_dict(ckpt["fusion_state"]); fus.eval()

    ref = TopologySafePCABiharmonicRefiner(
        torch.from_numpy(ckpt["pca_basis"]),
        torch.from_numpy(ckpt["pca_scales"]),
        L_cot, aperture, int(ckpt["in_features"]), 32, 8, eta_ref=3.0,
    )
    ref.load_state_dict(ckpt["refiner_state"]); ref.eval()

    # Export only compact weights needed for pure TS forward pass.
    def lin(m):
        return {"weight": _round_nested(m.weight.detach().tolist(), 6), "bias": _round_nested(m.bias.detach().tolist(), 6)}

    export = {
        "format": "cgf-net-v2",
        "vertexCount": 468,
        "nRegions": 8,
        "inFeatures": int(ckpt["in_features"]),
        "embedDim": 32,
        "pcaModes": int(ckpt["pca_basis"].shape[1]),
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
        },
        "refiner": {
            "pcaBasis": _round_nested(ckpt["pca_basis"].tolist(), 5),
            "pcaScales": _round_nested(ckpt["pca_scales"].tolist(), 6),
            "apertureMask": _round_nested(ckpt["aperture_mask"].tolist(), 4),
            "feat0": lin(ref.feat_net[0]),
            "feat3": lin(ref.feat_net[3]),
            "pcaHead": lin(ref.pca_head),
            "localHead": lin(ref.local_head),
            "logGammaOod": round(float(ref.log_gamma_ood.detach().item()), 6),
        },
        "baryReadout": ckpt["bary_readout"],
        "regionAlpha": _round_nested(ckpt["region_alpha"].tolist(), 4),
        "triangles": ckpt["triangles"].tolist(),
        "poissonInv": _round_nested(fus.poisson_inv.detach().tolist(), 4),
        "biharmInv": _round_nested(ref.biharm_inv.detach().tolist(), 4),
        "adj1Ring": _round_nested(ckpt["adj_1ring"].tolist(), 4),
    }
    OUT_MODEL.write_text(json.dumps(export), encoding="utf-8")
    print(f"wrote {OUT_MODEL} ({OUT_MODEL.stat().st_size / (1024 * 1024):.2f} MB)")

    # Build deterministic parity fixture from first validation subject.
    cache = np.load(CACHE, allow_pickle=False)
    f20 = cache["va_b_X"][0]
    xv = cache["va_b_X_views"][0]
    dr = cache["va_b_d_rays"][0]
    vs = cache["va_b_vis"][0]
    mf = cache["va_b_m_full"][0]
    ml = cache["va_b_m_loo"][0]

    with torch.no_grad():
        tX = torch.from_numpy(f20[None])
        h, u = enc(tX)
        xa, xc = fus(torch.from_numpy(xv[None]), torch.from_numpy(dr[None]), torch.from_numpy(vs[None]),
                     torch.from_numpy(mf[None]), torch.from_numpy(ml[None]), u, alpha)
        reproj = tX[:, :, :, 15].abs().mean(dim=(1, 2))
        d2, conf = ref(xa, h, u, reproj, use_ood_gate=True)
        xr = xa + d2
        xs, ret, flips = local_jacobian_topology_guard(torch.from_numpy(mf[None]), xr - torch.from_numpy(mf[None]), faces, adj)

    fixture = {
        "X": f20.tolist(),
        "X_views": xv.tolist(),
        "d_rays": dr.tolist(),
        "vis": vs.tolist(),
        "m_full": mf.tolist(),
        "m_loo": ml.tolist(),
        "expected": {
            "u_hat": u[0].numpy().tolist(),
            "x_coal": xc[0].numpy().tolist(),
            "x_aniso": xa[0].numpy().tolist(),
            "x_safe": xs[0].numpy().tolist(),
            "retention": float(ret.item()),
            "flips": int(flips.item()),
            "confGate": float(conf.item()),
        },
    }
    OUT_FIXTURE.write_text(json.dumps(fixture), encoding="utf-8")
    print(f"wrote {OUT_FIXTURE} ({OUT_FIXTURE.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
