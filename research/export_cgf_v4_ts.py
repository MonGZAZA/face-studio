"""Export frozen CGF-v4-Full checkpoint to JSON (7-digit precision) + multi-subject TS parity fixture."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from cgf_net import (
    CGFNetV4Refiner,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV4,
    compute_parallax_features,
    compute_rigid_epipolar_residual,
    local_jacobian_topology_guard,
)

DATA = ROOT / "research-data"
CKPT = ROOT / "artifacts" / "cgf_v4_checkpoints" / "CGF-v4-Full.pt"
CACHE = DATA / "cgf-geometric-cache.npz"
OUT_ART = ROOT / "artifacts" / "cgf_v4_model_export.json"
OUT_DATA = DATA / "cgf-v4-model-export.json"
OUT_FIX = DATA / "cgf-v4-ts-fixture.json"


def _rnd(obj, digits=7):
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, list):
        return [_rnd(x, digits) for x in obj]
    return obj


def main():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    L_cot = torch.from_numpy(ckpt["L_cot"])
    alpha = torch.from_numpy(ckpt["region_alpha"])
    faces = torch.from_numpy(ckpt["triangles"])
    adj = torch.from_numpy(ckpt["adj_1ring"])
    aperture = torch.from_numpy(ckpt["aperture_mask"])
    rigid_idx = torch.from_numpy(ckpt["rigid_idx"])

    enc = CounterfactualUtilityEncoder(int(ckpt["in_features"]), 8, 32)
    enc.load_state_dict(ckpt["enc_state"]); enc.eval()

    fus = DiffAnisoCounterfactualFusionV4(468, 8, L_cot=L_cot, use_coalition=True, filter_mode="rational")
    fus.load_state_dict(ckpt["fusion_state"]); fus.eval()

    pdim = int(ckpt["parallax_dim"])
    ref = CGFNetV4Refiner(
        torch.from_numpy(ckpt["phys_pca_basis"]),
        torch.from_numpy(ckpt["phys_pca_scales"]),
        torch.from_numpy(ckpt["gauge_pca_basis"]),
        torch.from_numpy(ckpt["gauge_pca_scales"]),
        L_cot, aperture,
        torch.from_numpy(ckpt["vertex_normals"]),
        torch.from_numpy(ckpt["ridge_mask"]),
        torch.zeros(468, 3), torch.zeros(4, 468, 3),
        torch.zeros(4), torch.ones(4),
        torch.zeros(pdim), torch.ones(pdim),
    )
    ref.load_state_dict(ckpt["refiner_state"]); ref.eval()

    def lin(m):
        return {"weight": _rnd(m.weight.detach().tolist(), 7), "bias": _rnd(m.bias.detach().tolist(), 7)}

    export = {
        "format": "cgf-net-v4",
        "vertexCount": 468, "nRegions": 8, "inFeatures": int(ckpt["in_features"]),
        "embedDim": 32, "parallaxDim": pdim,
        "physPcaModes": int(ckpt["phys_pca_basis"].shape[1]),
        "gaugePcaModes": int(ckpt["gauge_pca_basis"].shape[1]),
        "rigidIdx": ckpt["rigid_idx"].tolist(),
        "ridgeMask": ckpt["ridge_mask"].astype(int).tolist(),
        "vertexNormals": _rnd(ckpt["vertex_normals"].tolist(), 7),
        "enc": {
            "regEmb": _rnd(enc.reg_emb.weight.detach().tolist(), 7),
            "view0": lin(enc.view_enc[0]), "view2": lin(enc.view_enc[2]),
            "util0": lin(enc.utility_head[0]), "util2": lin(enc.utility_head[2]),
        },
        "fusion": {
            "logGamma": _rnd(fus.log_gamma.detach().tolist(), 7),
            "theta": _rnd(fus.theta.detach().tolist(), 7),
            "beta": _rnd(fus.beta.detach().tolist(), 7),
            "logitKappa": _rnd(fus.logit_kappa.detach().tolist(), 7),
            "logitRay": _rnd(fus.logit_ray.detach().tolist(), 7),
            "logMu": _rnd(fus.log_mu.detach().tolist(), 7),
        },
        "refiner": {
            "physPcaBasis": _rnd(ckpt["phys_pca_basis"].tolist(), 6),
            "physPcaScales": _rnd(ckpt["phys_pca_scales"].tolist(), 7),
            "gaugePcaBasis": _rnd(ckpt["gauge_pca_basis"].tolist(), 6),
            "gaugePcaScales": _rnd(ckpt["gauge_pca_scales"].tolist(), 7),
            "apertureMask": _rnd(ckpt["aperture_mask"].tolist(), 6),
            "b0": _rnd(ref.b0[0].detach().tolist(), 7),
            "BAff": _rnd(ref.B_aff.detach().tolist(), 6),
            "scaleMean": _rnd(ref.scale_mean[0].detach().tolist(), 7),
            "scaleStd": _rnd(ref.scale_std[0].detach().tolist(), 7),
            "parallaxMean": _rnd(ref.parallax_mean[0].detach().tolist(), 7),
            "parallaxStd": _rnd(ref.parallax_std[0].detach().tolist(), 7),
            "deltaPhysMean": _rnd(ref.delta_phys_mean[0].detach().tolist(), 7),
            "deltaGaugeMean": _rnd(ref.delta_gauge_mean[0].detach().tolist(), 7),
            "oodQ95": round(float(ref.ood_q95.item()), 7),
            "oodIqr": round(float(ref.ood_iqr.item()), 7),
            "oodGamma": round(float(ref.ood_gamma.item()), 7),
            "logMCap": round(float(ref.log_m_cap.item()), 7),
            "epiA": round(float(ref.epi_a.item()), 7),
            "epiB": round(float(ref.epi_b.item()), 7),
            "epiC": round(float(ref.epi_c.item()), 7),
            "feat0": lin(ref.feat_net[0]), "feat3": lin(ref.feat_net[3]),
            "physPcaHead": lin(ref.phys_pca_head),
            "physLocHead": lin(ref.phys_loc_head),
            "gaugePcaHead": lin(ref.gauge_pca_head),
            "metric0": lin(ref.metric_head[0]),
            "metric2": lin(ref.metric_head[2]),
        },
        "baryReadout": ckpt["bary_readout"],
        "regionAlpha": _rnd(ckpt["region_alpha"].tolist(), 6),
        "triangles": ckpt["triangles"].tolist(),
        "poissonInv": _rnd(fus.poisson_inv.detach().tolist(), 6),
        "biharmInv": _rnd(ref.biharm_inv.detach().tolist(), 6),
        "SAp": _rnd(ref.S_ap.detach().tolist(), 6),
        "adj1Ring": _rnd(ckpt["adj_1ring"].tolist(), 6),
    }
    blob = json.dumps(export)
    OUT_ART.parent.mkdir(parents=True, exist_ok=True)
    OUT_ART.write_text(blob, encoding="utf-8")
    OUT_DATA.write_text(blob, encoding="utf-8")
    print(f"wrote {OUT_ART} ({OUT_ART.stat().st_size / (1024 * 1024):.2f} MB)")

    # Build multi-subject deterministic parity fixture (first 3 RDF-11 validation subjects)
    cache = np.load(CACHE, allow_pickle=False)
    subjects_fx = []
    for idx in range(3):
        f20 = cache["va_b_X"][idx]; xv = cache["va_b_X_views"][idx]
        dr = cache["va_b_d_rays"][idx]; vs = cache["va_b_vis"][idx]
        mf = cache["va_b_m_full"][idx]; ml = cache["va_b_m_loo"][idx]
        with torch.no_grad():
            tX = torch.from_numpy(f20[None]); tXv = torch.from_numpy(xv[None])
            tDr = torch.from_numpy(dr[None]); tVs = torch.from_numpy(vs[None])
            tMf = torch.from_numpy(mf[None]); tMl = torch.from_numpy(ml[None])
            h, u = enc(tX)
            xs1, xc, xst, lmin, uc, sj = fus(tXv, tDr, tVs, tMf, tMl, u, alpha)
            p = compute_parallax_features(xs1, xst, lmin, tDr, alpha)
            er = compute_rigid_epipolar_residual(tXv, tDr, xs1, rigid_idx)

            d_rdf, _, dm_rdf, cf_rdf = ref(xs1, h, u, p, uc, sj, er, domain="rdf", use_ood_gate=True)
            xr_rdf, rt_rdf, fl_rdf = local_jacobian_topology_guard(tMf, xs1 + d_rdf - tMf, faces, adj)

            d_can, _, dm_can, cf_can = ref(xs1, h, u, p, uc, sj, er, domain="canonical", use_ood_gate=True)
            xr_can, rt_can, fl_can = local_jacobian_topology_guard(tMf, xs1 + d_can - tMf, faces, adj)

        subjects_fx.append({
            "subjectIndex": idx,
            "X": f20.tolist(), "X_views": xv.tolist(), "d_rays": dr.tolist(),
            "vis": vs.tolist(), "m_full": mf.tolist(), "m_loo": ml.tolist(),
            "expected": {
                "u_hat": u[0].numpy().tolist(),
                "x_stage1": xs1[0].numpy().tolist(),
                "e_rigid": float(er.item()),
                "delta_m": dm_rdf[0].numpy().tolist(),
                "rdf": {"x_safe": xr_rdf[0].numpy().tolist(), "retention": float(rt_rdf.item()), "flips": int(fl_rdf.item()), "confGate": float(cf_rdf.item())},
                "canonical": {"x_safe": xr_can[0].numpy().tolist(), "retention": float(rt_can.item()), "flips": int(fl_can.item()), "confGate": float(cf_can.item())},
            },
        })
    OUT_FIX.write_text(json.dumps({"subjects": subjects_fx}), encoding="utf-8")
    print(f"wrote {OUT_FIX} ({OUT_FIX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
