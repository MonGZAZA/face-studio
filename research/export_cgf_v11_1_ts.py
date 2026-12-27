"""Export winning CGF-v11.1-Full checkpoint to public/models/cgf-net-production.json (< 8.5 MB) + fixture."""
from __future__ import annotations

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
    AsymmetricRayNullspaceGateV11,
    CGFNetV8Refiner,
    CounterfactualUtilityEncoder,
    DetachedNormalClinicalCalibratorV11_1,
    DiffAnisoCounterfactualFusionV5,
    LtsBest3of5GateV11,
    PnCurvedAnthropometricReadout,
    ScanNormalMicroDistillerV10,
    WildPhysicalExpertV11_1,
    build_fiber_bundle_masks,
    build_v8_gate_zfeat,
    compute_camera_constellation_zcam,
    compute_harmonic_coupling_Hsr,
    compute_inter_view_disp_v8,
    compute_parallax_features_v8,
    compute_perspective_kappa_est_v8,
    compute_profile_and_frontal_chords_v8,
    compute_zcam_raw_v11_1,
    local_jacobian_topology_guard,
)
from run_cgf_v5_1_paper_lock import build_2ring_mask

DATA = ROOT / "research-data"
CACHE = DATA / "cgf-geometric-cache.npz"
WILD = ROOT / "artifacts" / "v10_campaign" / "wild_3d_multidomain_cache.npz"
CKPT = ROOT / "artifacts" / "cgf_v11_1_checkpoints" / "CGF-v11.1-Full.pt"
OUT_ART = ROOT / "artifacts" / "cgf_v11_1_model_export.json"
OUT_DATA = DATA / "cgf-v11-1-model-export.json"
OUT_PUB = ROOT / "public" / "models" / "cgf-net-production.json"
OUT_FIX = DATA / "cgf-v11-1-ts-fixture.json"


def _rnd(obj, digits=6):
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, list):
        return [_rnd(x, digits) for x in obj]
    return obj


def _lin(m):
    return {"weight": _rnd(m.weight.detach().tolist(), 6), "bias": _rnd(m.bias.detach().tolist(), 6)}


def _conv(m):
    return {"weight": _rnd(m.weight.detach().tolist(), 6), "bias": _rnd(m.bias.detach().tolist(), 6), "stride": int(m.stride[0]), "padding": int(m.padding[0])}


def main():
    cache = np.load(CACHE, allow_pickle=False)
    wd = np.load(WILD, allow_pickle=False)
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    hp = ckpt["locked_hyperparams"]

    template = cache["template"]; faces_np = cache["triangles"].astype(np.int64)
    normals_np = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    L_cot_np = cache["L_cot"]; region_labels = cache["region_labels"].astype(np.int64)
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)

    L_cot = torch.from_numpy(L_cot_np); normals = torch.from_numpy(normals_np)
    alpha = torch.from_numpy(cache["region_alpha"]); faces = torch.from_numpy(faces_np)
    adj = torch.from_numpy(cache["adj_1ring"]); rigid_idx = torch.from_numpy(RIGID_UPPER_FACE)
    inv_loc = torch.linalg.inv(torch.eye(468) + 1.5 * L_cot.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).view(468, 1)
    S_ala = (m_ala * inv_loc) * m_ala.T; S_tip = (m_tip * inv_loc) * m_tip.T

    in_features = int(cache["tr_b_X"].shape[-1]); k_modes = int(hp["k_modes"])
    enc = CounterfactualUtilityEncoder(in_features, 8, 32); enc.load_state_dict(ckpt["enc"]); enc.eval()
    fus = DiffAnisoCounterfactualFusionV5(468, 8, L_cot=L_cot, vertex_normals=normals, use_coalition=True, use_rim=True, use_neff_gate=True, use_persp_rays=True); fus.load_state_dict(ckpt["fus"]); fus.eval()
    ref = CGFNetV8Refiner(torch.zeros(1404, k_modes), torch.ones(k_modes), normals, ridge_mask, H_sr, torch.zeros(468, 3), torch.zeros(23), torch.ones(23), S_ala, S_tip, k_modes=k_modes, in_dim=8*33+468*3+23, n_heads=3, drop_p=float(hp["drop_p"]), shrink_tau=float(hp["shrink_tau"])); ref.load_state_dict(ckpt["ref"]); ref.eval()
    expert = WildPhysicalExpertV11_1(in_dim=8*33+468*3+23, k_modes=k_modes, rank=int(hp["wild_rank"]), cam_dim=8); expert.load_state_dict(ckpt["expert"]); expert.eval()
    distiller = ScanNormalMicroDistillerV10(out_dim=9); distiller.load_state_dict(ckpt["distiller"]); distiller.eval()
    lts_gate = LtsBest3of5GateV11.from_dict(ckpt["lts_gate"])
    ray_gate = AsymmetricRayNullspaceGateV11.from_dict(ckpt["ray_gate"])
    cal = DetachedNormalClinicalCalibratorV11_1.from_dict(ckpt["clinical_cal"])
    bary_raw = {"tri_ids": ckpt["bary_readout"]["tri_ids"].tolist(), "bary": ckpt["bary_readout"]["bary"].tolist()}
    pn_raw = {"steps": int(ckpt["pn_readout"]["steps"]), "triLists": [np.asarray(x, dtype=np.int64).tolist() for x in ckpt["pn_readout"]["triLists"]], "scaleBias": float(ckpt["pn_readout"]["scaleBias"])}
    q90_scale = float(ckpt["conformal_q90_scale"])

    rows, cols = np.nonzero(np.abs(L_cot_np) > 1e-8)
    lcot_sparse = [[r, c, round(float(L_cot_np[r, c]), 5)] for r, c in zip(rows.tolist(), cols.tolist())]

    export = {
        "format": "cgf-net-v11.1", "version": "CGF-Net v11.1",
        "vertexCount": 468, "nRegions": 8, "inFeatures": in_features,
        "embedDim": 32, "kModes": k_modes, "featDim": 23, "wildRank": int(hp["wild_rank"]),
        "shrinkTau": float(ref.shrink_tau), "shrinkEps": float(ref.shrink_eps),
        "conformalQ90Scale": round(q90_scale, 6),
        "rigidIdx": RIGID_UPPER_FACE.tolist(),
        "ridgeIdx": np.flatnonzero(ridge_mask).tolist(),
        "sheetIdx": np.flatnonzero(~ridge_mask).tolist(),
        "vertexNormals": _rnd(normals_np.tolist(), 5),
        "HSr": _rnd(H_sr.tolist(), 4),
        "enc": {"regEmb": _rnd(enc.reg_emb.weight.detach().tolist(), 6), "view0": _lin(enc.view_enc[0]), "view2": _lin(enc.view_enc[2]), "util0": _lin(enc.utility_head[0]), "util2": _lin(enc.utility_head[2])},
        "fusion": {
            "logGamma": _rnd(fus.log_gamma.detach().tolist(), 6), "theta": _rnd(fus.theta.detach().tolist(), 6),
            "beta": _rnd(fus.beta.detach().tolist(), 6), "logitRay": _rnd(fus.logit_ray.detach().tolist(), 6),
            "logMu": _rnd(fus.log_mu.detach().tolist(), 6), "logTau": _rnd(fus.log_tau.detach().tolist(), 6),
            "logitRim": _rnd(fus.logit_rim.detach().tolist(), 6),
            "logAlphaMult": round(float(fus.log_alpha_mult.item()), 6), "logAlphaSkew": round(float(fus.log_alpha_skew.item()), 6), "logitKappaCam": round(float(fus.logit_kappa_cam.item()), 6),
        },
        "refiner": {
            "basis": _rnd(ref.basis.detach().tolist(), 5), "scales": _rnd(ref.scales.detach().tolist(), 6),
            "bReg": _rnd(ref.b_reg[0].detach().tolist(), 6), "deltaShapeMean": _rnd(ref.delta_shape_mean[0].detach().tolist(), 6),
            "deltaScaleMean": round(float(ref.delta_scale_mean.item()), 6), "pMean": _rnd(ref.p_mean[0].detach().tolist(), 6), "pStd": _rnd(ref.p_std[0].detach().tolist(), 6),
            "heads": [{"m0": _lin(h.mlp[0]), "m3": _lin(h.mlp[3]), "pcaH": _lin(h.pca_h), "scaleH": _lin(h.scale_h), "logVar": _lin(h.log_var)} for h in ref.heads],
        },
        "expert": {
            "fc1": _lin(expert.fc1), "film": _lin(expert.film), "fc2": _lin(expert.fc2),
            "camMu": _rnd(expert.cam_mu[0].detach().tolist(), 6), "camStd": _rnd(expert.cam_std[0].detach().tolist(), 6),
            "gateW": _rnd(expert.gate_w.detach().tolist(), 6), "gateB": round(float(expert.gate_b.item()), 6),
            "wildEQ97": round(float(expert.wild_e_q97.item()), 6), "wildEIqr": round(float(expert.wild_e_iqr.item()), 6),
        },
        "distiller": {"conv1": _conv(distiller.conv1), "conv2": _conv(distiller.conv2), "conv3": _conv(distiller.conv3), "fc1": _lin(distiller.dw_head[2]), "fc2": _lin(distiller.dw_head[4])},
        "clinicalCal": cal.to_dict(),
        "ltsGate": lts_gate.to_dict(), "rayGate": ray_gate.to_dict(),
        "baryReadout": {"tri_ids": bary_raw["tri_ids"], "bary": _rnd(bary_raw["bary"], 6)},
        "pnReadout": pn_raw,
        "regionAlpha": _rnd(cache["region_alpha"].tolist(), 4),
        "triangles": faces_np.tolist(), "poissonInv": _rnd(fus.poisson_inv.detach().tolist(), 4),
        "lCotSparse": lcot_sparse, "adj1Ring": _rnd(cache["adj_1ring"].tolist(), 4),
    }

    blob = json.dumps(export, separators=(",", ":"))
    for dst in (OUT_ART, OUT_DATA, OUT_PUB):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(blob, encoding="utf-8")
        print(f"wrote {dst} ({dst.stat().st_size / (1024 * 1024):.2f} MB)")

    va_crops = wd["va_hp_crops"]
    subjects = []
    for idx in range(3):
        f20 = cache["va_b_X"][idx]; xv0 = cache["va_b_X_views"][idx]
        dr = cache["va_b_d_rays"][idx]; vs = cache["va_b_vis"][idx]
        mf = cache["va_b_m_full"][idx]; ml = cache["va_b_m_loo"][idx]
        cr = va_crops[idx]
        with torch.no_grad():
            tX = torch.from_numpy(f20[None]); tXv = torch.from_numpy(xv0[None])
            tDr = torch.from_numpy(dr[None]); tVs = torch.from_numpy(vs[None])
            tMf = torch.from_numpy(mf[None]); tMl = torch.from_numpy(ml[None])
            hv, ub = enc(tX)
            cm, mb, vis_e, loo_e, u_e = lts_gate.apply(tXv, tDr, tVs, tMf, tMl, ub, L_cot, rigid_idx)
            xs1, _, xst, lm, _, _ = fus(tXv, tDr, vis_e, mb, loo_e, u_e, alpha)
            z_raw = compute_zcam_raw_v11_1(tXv, tDr, xs1, rigid_idx, cm)
            zc_const = compute_camera_constellation_zcam(tXv, tDr, xs1, rigid_idx, cm)
            g_w = expert.score_g_wild(z_raw)
            a_w = expert.score_alpha_wild(z_raw[:, 4], cm)
            a_g = ray_gate.score_alpha_gauge(zc_const)
            dn9 = distiller(torch.from_numpy(cr[None]), view_mask=cm).numpy()
        subjects.append({
            "subjectIndex": idx,
            "X": f20.tolist(), "X_views": xv0.tolist(), "d_rays": dr.tolist(),
            "vis": vs.tolist(), "m_full": mf.tolist(), "m_loo": ml.tolist(),
            "hp_crops": _rnd(cr.tolist(), 4),
            "expected": {
                "cleanMask": cm[0].numpy().tolist(),
                "gWild": float(g_w[0].item()), "alphaWild": float(a_w[0].item()), "alphaGauge": float(a_g[0].item()),
                "dn9": _rnd(dn9[0].tolist(), 5),
            },
        })
    OUT_FIX.write_text(json.dumps({"subjects": subjects}, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT_FIX} ({len(subjects)} subjects, {OUT_FIX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
