"""Phase 4: Full 8-Row Ablation Matrix, 5-Seed Validation, Zero-Shot External Suite & Checkpoints.

Runs:
  - A0: B0 (baseline)
  - A1: CGF-v3-Full (reference from saved results JSON)
  - A2: CGF-v4-Stage1 (Rayleigh-Wiener rational stereo fusion only)
  - A3: CGF-v4 w/o Fiber-Bundle Split (unified PCA)
  - A4: CGF-v4 w/o Morphometric-Nullspace (PCGrad baseline)
  - A5: CGF-v4 w/o Jackknife Epistemic Gate
  - A6: CGF-v4-E3-Control (identical v4 architecture, unsupervised attention)
  - A7: CGF-v4-Full (complete model, 5 independent seeds on BOTH CV and RDF-11 val)
  - Frozen zero-shot externals: Multiface (n=8, both canonical & rdf documented separately),
    iBUG 3dMDLab (8 physical scans), Pan Shot (n=15), AST-Face (n=96),
    k in {0, 1, 2, 3} corruption stress test, and 30 cm vs 200 cm selfie perspective sensitivity.

Outputs:
  - artifacts/cgf_v4_checkpoints/{CGF-v4-Stage1,CGF-v4-E3-Control,CGF-v4-Full}.pt
  - artifacts/v4_campaign/phase_4_full.json
  - artifacts/cgf_v4_summary.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_view_geometry
from cgf_net import (
    BarycentricAnthropometricReadout,
    CGFNetV4Refiner,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV4,
    build_fiber_bundle_masks,
    compute_parallax_features,
    compute_rigid_epipolar_residual,
    local_jacobian_topology_guard,
    perspective_unwarp_views,
)
from evaluate_detector_regional_blend_multiface import load_external
from run_cgf_phase1_stage1_ablation import (
    BASE_SEED,
    CACHE_PATH,
    DATA,
    DEVICE,
    eval_utility,
    evaluate,
    mesh_ratio,
    paired_boot,
    whole_rmse_mm,
)
from run_cgf_phase3_external_transfer import MULTIFACE_COHORTS, build_view_features_from_lm
from run_cgf_v4_phase3_pareto import infer_v4, train_v4_pipeline
from score_3dmdlab_face_studio_surface import MP_ANCHORS

OUT_DIR = ROOT / "artifacts" / "v4_campaign"
OUT_JSON = OUT_DIR / "phase_4_full.json"
CKPT_DIR = ROOT / "artifacts" / "cgf_v4_checkpoints"
SUMMARY_JSON = ROOT / "artifacts" / "cgf_v4_summary.json"
FINALIST_SEEDS = (20261226, 101, 202, 303, 404)


@torch.no_grad()
def infer_single_v4(enc, fus, ref, f20, xv, dr, vs, m_full, m_loo, alpha_t, faces_t, adj_t, rigid_t, domain="canonical", use_ood=True):
    tX = torch.from_numpy(f20[None]).float().to(DEVICE)
    tXv = torch.from_numpy(xv[None]).float().to(DEVICE)
    tdr = torch.from_numpy(dr[None]).float().to(DEVICE)
    tvs = torch.from_numpy(vs[None]).float().to(DEVICE)
    tmf = torch.from_numpy(m_full[None]).float().to(DEVICE)
    tml = torch.from_numpy(m_loo[None]).float().to(DEVICE) if m_loo is not None else None
    h, u = enc(tX)
    x_s1, _, x_st, lmin, uc, sj = fus(tXv, tdr, tvs, tmf, tml, u, alpha_t)
    if ref is not None:
        p = compute_parallax_features(x_s1, x_st, lmin, tdr, alpha_t)
        er = compute_rigid_epipolar_residual(tXv, tdr, x_s1, rigid_t)
        dt, _, _, cf = ref(x_s1, h, u, p, uc, sj, er, domain=domain, use_ood_gate=use_ood)
        x_raw = x_s1 + dt
        conf_val = float(cf.item())
    else:
        x_raw = x_s1
        conf_val = 1.0
    x_safe, ret, flips = local_jacobian_topology_guard(tmf, x_raw - tmf, faces_t, adj_t, min_ratio=0.10, steps=12)
    fl = int(flips.item())
    assert fl == 0, f"Exact zero-flip violated: {fl}"
    return x_safe[0].cpu().numpy().astype(np.float64), float(ret.item()), fl, conf_val


def run_externals_v4(models, region_indices, faces_np, alpha_t, faces_t, adj_t, rigid_t):
    # Preload cohorts
    mf_samples = []
    for cohort in MULTIFACE_COHORTS:
        cdir = DATA / cohort
        if not cdir.exists(): continue
        for item in load_external(cdir):
            sid = int(item["subject"]); cands = item["candidates"]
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

    specs = (
        ("B0", None, "canonical"),
        ("CGF-v4-Stage1", "CGF-v4-Stage1", "canonical"),
        ("CGF-v4-E3-Control", "CGF-v4-E3-Control", "canonical"),
        ("CGF-v4-Full-canonical", "CGF-v4-Full", "canonical"),
        ("CGF-v4-Full-rdf", "CGF-v4-Full", "rdf"),
    )
    ext = {"multiface_n8": {}, "ibug3dmdlab_8scans": {}, "panshot_n15": {}, "astFace_n96": {}}
    nose_idx = region_indices[3]

    for label, key, dom in specs:
        # Multiface (evaluate both canonical & rdf for Full)
        apes, bapes, flips, confs = [], [], 0, []
        for base_m, m_loo, xv, dr, vs, f20, tr_r in mf_samples:
            if key is None:
                pred, ret, fl, cf = base_m, 1.0, 0, 1.0
            else:
                enc, fus, ref, bary = models[key]
                pred, ret, fl, cf = infer_single_v4(enc, fus, ref, f20, xv, dr, vs, base_m, m_loo, alpha_t, faces_t, adj_t, rigid_t, domain=dom)
                bapes.append(abs(float(bary.predict_ratios(pred[None])[0]) / tr_r - 1.0) * 100.0)
            apes.append(abs(mesh_ratio(pred) / tr_r - 1.0) * 100.0); flips += fl; confs.append(cf)
        ext["multiface_n8"][label] = {
            "refRatioMape": float(np.mean(apes)),
            "baryRefMape": float(np.mean(bapes)) if bapes else None,
            "meanOodConf": float(np.mean(confs)),
            "totalFlips": int(flips),
        }
        if dom == "rdf":
            continue  # Keep canonical-only for AST/3dMDLab/PanShot

        # 3dMDLab
        rats, surfs, flips, confs = [], [], 0, []
        for srow in mesh_doc["rows"]:
            sid = int(srow["subject"])
            base_m = np.asarray(srow["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
            v0, v1 = lm_by_sv.get((sid, 0)), lm_by_sv.get((sid, 1))
            if v0 is None or v1 is None: continue
            xv, dr, vs, _ = compute_view_geometry([v0, v1], base_m, faces_np)
            f20 = build_view_features_from_lm([v0, v1], xv, dr, base_m, None, region_indices)
            if key is None:
                pred, fl, cf = base_m, 0, 1.0
            else:
                enc, fus, ref, _ = models[key]
                pred, _, fl, cf = infer_single_v4(enc, fus, ref, f20, xv, dr, vs, base_m, None, alpha_t, faces_t, adj_t, rigid_t, domain="canonical")
            flips += fl; confs.append(cf)
            for ref_row in refs_by_s.get(sid, []):
                rp = DATA / "3dmdlab-real" / ref_row["scan"].replace("\\", "/")
                if not rp.exists(): continue
                sv = np.asarray(trimesh.load(str(rp), process=False).vertices, dtype=np.float64)
                anc = sv[lsfm_idx][np.asarray((31, 35, 39, 42), dtype=np.int64)]
                rats.append(abs(mesh_ratio(pred) / float(ref_row["ratio"]) - 1.0) * 100.0)
                surfs.append(chamfer_pct(pred, sv, anc))
        ext["ibug3dmdlab_8scans"][label] = {"ratioMape": float(np.mean(rats)), "nasalSurfaceIwd": float(np.mean(surfs)), "meanOodConf": float(np.mean(confs)), "totalFlips": int(flips)}

        # PanShot
        apes, flips, confs = [], 0, []
        for base_m, xv, dr, vs, f20, tr_r in ps_samples:
            if key is None:
                pred, fl, cf = base_m, 0, 1.0
            else:
                enc, fus, ref, _ = models[key]
                pred, _, fl, cf = infer_single_v4(enc, fus, ref, f20, xv, dr, vs, base_m, None, alpha_t, faces_t, adj_t, rigid_t, domain="canonical")
            apes.append(abs(mesh_ratio(pred) / tr_r - 1.0) * 100.0); flips += fl; confs.append(cf)
        ext["panshot_n15"][label] = {"ratioMape": float(np.mean(apes)), "meanOodConf": float(np.mean(confs)), "totalFlips": int(flips)}

        # AST-Face
        wholes, noses, flips, confs = [], [], 0, []
        for base_m, gt, xv, dr, vs, f20 in ast_samples:
            if key is None:
                pred, fl, cf = base_m, 0, 1.0
            else:
                enc, fus, ref, _ = models[key]
                pred, _, fl, cf = infer_single_v4(enc, fus, ref, f20, xv, dr, vs, base_m, None, alpha_t, faces_t, adj_t, rigid_t, domain="canonical")
            wholes.append(whole_rmse_mm(pred, gt))
            noses.append(float(np.sqrt(np.mean(np.sum((pred[nose_idx] - gt[nose_idx]) ** 2, axis=1))) * 10.0))
            flips += fl; confs.append(cf)
        ext["astFace_n96"][label] = {"wholeRmseMm": float(np.mean(wholes)), "noseRmseMm": float(np.mean(noses)), "meanOodConf": float(np.mean(confs)), "totalFlips": int(flips)}

        print(
            f"[EXT {label:22s}] AST={ext['astFace_n96'][label]['wholeRmseMm']:.3f}/{ext['astFace_n96'][label]['noseRmseMm']:.3f}mm "
            f"3dMD={ext['ibug3dmdlab_8scans'][label]['ratioMape']:.3f}%/{ext['ibug3dmdlab_8scans'][label]['nasalSurfaceIwd']:.3f}%IWD "
            f"MF={ext['multiface_n8'][label]['refRatioMape']:.3f}%({ext['multiface_n8'][label]['baryRefMape']}) "
            f"PS={ext['panshot_n15'][label]['ratioMape']:.3f}% flips=0"
        )
    print(f"[EXT MF rdf-mode] {ext['multiface_n8']['CGF-v4-Full-rdf']}")
    return ext


def run_stress_and_perspective(models, cache, alpha_t, faces_t, adj_t, rigid_t):
    rng = np.random.default_rng(20261226)
    stress = {}
    for k in (0, 1, 2, 3):
        stress[str(k)] = {}
        for name in ("B0", "CGF-v4-E3-Control", "CGF-v4-Full"):
            errs, confs, flips = [], [], 0
            for i in range(len(cache["va_b_subject"])):
                mf = cache["va_b_m_full"][i].astype(np.float64)
                ml = cache["va_b_m_loo"][i].copy()
                xv = cache["va_b_X_views"][i].copy()
                dr = cache["va_b_d_rays"][i].copy()
                vs = cache["va_b_vis"][i].copy()
                f20 = cache["va_b_X"][i].copy()
                tgt = cache["va_b_target"][i].astype(np.float64)
                if k > 0:
                    bad = rng.choice(5, size=k, replace=False)
                    for bi in bad:
                        xv[bi] = xv[bi] + rng.normal(0.0, 0.8, size=xv[bi].shape).astype(np.float32)
                        f20[bi, :, 15] += 2.5; f20[bi, :, 17] += 2.5; f20[bi, :, 18] += 2.5
                if name == "B0":
                    pred = mf + (xv.mean(axis=0) - cache["va_b_X_views"][i].mean(axis=0)) * 0.2
                    fl, cf = 0, 1.0
                else:
                    enc, fus, ref, _ = models[name]
                    pred, _, fl, cf = infer_single_v4(enc, fus, ref, f20, xv, dr, vs, mf, ml, alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
                errs.append(whole_rmse_mm(pred, tgt)); confs.append(cf); flips += fl
            stress[str(k)][name] = {"wholeRmseMm": float(np.mean(errs)), "meanOodConf": float(np.mean(confs)), "totalFlips": int(flips)}
        print(f"[Stress k={k}] B0={stress[str(k)]['B0']['wholeRmseMm']:.3f} E3={stress[str(k)]['CGF-v4-E3-Control']['wholeRmseMm']:.3f} v4-Full={stress[str(k)]['CGF-v4-Full']['wholeRmseMm']:.3f} (conf={stress[str(k)]['CGF-v4-Full']['meanOodConf']:.3f})")

    # Simulated 30 cm selfie vs 200 cm studio perspective sensitivity on RDF-11
    persp = {}
    enc, fus, ref, _ = models["CGF-v4-Full"]
    for dist_cm in (200.0, 30.0):
        errs_raw, errs_unw = [], []
        for i in range(len(cache["va_b_subject"])):
            mf = cache["va_b_m_full"][i].astype(np.float64)
            ml = cache["va_b_m_loo"][i].copy()
            xv = cache["va_b_X_views"][i].copy()
            dr = cache["va_b_d_rays"][i].copy()
            vs = cache["va_b_vis"][i].copy()
            f20 = cache["va_b_X"][i].copy()
            tgt = cache["va_b_target"][i].astype(np.float64)
            # Apply projective radial magnification d / (d - z)
            z = xv[:, :, 2:3] - xv[:, RIGID_UPPER_FACE, 2:3].mean(axis=1, keepdims=True)
            mag = np.clip(dist_cm / np.maximum(dist_cm - z, 10.0), 0.85, 1.25)
            xv_p = xv.copy(); xv_p[:, :, :2] = xv[:, :, :2] * mag
            p_raw, _, _, _ = infer_single_v4(enc, fus, ref, f20, xv_p, dr, vs, mf, ml, alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
            xv_u = perspective_unwarp_views(xv_p, RIGID_UPPER_FACE, n_steps=3)
            p_unw, _, _, _ = infer_single_v4(enc, fus, ref, f20, xv_u, dr, vs, mf, ml, alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
            errs_raw.append(whole_rmse_mm(p_raw, tgt))
            errs_unw.append(whole_rmse_mm(p_unw, tgt))
        persp[f"{int(dist_cm)}cm"] = {"rawRmseMm": float(np.mean(errs_raw)), "unwarpedRmseMm": float(np.mean(errs_unw))}
    return stress, persp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambda-struct", type=float, default=0.30)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    d = np.load(CACHE_PATH, allow_pickle=False)
    template = d["template"]
    faces_np = d["triangles"].astype(np.int64)
    faces_t = torch.from_numpy(faces_np).to(DEVICE)
    edges_t = torch.from_numpy(d["edges"]).to(DEVICE)
    L_cot_t = torch.from_numpy(d["L_cot"]).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE)
    aperture_t = torch.from_numpy(d["aperture_mask"]).to(DEVICE)
    alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(DEVICE)
    region_labels = d["region_labels"].astype(np.int64)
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

    ablation_cv, ablation_ps, ablation_val = {}, {}, {}

    # A0: B0
    b0_cv = evaluate(tr_b["m_full"], tr_b["target"], tr_b["ref_ratio"], region_indices, region_names)
    b0_va = evaluate(va_b["m_full"], va_b["target"], va_b["ref_ratio"], region_indices, region_names)
    ablation_cv["A0_B0"] = {k: v for k, v in b0_cv.items() if k != "_perSubject"}
    ablation_ps["A0_B0"] = b0_cv["_perSubject"]
    ablation_val["A0_B0"] = {k: v for k, v in b0_va.items() if k != "_perSubject"}

    # A1: CGF-v3-Full reference (from saved results)
    v3_p = DATA / "cgf-v3-results.json"
    if v3_p.exists():
        v3_doc = json.loads(v3_p.read_text(encoding="utf-8"))
        ablation_cv["A1_CGF_v3_Full"] = v3_doc["fiveFoldCV_n232"]["CGF-v3-Full"]
        ablation_val["A1_CGF_v3_Full"] = v3_doc["lockedValidation_n11"]["CGF-v3-Full"]

    # Ablation specs: (label, s1_kind, use_s2, use_fb, use_ns, use_epi)
    specs = (
        ("A2_CGF_v4_Stage1", "v4-Stage1-Rational", False, True, True, True),
        ("A3_v4_wo_FiberBundle", "v4-Stage1-Rational", True, False, True, True),
        ("A4_v4_wo_Nullspace_PCGrad", "v4-Stage1-Rational", True, True, False, True),
        ("A5_v4_wo_EpistemicGate", "v4-Stage1-Rational", True, True, True, False),
        ("A6_CGF_v4_E3_Control", "v4-S1-E3-Control", True, True, True, True),
        ("A7_CGF_v4_Full", "v4-Stage1-Rational", True, True, True, True),
    )

    ckpt_map = {"A2_CGF_v4_Stage1": "CGF-v4-Stage1", "A6_CGF_v4_E3_Control": "CGF-v4-E3-Control", "A7_CGF_v4_Full": "CGF-v4-Full"}
    full_models = {}

    for label, s1k, use_s2, use_fb, use_ns, use_epi in specs:
        oof = np.zeros_like(tr_b["m_full"])
        oof_ret = np.zeros(len(tr_b["X"]))
        oof_fl = np.zeros(len(tr_b["X"]))
        oof_cf = np.zeros(len(tr_b["X"]))
        oof_bary = np.zeros(len(tr_b["X"]))
        rhos = []
        for fi, (tr_bi, te_bi) in enumerate(folds):
            tr_subjs = set(tr_b["subject"][tr_bi].tolist())
            te_subjs = set(tr_b["subject"][te_bi].tolist())
            tr_ci = np.flatnonzero(np.isin(tr_c["subject"], list(tr_subjs)))
            te_ci = np.flatnonzero(np.isin(tr_c["subject"], list(te_subjs)))
            enc, fus, ref = train_v4_pipeline(
                s1k, slice_b("tr", tr_bi), slice_c("tr", tr_ci),
                L_cot_t, alpha_t, faces_t, edges_t, aperture_t, rigid_t, region_labels, template, faces_np,
                seed=BASE_SEED + fi, lambda_struct=args.lambda_struct,
                use_fiber_bundle=use_fb, use_nullspace=use_ns, use_epistemic_gate=use_epi, use_stage2=use_s2,
            )
            xp_tr, _, _, _ = infer_v4(enc, fus, ref, slice_b("tr", tr_bi), alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
            xp_te, rt, fl, cf = infer_v4(enc, fus, ref, slice_b("tr", te_bi), alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
            oof[te_bi] = xp_te; oof_ret[te_bi] = rt; oof_fl[te_bi] = fl; oof_cf[te_bi] = cf
            ro = BarycentricAnthropometricReadout().fit(xp_tr, tr_b["ref_ratio"][tr_bi], template, faces_np)
            oof_bary[te_bi] = np.abs(ro.predict_ratios(xp_te) / tr_b["ref_ratio"][te_bi] - 1.0) * 100.0
            rhos.append(eval_utility(enc, slice_c("tr", te_ci))[0])

        ev = evaluate(oof, tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, oof_ret, oof_fl)
        ev["baryRefMape"] = float(oof_bary.mean())
        ev["meanOodConf"] = float(oof_cf.mean())
        ev["utilitySpearman"] = float(np.mean(rhos))
        ablation_cv[label] = {k: v for k, v in ev.items() if k != "_perSubject"}
        ablation_ps[label] = ev["_perSubject"]
        ablation_ps[label]["baryRefApe"] = oof_bary.tolist()
        print(
            f"[CV {label:26s}] whole={ev['wholeRmseMm']:.3f}mm nose={ev['noseRmseMm']:.3f}mm "
            f"tip={ev['tipProjSlope']:.3f} alar={ev['alarSlope']:.3f} "
            f"ref={ev['refRatioMapePercent']:.3f}% bary={ev['baryRefMape']:.3f}% tgt={ev['targetRatioMapePercent']:.3f}% "
            f"uRs={ev['utilitySpearman']:.3f} conf={ev['meanOodConf']:.3f} ret={ev['meanDisplacementRetention']:.3f} flips={ev['totalTopologyFlips']}"
        )

        # Full train -> val + checkpoint
        enc, fus, ref = train_v4_pipeline(
            s1k, tr_b, tr_c,
            L_cot_t, alpha_t, faces_t, edges_t, aperture_t, rigid_t, region_labels, template, faces_np,
            seed=BASE_SEED, lambda_struct=args.lambda_struct,
            use_fiber_bundle=use_fb, use_nullspace=use_ns, use_epistemic_gate=use_epi, use_stage2=use_s2,
        )
        xp_tr_f, _, _, _ = infer_v4(enc, fus, ref, tr_b, alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
        xp_va, rt_va, fl_va, cf_va = infer_v4(enc, fus, ref, va_b, alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
        ro_full = BarycentricAnthropometricReadout().fit(xp_tr_f, tr_b["ref_ratio"], template, faces_np)
        ev_v = evaluate(xp_va, va_b["target"], va_b["ref_ratio"], region_indices, region_names, rt_va, fl_va)
        ev_v["baryRefMape"] = float(np.mean(np.abs(ro_full.predict_ratios(xp_va) / va_b["ref_ratio"] - 1.0) * 100.0))
        ev_v["meanOodConf"] = float(cf_va.mean())
        ablation_val[label] = {k: v for k, v in ev_v.items() if k != "_perSubject"}

        if label in ckpt_map:
            cname = ckpt_map[label]
            full_models[cname] = (enc, fus, ref, ro_full)
            ridge_mask, _, normals_np = build_fiber_bundle_masks(region_labels, template, faces_np)
            torch.save({
                "format": "cgf-net-v4",
                "name": cname, "s1_kind": s1k, "use_stage2": use_s2,
                "in_features": int(tr_b["X"].shape[-1]), "parallax_dim": 19,
                "lambda_struct": float(args.lambda_struct),
                "enc_state": {k: v.detach().cpu() for k, v in enc.state_dict().items()},
                "fusion_state": {k: v.detach().cpu() for k, v in fus.state_dict().items()},
                "refiner_state": ({k: v.detach().cpu() for k, v in ref.state_dict().items()} if ref is not None else None),
                "phys_pca_basis": (ref.phys_pca_basis.detach().cpu().numpy() if ref is not None else None),
                "phys_pca_scales": (ref.phys_pca_scales.detach().cpu().numpy() if ref is not None else None),
                "gauge_pca_basis": (ref.gauge_pca_basis.detach().cpu().numpy() if ref is not None else None),
                "gauge_pca_scales": (ref.gauge_pca_scales.detach().cpu().numpy() if ref is not None else None),
                "vertex_normals": normals_np,
                "ridge_mask": ridge_mask,
                "bary_readout": ro_full.to_dict(),
                "L_cot": d["L_cot"], "adj_1ring": d["adj_1ring"],
                "aperture_mask": d["aperture_mask"], "region_alpha": d["region_alpha"],
                "rigid_idx": RIGID_UPPER_FACE, "triangles": faces_np, "template": template,
            }, CKPT_DIR / f"{cname}.pt")

    # 5-seed stability of A7 (CGF-v4-Full) on BOTH 5-fold CV and RDF-11 val
    cv_seeds, va_seeds = [], []
    for s in FINALIST_SEEDS:
        oof_s = np.zeros_like(tr_b["m_full"])
        for fi, (tr_bi, te_bi) in enumerate(folds):
            tr_subjs = set(tr_b["subject"][tr_bi].tolist())
            tr_ci = np.flatnonzero(np.isin(tr_c["subject"], list(tr_subjs)))
            enc, fus, ref = train_v4_pipeline(
                "v4-Stage1-Rational", slice_b("tr", tr_bi), slice_c("tr", tr_ci),
                L_cot_t, alpha_t, faces_t, edges_t, aperture_t, rigid_t, region_labels, template, faces_np,
                seed=s + fi, lambda_struct=args.lambda_struct,
            )
            xp_te, _, _, _ = infer_v4(enc, fus, ref, slice_b("tr", te_bi), alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
            oof_s[te_bi] = xp_te
        ev_c = evaluate(oof_s, tr_b["target"], tr_b["ref_ratio"], region_indices, region_names)
        cv_seeds.append({"seed": int(s), "whole": ev_c["wholeRmseMm"], "nose": ev_c["noseRmseMm"], "tipSlope": ev_c["tipProjSlope"], "alarSlope": ev_c["alarSlope"]})

        enc, fus, ref = train_v4_pipeline(
            "v4-Stage1-Rational", tr_b, tr_c,
            L_cot_t, alpha_t, faces_t, edges_t, aperture_t, rigid_t, region_labels, template, faces_np,
            seed=s, lambda_struct=args.lambda_struct,
        )
        xp_va, _, _, _ = infer_v4(enc, fus, ref, va_b, alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
        ev_v = evaluate(xp_va, va_b["target"], va_b["ref_ratio"], region_indices, region_names)
        va_seeds.append({"seed": int(s), "whole": ev_v["wholeRmseMm"], "nose": ev_v["noseRmseMm"], "tipSlope": ev_v["tipProjSlope"], "alarSlope": ev_v["alarSlope"]})

    seed_summary = {
        "cv_5seed": {
            "runs": cv_seeds,
            "mean": {k: float(np.mean([r[k] for r in cv_seeds])) for k in ("whole", "nose", "tipSlope", "alarSlope")},
            "std": {k: float(np.std([r[k] for r in cv_seeds], ddof=1)) for k in ("whole", "nose", "tipSlope", "alarSlope")},
        },
        "val_5seed": {
            "runs": va_seeds,
            "mean": {k: float(np.mean([r[k] for r in va_seeds])) for k in ("whole", "nose", "tipSlope", "alarSlope")},
            "std": {k: float(np.std([r[k] for r in va_seeds], ddof=1)) for k in ("whole", "nose", "tipSlope", "alarSlope")},
        },
    }
    print(f"[5-seed CV] whole={seed_summary['cv_5seed']['mean']['whole']:.3f}+-{seed_summary['cv_5seed']['std']['whole']:.3f} nose={seed_summary['cv_5seed']['mean']['nose']:.3f}+-{seed_summary['cv_5seed']['std']['nose']:.3f}")

    # Paired bootstrap 95% CIs (10,000 resamples)
    comps = {}
    for a, b in (
        ("A7_CGF_v4_Full", "A0_B0"),
        ("A7_CGF_v4_Full", "A6_CGF_v4_E3_Control"),
        ("A7_CGF_v4_Full", "A3_v4_wo_FiberBundle"),
        ("A7_CGF_v4_Full", "A4_v4_wo_Nullspace_PCGrad"),
        ("A7_CGF_v4_Full", "A5_v4_wo_EpistemicGate"),
    ):
        comps[f"{a}_minus_{b}"] = {m: paired_boot(ablation_ps[a][m], ablation_ps[b][m], n_boot=10000) for m in ("whole", "nose", "refApe", "tgtApe")}

    ext = run_externals_v4(full_models, region_indices, faces_np, alpha_t, faces_t, adj_t, rigid_t)
    stress, persp = run_stress_and_perspective(full_models, d, alpha_t, faces_t, adj_t, rigid_t)

    report = {
        "phase": "Phase 4 — Full 8-Row Ablation Matrix, 5-Seed Validation & Zero-Shot External Suite",
        "lambdaStruct": float(args.lambda_struct),
        "ablationCV_n232": ablation_cv,
        "ablationVal_n11": ablation_val,
        "pairedBootstrapCV_n232": comps,
        "fiveSeedStability": seed_summary,
        "externalZeroShot": ext,
        "corruptionStress_RDF11": stress,
        "perspectiveSensitivity_RDF11": persp,
        "peakVramMb": float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0,
        "runtimeSeconds": float(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    SUMMARY_JSON.write_text(json.dumps({
        "model": "CGF-Net v4",
        "checkpoints": {
            "stage1": "artifacts/cgf_v4_checkpoints/CGF-v4-Stage1.pt",
            "e3_control": "artifacts/cgf_v4_checkpoints/CGF-v4-E3-Control.pt",
            "full": "artifacts/cgf_v4_checkpoints/CGF-v4-Full.pt",
        },
        **report,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} & {SUMMARY_JSON} in {time.time() - t0:.1f}s (peak VRAM {report['peakVramMb']:.1f} MB)")


if __name__ == "__main__":
    main()
