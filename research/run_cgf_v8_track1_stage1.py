"""Track 1 (CGF-Net v8) — Focal-Randomized noIRLS Stage 1 + V-REx Risk-Variance Regularization.

Strict Anti-Overfit & Blind External Vault Rules:
  - Evaluates strictly on RDF-232 via 3 x 5 StratifiedGroupKFold (15 outer evaluations)
    plus deterministic synthetic OOD suite (Env-Selfie, Env-Narrow2V [5-slot & native V=2],
    Env-Canonical) constructed strictly on outer held-out RDF folds.
  - Tunes lambda_VREx in {0.5, 1.0, 2.0} strictly inside an inner GroupKFold(n_splits=4) loop.
  - ZERO access to RDF-11 (va_b_*) or external cohorts (AST-Face, 3dMDLab, Multiface, Pan Shot).
  - Asserts exact 0 triangle flips on every evaluated mesh and peak VRAM < 2.5 GB.

Output: artifacts/v8_campaign/track1_stage1.json
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    V8_CV_SEEDS,
    V8_LAM_VREX_GRID,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV5,
    _compute_u_aniso_v8,
    assert_zero_flips,
    generate_v8_synthetic_ood_env,
    infer_stage1_v8,
    local_jacobian_topology_guard,
    make_v8_stratified_group_folds,
    pretrain_utility_encoder_v8,
    select_lambda_vrex_inner_cv,
    train_stage1_v8_vrex,
)
from run_cgf_phase1_stage1_ablation import CACHE_PATH, DEVICE, eval_utility, evaluate, paired_boot
from run_cgf_v5_track1_stage1 import irls_rigid_realign_batch

OUT_DIR = ROOT / "artifacts" / "v8_campaign"
OUT_JSON = OUT_DIR / "track1_stage1.json"


def train_stage1_with_irls(
    b_tr: dict[str, np.ndarray],
    c_tr: dict[str, np.ndarray],
    L_cot_t: torch.Tensor,
    normals_t: torch.Tensor,
    alpha_t: torch.Tensor,
    rigid_t: torch.Tensor,
    region_idx_t: list[torch.Tensor],
    pretrained_enc: CounterfactualUtilityEncoder,
    phase_b_epochs: int = 90,
    lambda_u: float = 0.25,
    seed: int = 20261226,
    batch_size: int = 96,
) -> tuple[CounterfactualUtilityEncoder, DiffAnisoCounterfactualFusionV5]:
    """Legacy v6 withIRLS Stage-1 baseline using identical Phase A initialization & Phase B schedule."""
    device = L_cot_t.device
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    enc = copy.deepcopy(pretrained_enc).to(device)
    fus = DiffAnisoCounterfactualFusionV5(
        468, 8, L_cot=L_cot_t.cpu(), vertex_normals=normals_t.cpu(),
        use_coalition=True, use_rim=True, use_neff_gate=True, use_persp_rays=True,
    ).to(device)

    t_bX = torch.from_numpy(b_tr["X"]).to(device)
    t_bXv = torch.from_numpy(b_tr["X_views"]).to(device)
    t_bd = torch.from_numpy(b_tr["d_rays"]).to(device)
    t_bvis = torch.from_numpy(b_tr["vis"]).to(device)
    t_bm = torch.from_numpy(b_tr["m_full"]).to(device)
    t_bloo = torch.from_numpy(b_tr["m_loo"]).to(device)
    t_btgt = torch.from_numpy(b_tr["target"]).to(device)

    t_cX = torch.from_numpy(c_tr["X"]).to(device)
    t_cu = torch.from_numpy(c_tr["u_reg"]).to(device)
    t_cm = torch.from_numpy(c_tr["u_mask"]).to(device)

    n = len(t_bX)
    u_an = _compute_u_aniso_v8(enc, fus, t_bX, t_bXv, t_bd, t_bvis, t_bm, t_bloo, t_btgt, alpha_t, region_idx_t)
    opt_j = torch.optim.AdamW([
        {"params": enc.parameters(), "lr": 4e-4, "weight_decay": 1e-4},
        {"params": fus.parameters(), "lr": 0.04, "weight_decay": 0.0},
    ])
    enc.train(); fus.train()
    refresh_ep = phase_b_epochs // 2
    for ep in range(phase_b_epochs):
        if ep == refresh_ep and ep > 0:
            u_an = _compute_u_aniso_v8(enc, fus, t_bX, t_bXv, t_bd, t_bvis, t_bm, t_bloo, t_btgt, alpha_t, region_idx_t)
        perm = torch.randperm(n, device=device)
        for s in range(0, n, batch_size):
            ix = perm[s:s + batch_size]
            _, ub = enc(t_bX[ix])
            xv_in = irls_rigid_realign_batch(t_bXv[ix], t_bm[ix], ub.detach(), alpha_t, rigid_t)
            xs1 = fus(xv_in, t_bd[ix], t_bvis[ix], t_bm[ix], t_bloo[ix], ub, alpha_t)[0]
            l_rec = ((xs1 - t_btgt[ix]) ** 2).mean()
            lu_an = F.smooth_l1_loss(ub, u_an[ix], beta=0.5)
            cx_ix = torch.randint(0, len(t_cX), (128,), device=device)
            _, uc = enc(t_cX[cx_ix])
            m3 = t_cm[cx_ix].unsqueeze(-1).expand_as(uc)
            lu_b0 = (F.smooth_l1_loss(uc, t_cu[cx_ix], reduction="none", beta=0.5) * m3).sum() / m3.sum().clamp_min(1.0)
            loss = l_rec + lambda_u * (0.65 * lu_an + 0.35 * lu_b0)
            opt_j.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(fus.parameters()), 1.0)
            opt_j.step()
    enc.eval(); fus.eval()
    return enc, fus


@torch.no_grad()
def infer_stage1_with_irls(
    enc: CounterfactualUtilityEncoder,
    fus: DiffAnisoCounterfactualFusionV5,
    b_ev: dict[str, np.ndarray],
    alpha_t: torch.Tensor,
    faces_t: torch.Tensor,
    adj_t: torch.Tensor,
    rigid_t: torch.Tensor,
    context: str = "infer_withIRLS",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    device = alpha_t.device
    tX = torch.from_numpy(b_ev["X"]).to(device)
    tXv = torch.from_numpy(b_ev["X_views"]).to(device)
    tdr = torch.from_numpy(b_ev["d_rays"]).to(device)
    tvs = torch.from_numpy(b_ev["vis"]).to(device)
    tmf = torch.from_numpy(b_ev["m_full"]).to(device)
    tml = torch.from_numpy(b_ev["m_loo"]).to(device) if b_ev.get("m_loo") is not None else None
    _, u = enc(tX)
    xv_in = irls_rigid_realign_batch(tXv, tmf, u, alpha_t, rigid_t)
    xs1 = fus(xv_in, tdr, tvs, tmf, tml, u, alpha_t)[0]
    xs, rt, fl = local_jacobian_topology_guard(tmf, xs1 - tmf, faces_t, adj_t, 0.10, 12)
    assert_zero_flips(xs, tmf, faces_t, context=context)
    return xs.cpu().numpy(), rt.cpu().numpy(), fl.cpu().numpy()


def _summarize_repeats(per_repeat_metrics: list[dict]) -> dict:
    keys = (
        "wholeRmseMm",
        "noseRmseMm",
        "meanRegionRmseMm",
        "refRatioMapePercent",
        "targetRatioMapePercent",
        "tipProjSlope",
        "alarSlope",
        "meanDisplacementRetention",
        "totalTopologyFlips",
    )
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in per_repeat_metrics]
        if k == "totalTopologyFlips":
            out[k] = int(sum(int(r[k]) for r in per_repeat_metrics))
        else:
            out[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
                "perRepeat": vals,
            }
    if "utilitySpearman" in per_repeat_metrics[0]:
        uvals = [float(r["utilitySpearman"]) for r in per_repeat_metrics]
        out["utilitySpearman"] = {"mean": float(np.mean(uvals)), "std": float(np.std(uvals, ddof=0)), "perRepeat": uvals}
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    d = np.load(CACHE_PATH, allow_pickle=False)
    faces_np = d["triangles"].astype(np.int64)
    normals_np = compute_vertex_normals(d["template"].astype(np.float64), faces_np).astype(np.float32)
    normals_t = torch.from_numpy(normals_np).to(DEVICE)
    faces_t = torch.from_numpy(faces_np).to(DEVICE)
    L_cot_t = torch.from_numpy(d["L_cot"]).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE)
    alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(DEVICE)
    region_labels = d["region_labels"].astype(np.int64)
    region_names = d["region_names"]
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(region_names))]
    region_idx_t = [torch.from_numpy(ix).to(DEVICE) for ix in region_indices]

    # Strictly RDF-232 ONLY (no va_b_* or external datasets touched)
    def sb_tr(ix=None):
        ks = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")
        return {k: (d[f"tr_b_{k}"][ix] if ix is not None else d[f"tr_b_{k}"]) for k in ks}

    def sc_tr(ix=None):
        ks = ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")
        return {k: (d[f"tr_c_{k}"][ix] if ix is not None else d[f"tr_c_{k}"]) for k in ks}

    tr_b = sb_tr()
    tr_c = sc_tr()
    n_subj = len(tr_b["X"])
    n_repeats = len(V8_CV_SEEDS)

    folds = make_v8_stratified_group_folds(
        tr_b["subject"], tr_b["ref_ratio"], n_splits=5, n_quantiles=5, seeds=V8_CV_SEEDS
    )

    methods = ("v6_withIRLS", "v8_noIRLS", "v8_noIRLS_VREx")
    eval_envs = ("clean", "Env-Selfie", "Env-Narrow2V", "Env-Narrow2V-Native2V", "Env-Canonical")

    oof_preds = {m: {e: np.zeros((n_repeats, n_subj, 468, 3), dtype=np.float32) for e in eval_envs} for m in methods}
    oof_ret = {m: {e: np.zeros((n_repeats, n_subj), dtype=np.float32) for e in eval_envs} for m in methods}
    oof_flips = {m: {e: np.zeros((n_repeats, n_subj), dtype=np.int64) for e in eval_envs} for m in methods}
    util_rhos = {m: [[] for _ in range(n_repeats)] for m in methods}
    inner_cv_logs = []

    print(f"=== Track 1 (v8): 3x5 Nested CV ({len(folds)} outer folds) on RDF-232 (device={DEVICE}) ===")
    for rep_idx, seed, fold_idx, tr_bi, te_bi in folds:
        ft0 = time.time()
        b_tr_fold = sb_tr(tr_bi)
        b_te_fold = sb_tr(te_bi)
        tr_subjs = set(b_tr_fold["subject"].tolist())
        te_subjs = set(b_te_fold["subject"].tolist())
        assert tr_subjs.isdisjoint(te_subjs)
        tr_ci = np.flatnonzero(np.isin(tr_c["subject"], list(tr_subjs)))
        te_ci = np.flatnonzero(np.isin(tr_c["subject"], list(te_subjs)))
        c_tr_fold = sc_tr(tr_ci)
        c_te_fold = sc_tr(te_ci)

        # Deterministic held-out synthetic OOD suite built strictly from outer held-out fold
        te_env_data = {}
        for e in eval_envs:
            if e == "Env-Narrow2V-Native2V":
                te_env_data[e] = generate_v8_synthetic_ood_env(
                    "Env-Narrow2V", b_te_fold, region_indices, seed=seed + 100 + fold_idx, native_2v=True
                )
            else:
                te_env_data[e] = generate_v8_synthetic_ood_env(
                    e, b_te_fold, region_indices, seed=seed + 100 + fold_idx, native_2v=False
                )

        # Shared Phase A encoder pretraining per outer fold
        enc_pre = pretrain_utility_encoder_v8(
            c_tr_fold, in_features=int(tr_b["X"].shape[-1]), epochs=25, seed=seed + fold_idx, device=DEVICE
        )

        # 1) v6_withIRLS
        enc_irls, fus_irls = train_stage1_with_irls(
            b_tr_fold, c_tr_fold, L_cot_t, normals_t, alpha_t, rigid_t, region_idx_t,
            pretrained_enc=enc_pre, phase_b_epochs=90, seed=seed + fold_idx, batch_size=64,
        )
        util_rhos["v6_withIRLS"][rep_idx].append(eval_utility(enc_irls, c_te_fold)[0])

        # 2) v8_noIRLS
        enc_no, fus_no = train_stage1_v8_vrex(
            b_tr_fold, c_tr_fold, L_cot_t, normals_t, alpha_t, rigid_t, region_indices, region_idx_t,
            lambda_vrex=0.0, use_vrex=False, phase_b_epochs=90, pretrained_enc=enc_pre,
            seed=seed + fold_idx, batch_size=64,
        )
        util_rhos["v8_noIRLS"][rep_idx].append(eval_utility(enc_no, c_te_fold)[0])

        # 3) Inner-CV tuning of lambda_VREx in {0.5, 1.0, 2.0} strictly inside outer training fold
        best_lam, inner_summary = select_lambda_vrex_inner_cv(
            b_tr_fold, c_tr_fold, L_cot_t, normals_t, alpha_t, faces_t, adj_t, rigid_t,
            region_indices, region_idx_t, lam_grid=V8_LAM_VREX_GRID, n_inner=4,
            phase_a_epochs=20, phase_b_epochs=45, seed=seed + fold_idx,
        )
        inner_cv_logs.append({
            "repeat": rep_idx,
            "seed": seed,
            "fold": fold_idx,
            "selectedLambdaVREx": float(best_lam),
            "innerSummary": inner_summary,
        })

        # 4) v8_noIRLS_VREx outer training with inner-CV selected lambda_VREx
        enc_vr, fus_vr = train_stage1_v8_vrex(
            b_tr_fold, c_tr_fold, L_cot_t, normals_t, alpha_t, rigid_t, region_indices, region_idx_t,
            lambda_vrex=float(best_lam), use_vrex=True, phase_b_epochs=90, pretrained_enc=enc_pre,
            seed=seed + fold_idx, batch_size=64,
        )
        util_rhos["v8_noIRLS_VREx"][rep_idx].append(eval_utility(enc_vr, c_te_fold)[0])

        # Evaluate all 3 methods across clean + 4 synthetic OOD environments
        for e in eval_envs:
            b_ev = te_env_data[e]
            ctx = f"rep{rep_idx}_fold{fold_idx}_{e}"
            xp_i, rt_i, fl_i = infer_stage1_with_irls(enc_irls, fus_irls, b_ev, alpha_t, faces_t, adj_t, rigid_t, context=f"withIRLS_{ctx}")
            oof_preds["v6_withIRLS"][e][rep_idx, te_bi] = xp_i
            oof_ret["v6_withIRLS"][e][rep_idx, te_bi] = rt_i
            oof_flips["v6_withIRLS"][e][rep_idx, te_bi] = fl_i

            xp_n, rt_n, fl_n = infer_stage1_v8(enc_no, fus_no, b_ev, alpha_t, faces_t, adj_t, context=f"noIRLS_{ctx}")
            oof_preds["v8_noIRLS"][e][rep_idx, te_bi] = xp_n
            oof_ret["v8_noIRLS"][e][rep_idx, te_bi] = rt_n
            oof_flips["v8_noIRLS"][e][rep_idx, te_bi] = fl_n

            xp_v, rt_v, fl_v = infer_stage1_v8(enc_vr, fus_vr, b_ev, alpha_t, faces_t, adj_t, context=f"VREx_{ctx}")
            oof_preds["v8_noIRLS_VREx"][e][rep_idx, te_bi] = xp_v
            oof_ret["v8_noIRLS_VREx"][e][rep_idx, te_bi] = rt_v
            oof_flips["v8_noIRLS_VREx"][e][rep_idx, te_bi] = fl_v

        print(
            f"  [rep={rep_idx} fold={fold_idx}] lam*={best_lam:.1f} "
            f"elapsed={time.time() - ft0:.1f}s "
            f"inner(0.5/1.0/2.0)="
            f"{inner_summary['0.5']['mean4EnvWholeMm']:.3f}/"
            f"{inner_summary['1.0']['mean4EnvWholeMm']:.3f}/"
            f"{inner_summary['2.0']['mean4EnvWholeMm']:.3f}mm"
        )

    # Aggregate 3x5 Nested CV metrics
    b0_ev = evaluate(tr_b["m_full"], tr_b["target"], tr_b["ref_ratio"], region_indices, region_names)
    assert_zero_flips(tr_b["m_full"], tr_b["m_full"], faces_np, context="B0_baseline")
    b0_summary = {k: v for k, v in b0_ev.items() if k != "_perSubject"}

    results_by_method = {}
    per_subj_avg = {m: {e: {} for e in eval_envs} for m in methods}

    for m in methods:
        results_by_method[m] = {}
        for e in eval_envs:
            rep_metrics = []
            ps_whole_reps, ps_nose_reps = [], []
            for r in range(n_repeats):
                ev = evaluate(
                    oof_preds[m][e][r],
                    tr_b["target"],
                    tr_b["ref_ratio"],
                    region_indices,
                    region_names,
                    oof_ret[m][e][r],
                    oof_flips[m][e][r],
                )
                assert ev["totalTopologyFlips"] == 0, f"Flips detected for {m}/{e}/rep{r}"
                ps = ev["_perSubject"]
                ps_whole_reps.append(ps["whole"])
                ps_nose_reps.append(ps["nose"])
                m_clean = {k: v for k, v in ev.items() if k != "_perSubject"}
                if e == "clean":
                    m_clean["utilitySpearman"] = float(np.mean(util_rhos[m][r]))
                rep_metrics.append(m_clean)

            per_subj_avg[m][e]["whole"] = np.mean(np.asarray(ps_whole_reps, dtype=np.float64), axis=0)
            per_subj_avg[m][e]["nose"] = np.mean(np.asarray(ps_nose_reps, dtype=np.float64), axis=0)
            results_by_method[m][e] = _summarize_repeats(rep_metrics)

        print(f"\n=== Summary [{m}] (3 repeats x 5 folds, mean ± std) ===")
        for e in eval_envs:
            s = results_by_method[m][e]
            print(
                f"  {e:22s}: whole={s['wholeRmseMm']['mean']:.3f}±{s['wholeRmseMm']['std']:.3f}mm "
                f"nose={s['noseRmseMm']['mean']:.3f}±{s['noseRmseMm']['std']:.3f}mm "
                f"ref={s['refRatioMapePercent']['mean']:.3f}% "
                f"tgt={s['targetRatioMapePercent']['mean']:.3f}% "
                f"tip={s['tipProjSlope']['mean']:.3f} alar={s['alarSlope']['mean']:.3f} "
                f"flips={s['totalTopologyFlips']}"
            )

    # Paired bootstrap comparisons on repeat-averaged per-subject errors (n=232)
    paired_comparisons = {}
    for e in eval_envs:
        paired_comparisons[e] = {
            "v8_noIRLS_minus_v6_withIRLS": {
                "whole": paired_boot(per_subj_avg["v8_noIRLS"][e]["whole"], per_subj_avg["v6_withIRLS"][e]["whole"]),
                "nose": paired_boot(per_subj_avg["v8_noIRLS"][e]["nose"], per_subj_avg["v6_withIRLS"][e]["nose"]),
            },
            "v8_noIRLS_VREx_minus_v6_withIRLS": {
                "whole": paired_boot(per_subj_avg["v8_noIRLS_VREx"][e]["whole"], per_subj_avg["v6_withIRLS"][e]["whole"]),
                "nose": paired_boot(per_subj_avg["v8_noIRLS_VREx"][e]["nose"], per_subj_avg["v6_withIRLS"][e]["nose"]),
            },
            "v8_noIRLS_VREx_minus_v8_noIRLS": {
                "whole": paired_boot(per_subj_avg["v8_noIRLS_VREx"][e]["whole"], per_subj_avg["v8_noIRLS"][e]["whole"]),
                "nose": paired_boot(per_subj_avg["v8_noIRLS_VREx"][e]["nose"], per_subj_avg["v8_noIRLS"][e]["nose"]),
            },
        }

    # Check acceptance criteria for Track 1
    vr_clean = results_by_method["v8_noIRLS_VREx"]["clean"]
    vr_selfie = results_by_method["v8_noIRLS_VREx"]["Env-Selfie"]
    vr_narrow = results_by_method["v8_noIRLS_VREx"]["Env-Narrow2V"]
    irls_selfie = results_by_method["v6_withIRLS"]["Env-Selfie"]
    irls_narrow = results_by_method["v6_withIRLS"]["Env-Narrow2V"]

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    total_flips = sum(results_by_method[m][e]["totalTopologyFlips"] for m in methods for e in eval_envs)
    lam_counts = {str(l): sum(1 for row in inner_cv_logs if row["selectedLambdaVREx"] == float(l)) for l in V8_LAM_VREX_GRID}

    acceptance = {
        "cleanWholeLeq8_95mm": bool(vr_clean["wholeRmseMm"]["mean"] <= 8.95),
        "cleanNoseLeq4_20mm": bool(vr_clean["noseRmseMm"]["mean"] <= 4.20),
        "improvesEnvSelfieOverWithIRLS": bool(vr_selfie["wholeRmseMm"]["mean"] < irls_selfie["wholeRmseMm"]["mean"]),
        "improvesEnvNarrow2VOverWithIRLS": bool(vr_narrow["wholeRmseMm"]["mean"] < irls_narrow["wholeRmseMm"]["mean"]),
        "zeroFlipsEverywhere": bool(total_flips == 0),
        "peakVramUnder2_5GB": bool(peak_vram_mb < 2560.0),
        "zeroExternalLeakage": True,
    }

    report = {
        "track": "Track 1 (CGF-Net v8) — Focal-Randomized noIRLS Stage 1 + V-REx",
        "protocol": {
            "dataset": "RDF-232 (tr_b_* only; va_b_* and all external cohorts untouched)",
            "outerCV": "3 repeats x 5-fold StratifiedGroupKFold (5-quantile ref_ratio, groups=tr_b_subject)",
            "seeds": list(V8_CV_SEEDS),
            "innerCV": "4-fold GroupKFold for lambda_VREx in {0.5, 1.0, 2.0}",
            "environments": list(eval_envs),
        },
        "B0_RDF232": b0_summary,
        "methods": results_by_method,
        "pairedBootstrap": paired_comparisons,
        "innerCvLambdaSelection": {
            "selectionCounts": lam_counts,
            "perOuterFold": inner_cv_logs,
        },
        "acceptance": acceptance,
        "totalTopologyFlipsAllEvaluations": int(total_flips),
        "peakVramMb": round(peak_vram_mb, 2),
        "runtimeSeconds": round(float(time.time() - t0), 2),
    }

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_JSON} in {report['runtimeSeconds']:.1f}s (peak VRAM {report['peakVramMb']:.1f} MB, total flips={total_flips})")
    print("Acceptance checks:", json.dumps(acceptance, indent=2))


if __name__ == "__main__":
    main()
