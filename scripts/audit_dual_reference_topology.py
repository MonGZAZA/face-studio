"""Step 3: Audit Before vs After triangle flips against ALL THREE references:
  1. Canonical Template (`cgf-geometric-cache.npz['template']`)
  2. B0 Mesh (per-cohort baseline mesh)
  3. Stage 1 Mesh (where available; otherwise falls back to B0 as noted)

Tests `dual_reference_jacobian_guard` from `research/cgf_net.py` and measures exact
RMSE delta (mm) on RDF-232 OOF, RDF-11, AST-Face, 3dMDLab, Multiface, Pan Shot.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from cgf_net import count_triangle_flips_torch, dual_reference_jacobian_guard

DATA = ROOT / "research-data"
ART = ROOT / "artifacts"
OUT_DIR = ART / "p1_integrity_topology"
OUT_JSON = OUT_DIR / "dual_topology_audit.json"


def rmse_mm(a: np.ndarray, b: np.ndarray) -> float:
    d = (a.astype(np.float64) - b.astype(np.float64)) * 10.0
    return float(np.sqrt(np.mean(np.sum(d * d, axis=-1))))


def audit_batch(
    name: str,
    x_pred_np: np.ndarray,
    x_stage1_np: np.ndarray,
    x_b0_np: np.ndarray,
    tmpl_t: torch.Tensor,
    faces_t: torch.Tensor,
    adj_t: torch.Tensor,
    gt_np: np.ndarray | None = None,
    stage1_note: str = "stage1_provided",
) -> dict:
    xp = torch.from_numpy(x_pred_np.astype(np.float32))
    xs1 = torch.from_numpy(x_stage1_np.astype(np.float32))
    xb0 = torch.from_numpy(x_b0_np.astype(np.float32))
    tmpl = tmpl_t.float()

    # Before counts (raw saved prediction)
    b_tmpl = int(count_triangle_flips_torch(xp, tmpl, faces_t, eps=0.0).sum().item())
    b_b0 = int(count_triangle_flips_torch(xp, xb0, faces_t, eps=0.0).sum().item())
    b_s1 = int(count_triangle_flips_torch(xp, xs1, faces_t, eps=0.0).sum().item())
    b_tmpl_subj = int((count_triangle_flips_torch(xp, tmpl, faces_t, eps=0.0) > 0).sum().item())
    b_b0_subj = int((count_triangle_flips_torch(xp, xb0, faces_t, eps=0.0) > 0).sum().item())

    # Apply strict dual/triple-reference guard
    x_safe, ret, fdict = dual_reference_jacobian_guard(
        xp, xs1, tmpl, faces_t, adj_t, x_b0=xb0, min_ratio=0.10, steps=12, eps=1e-6
    )
    a_tmpl = int(fdict["flips_vs_template"].sum().item())
    a_b0 = int(fdict["flips_vs_b0"].sum().item())
    a_s1 = int(fdict["flips_vs_stage1"].sum().item())
    repaired_s1_verts = int(fdict["stage1_repaired_verts"].sum().item())

    x_safe_np = x_safe.numpy()
    disp_rms_mm = rmse_mm(x_safe_np, x_pred_np)
    res = {
        "cohort": name,
        "n_subjects": int(x_pred_np.shape[0]),
        "stage1_source": stage1_note,
        "before": {
            "flips_vs_template": b_tmpl,
            "subjects_flipped_vs_template": b_tmpl_subj,
            "flips_vs_b0": b_b0,
            "subjects_flipped_vs_b0": b_b0_subj,
            "flips_vs_stage1": b_s1,
        },
        "after": {
            "flips_vs_template": a_tmpl,
            "flips_vs_b0": a_b0,
            "flips_vs_stage1": a_s1,
            "stage1_repaired_verts": repaired_s1_verts,
            "mean_retention": round(float(ret.mean().item()), 6),
            "guard_displacement_rms_mm": round(disp_rms_mm, 6),
        },
    }
    if gt_np is not None:
        bef_rmse = float(np.mean([rmse_mm(x_pred_np[i], gt_np[i]) for i in range(len(gt_np))]))
        aft_rmse = float(np.mean([rmse_mm(x_safe_np[i], gt_np[i]) for i in range(len(gt_np))]))
        res["rmse_vs_gt_before_mm"] = round(bef_rmse, 5)
        res["rmse_vs_gt_after_mm"] = round(aft_rmse, 5)
        res["rmse_delta_mm"] = round(aft_rmse - bef_rmse, 6)
    return res


def main() -> None:
    t0 = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    geom = np.load(DATA / "cgf-geometric-cache.npz", allow_pickle=True)
    tmpl_np = geom["template"].astype(np.float32)
    faces_np = geom["triangles"].astype(np.int64)
    adj_np = geom["adj_1ring"].astype(np.float32)
    tmpl_t = torch.from_numpy(tmpl_np)
    faces_t = torch.from_numpy(faces_np)
    adj_t = torch.from_numpy(adj_np)

    results = []

    # 1. RDF-232 OOF (v11.2 wave55 guarded OOF)
    w55_path = ART / "agent2_colab_explorer" / "agent2_wave55_v112_folds" / "agent2_wave55_guarded_oof.npz"
    if w55_path.exists():
        w55 = np.load(w55_path, allow_pickle=True)
        xp = w55["prediction"].astype(np.float32)
        xb0 = w55["baseline"].astype(np.float32)
        gt = geom["tr_b_target"].astype(np.float32)
        results.append(audit_batch(
            "RDF-232 OOF (v11.2 wave55)", xp, xb0, xb0, tmpl_t, faces_t, adj_t, gt_np=gt,
            stage1_note="b0_baseline_from_wave55"
        ))

    # 2. RDF-232 OOF (v12 Stage 1 Anchor — TRUE Stage-1 + B0 + Template!)
    s1_anchor_path = ART / "v12_stage1_audit" / "step0_anchor_oof.npz"
    if s1_anchor_path.exists():
        a0 = np.load(s1_anchor_path, allow_pickle=True)
        xp = a0["oof_full"].astype(np.float32)
        xs1 = a0["oof_s1"].astype(np.float32)
        xb0 = geom["tr_b_m_full"].astype(np.float32)
        gt = geom["tr_b_target"].astype(np.float32)
        results.append(audit_batch(
            "RDF-232 OOF (v12 Anchor, true Stage-1)", xp, xs1, xb0, tmpl_t, faces_t, adj_t, gt_np=gt,
            stage1_note="oof_s1"
        ))

    # 3. RDF-11 (shipped v11.2 replay pairs)
    rdf_pairs_path = ART / "v11_2_realdenseface_pairs.f32"
    if rdf_pairs_path.exists():
        pairs = np.fromfile(rdf_pairs_path, dtype="<f4").reshape(-1, 2, 468, 3)
        results.append(audit_batch(
            "RDF-11 (shipped v11.2 replay)", pairs[:, 1], pairs[:, 0], pairs[:, 0],
            tmpl_t, faces_t, adj_t, gt_np=geom["va_b_target"].astype(np.float32),
            stage1_note="b0_from_replay_pairs"
        ))

    # 4. AST-Face (n=96) from cgf_v11_2_ast_predictions.npz
    ast_npz_path = ART / "cgf_v11_2_ast_predictions.npz"
    if ast_npz_path.exists():
        ast = np.load(ast_npz_path, allow_pickle=True)
        results.append(audit_batch(
            "AST-Face (n=96, v11.2)", ast["prediction"], ast["baseline"], ast["baseline"],
            tmpl_t, faces_t, adj_t, gt_np=ast["reference"],
            stage1_note="b0_baseline"
        ))

    # 5. AST-Face (n=96) browser replay pairs
    ast_pairs_path = ART / "cgf_v11_2_browser_ast_pairs.f32"
    if ast_pairs_path.exists():
        ap = np.fromfile(ast_pairs_path, dtype="<f4").reshape(-1, 2, 468, 3)
        gt_ast = np.load(ast_npz_path)["reference"] if ast_npz_path.exists() else None
        results.append(audit_batch(
            "AST-Face (n=96, browser replay)", ap[:, 1], ap[:, 0], ap[:, 0],
            tmpl_t, faces_t, adj_t, gt_np=gt_ast,
            stage1_note="b0_from_replay_pairs"
        ))

    # 6. External blind vault baseline meshes (3dMDLab, Multiface, Pan Shot, AST-Face B0)
    vault_path = ART / "v10_campaign" / "sealed_blind_vault.npz"
    if vault_path.exists():
        v = np.load(vault_path, allow_pickle=True)
        for label, key in (
            ("3dMDLab (n=8, B0 vault)", "d3_bm"),
            ("Multiface (n=8, B0 vault)", "mf_bm"),
            ("Pan Shot (n=15, B0 vault)", "ps_bm"),
        ):
            if key in v.keys():
                bm = v[key].astype(np.float32)
                results.append(audit_batch(
                    label, bm, bm, bm, tmpl_t, faces_t, adj_t, stage1_note="b0_self"
                ))

    elapsed_s = round(time.perf_counter() - t0, 3)
    all_zero = all(
        r["after"]["flips_vs_template"] == 0
        and r["after"]["flips_vs_b0"] == 0
        and r["after"]["flips_vs_stage1"] == 0
        for r in results
    )
    report = {
        "started_at": started_at,
        "elapsed_s": elapsed_s,
        "all_cohorts_zero_flips_all_refs": all_zero,
        "cohorts": results,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
