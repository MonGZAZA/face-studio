"""Track 2 — Curved Cubic Bezier PN-Triangles Surface Tessellation (Vlachos et al.).

Evaluates zero-parameter Curved Cubic Bezier PN-Triangles on B0 OOF predictions (RDF-232)
using strict 5-fold subject-disjoint GroupKFold fitting, comparing:
  - direct vertex refRatio MAPE
  - flat baryRef MAPE
  - raw PN-curved ratio MAPE (no scalar bias)
  - calibrated PN-curved ratio MAPE (train-fold scalar median bias)
All at 0.000 mm 468-vertex surface cost!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from cgf_net import (
    BarycentricAnthropometricReadout,
    PnCurvedAnthropometricReadout,
    compute_vertex_normals_batch_np,
    pn_triangle_eval_batch,
    build_pn_uvw_grid,
)
from run_cgf_phase1_stage1_ablation import CACHE_PATH, mesh_ratio
from sklearn.model_selection import GroupKFold

def make_group_folds(subjects, n_splits=5, seed=20261226):
    uniq = np.unique(subjects)
    perm = np.random.default_rng(seed).permutation(uniq)
    remap = {int(s): i for i, s in enumerate(perm)}
    groups = np.array([remap[int(s)] for s in subjects])
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(subjects)), groups=groups))

OUT_DIR = ROOT / "artifacts" / "v9_campaign"
OUT_JSON = OUT_DIR / "track2_pn_triangles.json"


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(CACHE_PATH, allow_pickle=False)
    template = d["template"].astype(np.float64)
    faces = d["triangles"].astype(np.int64)
    sids = d["tr_b_subject"].astype(np.int64)
    refs = d["tr_b_ref_ratio"].astype(np.float64)
    tgts = d["tr_b_target"].astype(np.float64)

    b0_doc = json.loads((ROOT / "artifacts" / "paper_studies" / "b0_oof_predictions.json").read_text(encoding="utf-8"))
    b0_map = {int(r["subject"]): np.asarray(r["depth4Positions"], dtype=np.float64).reshape(468, 3) for r in b0_doc["rows"]}
    meshes = np.stack([b0_map[int(s)] for s in sids])

    direct_ape = np.abs(np.array([mesh_ratio(m) for m in meshes]) / refs - 1.0) * 100.0
    mapped_r = np.array([mesh_ratio(t) for t in tgts])
    mapped_ape = np.abs(np.array([mesh_ratio(m) for m in meshes]) / mapped_r - 1.0) * 100.0

    bary_ape = np.zeros(len(sids), dtype=np.float64)
    pn_raw_ape = np.zeros(len(sids), dtype=np.float64)
    pn_cal_ape = np.zeros(len(sids), dtype=np.float64)
    pn_raw_signed = np.zeros(len(sids), dtype=np.float64)
    direct_signed = (np.array([mesh_ratio(m) for m in meshes]) / refs - 1.0) * 100.0

    folds = make_group_folds(sids, 5, 20261226)
    for fi, (tr_i, te_i) in enumerate(folds):
        ro_b = BarycentricAnthropometricReadout().fit(meshes[tr_i], refs[tr_i], template, faces)
        bary_ape[te_i] = np.abs(ro_b.predict_ratios(meshes[te_i]) / refs[te_i] - 1.0) * 100.0

        ro_pn = PnCurvedAnthropometricReadout(steps=4).fit(meshes[tr_i], refs[tr_i], faces)
        r_raw, r_cal = ro_pn.predict_ratios(meshes[te_i], faces, use_bias=True)
        pn_raw_ape[te_i] = np.abs(r_raw / refs[te_i] - 1.0) * 100.0
        pn_cal_ape[te_i] = np.abs(r_cal / refs[te_i] - 1.0) * 100.0
        pn_raw_signed[te_i] = (r_raw / refs[te_i] - 1.0) * 100.0

    # Measure mean outward normal bulge of PN-triangle surface relative to flat triangle
    nrms = compute_vertex_normals_batch_np(meshes[:16], faces)
    uvw = np.array([[1/3, 1/3, 1/3]], dtype=np.float64)
    p0, p1, p2 = meshes[:16][:, faces[:, 0]], meshes[:16][:, faces[:, 1]], meshes[:16][:, faces[:, 2]]
    n0, n1, n2 = nrms[:, faces[:, 0]], nrms[:, faces[:, 1]], nrms[:, faces[:, 2]]
    pn_mid = pn_triangle_eval_batch(p0, p1, p2, n0, n1, n2, uvw)[:, :, 0, :]
    flat_mid = (p0 + p1 + p2) / 3.0
    bulge_mm = float(np.mean(np.linalg.norm(pn_mid - flat_mid, axis=-1)) * 10.0)

    payload = {
        "track": "Track 2 — Curved Cubic Bezier PN-Triangles Surface Tessellation",
        "elapsedSec": round(time.time() - t0, 2),
        "nSubjects": int(len(sids)),
        "b0DirectScanRefRatioMape": float(direct_ape.mean()),
        "b0Mapped468TgtRatioMape": float(mapped_ape.mean()),
        "b0DirectSignedRelErrPct": float(direct_signed.mean()),
        "b0FlatBaryRefMape": float(bary_ape.mean()),
        "b0PnCurvedRawMape": float(pn_raw_ape.mean()),
        "b0PnCurvedRawSignedRelErrPct": float(pn_raw_signed.mean()),
        "b0PnCurvedCalibratedMape": float(pn_cal_ape.mean()),
        "secantGapClosedRawPp": float(direct_ape.mean() - pn_raw_ape.mean()),
        "secantGapClosedCalPp": float(direct_ape.mean() - pn_cal_ape.mean()),
        "pnMeanSurfaceBulgeMm": bulge_mm,
        "meshSurfaceCostMm": 0.0,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
