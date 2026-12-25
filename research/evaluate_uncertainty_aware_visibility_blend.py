"""Test an uncertainty-aware version of the detector-only regional blend.

The existing visibility selector minimizes an ExtraTrees point prediction. This
experiment adds a train-fold-only risk penalty (mean + k * ensemble standard
deviation) so a candidate is selected only when its predicted utility is both
low and sufficiently certain.  k is selected from RealDenseFace training OOF
rows, then frozen for the locked validation and external Multiface cohorts.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from evaluate_regional_visibility_mesh_blend import blend, load_candidates, scores, summary
from evaluate_visibility_utility_predictability import candidate_features, load_split, model
from evaluate_detector_regional_blend_multiface import load_external
from score_regional_counterfactual_utility import REGIONS
from train_counterfactual_view_selector import mesh_ratio

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
REGIONS_TO_REFINE = ("nose", "mouth", "jaw")
SEED = 20261224
RADIUS = 0.5
STRENGTH = 1.0


def oof_risk(x, y, groups, k):
    """Grouped OOF ExtraTrees risk scores and candidate IDs."""
    from sklearn.model_selection import GroupKFold
    pred = np.full(len(y), np.nan)
    spread = np.full(len(y), np.nan)
    for train, test in GroupKFold(n_splits=5).split(x, y, groups):
        m = model()
        m.fit(x[train], y[train])
        members = np.asarray([e.predict(x[test]) for e in m.estimators_])
        pred[test] = members.mean(axis=0)
        spread[test] = members.std(axis=0)
    return pred + k * spread, pred, spread


def full_risk(m, x, k):
    members = np.asarray([e.predict(x) for e in m.estimators_])
    return members.mean(axis=0) + k * members.std(axis=0)


def picks_from_risk(risk, groups, ids):
    out = {}
    for sid in sorted(set(groups)):
        ix = np.flatnonzero(groups == sid)
        out[int(sid)] = ids[ix[int(np.argmin(risk[ix]))]]
    return out


def load_feature_rows(split, pose_mode="detector"):
    x, y, groups, ids = load_split(split, pose_mode)
    return x, y, groups, ids


def external_predictions(models, path):
    rows = load_external(path)
    out = []
    for item in rows:
        selected = {}
        for region in REGIONS_TO_REFINE:
            ids = list(item["candidates"])
            features = np.asarray([
                candidate_features(item["views_by_id"][cid], item["landmarks"], {},
                                   item["subject"], "detector")[region]
                for cid in ids
            ])
            selected[region] = ids[int(np.argmin(full_risk(models[region], features, K)))]
        base = item["candidates"]["baseline"]
        candidate = blend(base, {r: item["candidates"][selected[r]] for r in REGIONS_TO_REFINE},
                          RADIUS, STRENGTH)
        target = item["targetRatio"]
        be = abs((mesh_ratio(base) / target) - 1) * 100
        ce = abs((mesh_ratio(candidate) / target) - 1) * 100
        out.append({"subject": item["subject"], "baselineErrorPercent": float(be),
                    "candidateErrorPercent": float(ce), "gainPp": float(be-ce),
                    "selected": selected})
    return out


def main():
    global K
    tx, ty, tg, ti = load_feature_rows("train")
    vx, vy, vg, vi = load_feature_rows("validation")
    train_subjects = load_candidates("train")
    val_subjects = load_candidates("validation")
    reports = []
    for k in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        train_picks = {}
        for region in REGIONS_TO_REFINE:
            risk, _, _ = oof_risk(tx[region], ty[region], tg, k)
            train_picks[region] = picks_from_risk(risk, tg, ti)
        s = summary(scores(train_subjects, train_picks, RADIUS, STRENGTH))
        s.update({"k": k, "balancedScore": float(.5 * s["candidateWholeMm"] / s["baselineWholeMm"] +
                                                     .5 * s["candidateRatioMapePercent"] / s["baselineRatioMapePercent"])})
        reports.append(s)
    selected = min(reports, key=lambda x: (x["balancedScore"], x["k"]))
    K = selected["k"]
    models = {}
    val_picks = {}
    for region in REGIONS_TO_REFINE:
        m = model(); m.fit(tx[region], ty[region]); models[region] = m
        val_picks[region] = picks_from_risk(full_risk(m, vx[region], K), vg, vi)
    validation_rows = scores(val_subjects, val_picks, RADIUS, STRENGTH)
    out = {"method": "uncertainty-aware detector-only visibility utility regional mesh blend",
           "protocol": "k selected using only RealDenseFace grouped OOF training predictions; frozen for validation and external transfer",
           "selectedK": K, "frozenRadiusIod": RADIUS, "frozenStrength": STRENGTH,
           "trainingSweep": reports, "validation": {**summary(validation_rows), "rows": validation_rows},
           "external": {}}
    for cohort in ("multiface-holdout", "multiface-expansion", "multiface-fresh-v1", "multiface-fresh-v2"):
        rows = external_predictions(models, DATA / cohort)
        if rows:
            b = np.asarray([r["baselineErrorPercent"] for r in rows]); c = np.asarray([r["candidateErrorPercent"] for r in rows])
            out["external"][cohort] = {"subjects": len(rows), "baselineRatioMapePercent": float(b.mean()),
                "candidateRatioMapePercent": float(c.mean()), "gainPp": float((b-c).mean()),
                "improvedSubjects": int(np.sum(c < b)), "rows": rows}
    path = DATA / "realdenseface-uncertainty-aware-visibility-blend.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"selected": selected, "validation": out["validation"], "external": out["external"]}, indent=2)); print(path)


if __name__ == "__main__":
    main()
