"""Evaluate a target-free domain-shift gate for the regional visibility blend.

The regional utility selector is kept fixed.  A global gate compares the
selected candidate's detector-feature distribution with the RealDenseFace
training cloud.  The threshold is chosen on training subjects only, using OOF
utility selections, and is frozen for validation/external transfer.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler

from evaluate_regional_visibility_mesh_blend import blend, load_candidates, scores, summary
from evaluate_visibility_utility_predictability import candidate_features, load_split, model
from evaluate_detector_regional_blend_multiface import load_external
from score_regional_counterfactual_utility import REGIONS
from train_counterfactual_view_selector import mesh_ratio

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
REGION_ORDER = ("nose", "mouth", "jaw")
RADIUS, STRENGTH = .5, 1.0


def oof_picks(x, y, groups, ids):
    from sklearn.model_selection import GroupKFold
    pred = np.full(len(y), np.nan)
    for train, test in GroupKFold(n_splits=5).split(x, y, groups):
        m = model(); m.fit(x[train], y[train]); pred[test] = m.predict(x[test])
    out = {}
    for sid in sorted(set(groups)):
        ix = np.flatnonzero(groups == sid); out[int(sid)] = ids[ix[int(np.argmin(pred[ix]))]]
    return out


def full_picks(m, x, groups, ids):
    pred = m.predict(x); out = {}
    for sid in sorted(set(groups)):
        ix = np.flatnonzero(groups == sid); out[int(sid)] = ids[ix[int(np.argmin(pred[ix]))]]
    return out


def concat_features(xs):
    return np.concatenate([xs[r] for r in REGION_ORDER], axis=1)


def distance(scaler, x):
    z = scaler.transform(x)
    return np.sqrt(np.mean(z*z, axis=1))


def subject_distance(ids, groups, selected, feature_rows, baseline_id="baseline"):
    out = {}
    for sid in sorted(set(groups)):
        ix = np.flatnonzero(groups == sid)
        selected_ids = [selected[r][int(sid)] for r in REGION_ORDER]
        vals = []
        for region, cid in zip(REGION_ORDER, selected_ids):
            pos = next(i for i in ix if ids[i] == cid)
            vals.append(feature_rows[region][pos])
        out[int(sid)] = np.concatenate(vals)
    return out


def gate_picks(subjects, picks, distances, threshold):
    out = {}
    for sid, item in subjects.items():
        out[sid] = picks[sid] if distances[sid] <= threshold else "baseline"
    return out


def blend_with_global_gate(subjects, picks, distances, threshold):
    rows = []
    for sid, item in subjects.items():
        base = item["candidates"]["baseline"]
        chosen = {r: item["candidates"][picks[r][sid]] for r in REGION_ORDER}
        candidate = base if distances[sid] > threshold else blend(base, chosen, RADIUS, STRENGTH)
        target = item["target"]
        rows.append({"subject": sid, "baselineRatio": mesh_ratio(base), "candidateRatio": mesh_ratio(candidate),
                     "targetRatio": mesh_ratio(target),
                     "baselineWholeMm": float(np.sqrt(np.mean(np.sum((base-target)**2, axis=1))) * 10),
                     "candidateWholeMm": float(np.sqrt(np.mean(np.sum((candidate-target)**2, axis=1))) * 10),
                     "baselineRegions": {r: float(np.sqrt(np.mean(np.sum((base[np.asarray(REGIONS[r],int)]-target[np.asarray(REGIONS[r],int)])**2,axis=1))) * 10) for r in REGIONS},
                     "candidateRegions": {r: float(np.sqrt(np.mean(np.sum((candidate[np.asarray(REGIONS[r],int)]-target[np.asarray(REGIONS[r],int)])**2,axis=1))) * 10) for r in REGIONS}})
    return rows


def main():
    tx, ty, tg, ti = load_split("train", "detector")
    vx, vy, vg, vi = load_split("validation", "detector")
    train_sub, val_sub = load_candidates("train"), load_candidates("validation")
    train_picks = {r: oof_picks(tx[r], ty[r], tg, ti) for r in REGION_ORDER}
    models = {r: (lambda m: (m.fit(tx[r], ty[r]), m)[1])(model()) for r in REGION_ORDER}
    val_picks = {r: full_picks(models[r], vx[r], vg, vi) for r in REGION_ORDER}
    scaler = StandardScaler().fit(concat_features(tx))
    train_dist = {sid: float(distance(scaler, np.asarray([np.concatenate([tx[r][next(i for i in np.flatnonzero(tg == sid) if ti[i] == train_picks[r][sid])] for r in REGION_ORDER])]))[0]) for sid in sorted(set(tg))}
    val_dist = {sid: float(distance(scaler, np.asarray([np.concatenate([vx[r][next(i for i in np.flatnonzero(vg == sid) if vi[i] == val_picks[r][sid])] for r in REGION_ORDER])]))[0]) for sid in sorted(set(vg))}
    quantiles = np.unique(np.quantile(list(train_dist.values()), [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0]))
    train_scores = []
    for threshold in quantiles:
        rows = blend_with_global_gate(train_sub, train_picks, train_dist, float(threshold))
        s = summary(rows); s["threshold"] = float(threshold); s["balancedScore"] = float(.5*s["candidateWholeMm"]/s["baselineWholeMm"] + .5*s["candidateRatioMapePercent"]/s["baselineRatioMapePercent"]); train_scores.append(s)
    selected = min(train_scores, key=lambda x: (x["balancedScore"], x["threshold"]))
    threshold = selected["threshold"]
    val_rows = blend_with_global_gate(val_sub, val_picks, val_dist, threshold)
    out = {"method": "point utility regional blend with target-free feature-cloud OOD gate",
           "protocol": "utility selection and OOD threshold selected from RealDenseFace grouped OOF training rows only",
           "threshold": threshold, "trainingSweep": train_scores, "validation": {**summary(val_rows), "rows": val_rows}, "external": {}}
    for cohort in ("multiface-holdout", "multiface-expansion", "multiface-fresh-v1", "multiface-fresh-v2"):
        ext = load_external(DATA / cohort)
        if not ext: continue
        rows = []
        for item in ext:
            picks = {}
            for r in REGION_ORDER:
                ids = list(item["candidates"]); feat = np.asarray([candidate_features(item["views_by_id"][cid], item["landmarks"], {}, item["subject"], "detector")[r] for cid in ids]); picks[r] = ids[int(np.argmin(models[r].predict(feat)))]
            vec = np.concatenate([candidate_features(item["views_by_id"][picks[r]], item["landmarks"], {}, item["subject"], "detector")[r] for r in REGION_ORDER])
            d = float(distance(scaler, np.asarray([vec]))[0]); base = item["candidates"]["baseline"]; cand = base if d > threshold else blend(base, {r:item["candidates"][picks[r]] for r in REGION_ORDER}, RADIUS, STRENGTH); target=item["targetRatio"]; be=abs(mesh_ratio(base)/target-1)*100; ce=abs(mesh_ratio(cand)/target-1)*100; rows.append({"subject":item["subject"],"distance":d,"baselineErrorPercent":be,"candidateErrorPercent":ce,"gainPp":be-ce,"gated":d>threshold})
        b=np.asarray([r["baselineErrorPercent"] for r in rows]); c=np.asarray([r["candidateErrorPercent"] for r in rows]); out["external"][cohort]={"subjects":len(rows),"baselineRatioMapePercent":float(b.mean()),"candidateRatioMapePercent":float(c.mean()),"gainPp":float((b-c).mean()),"gatedSubjects":int(sum(r["gated"] for r in rows)),"rows":rows}
    path=DATA/"realdenseface-ood-gated-visibility-blend.json"; path.write_text(json.dumps(out,indent=2)+"\n"); print(json.dumps({"selected":selected,"validation":out["validation"],"external":out["external"]},indent=2)); print(path)


if __name__ == "__main__": main()
