"""Directly predict five-photo ratio error for counterfactual selection.

This is a metric-aligned control: unlike the regional utility selector, the
training label is the candidate's absolute ratio error.  At inference it uses
only detector features and the candidate's own reconstructed ratio.  Models
and candidate choices are subject-disjoint; external cohorts are never used
for selection.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold
from evaluate_visibility_utility_predictability import candidate_features, load_split, model
from evaluate_regional_visibility_mesh_blend import load_candidates, blend
from evaluate_detector_regional_blend_multiface import load_external
from score_regional_counterfactual_utility import REGIONS
from train_counterfactual_view_selector import mesh_ratio

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SEED = 20261224


def feature_matrix(split):
    xs, _, groups, ids = load_split(split, "detector")
    subjects = load_candidates(split)
    ratio = []
    target_ratio = {sid: mesh_ratio(v["target"]) for sid, v in subjects.items()}
    for sid, cid in zip(groups.tolist(), ids):
        ratio.append(mesh_ratio(subjects[int(sid)]["candidates"][cid]))
    x = np.concatenate([xs[r] for r in REGIONS], axis=1)
    return np.column_stack([x, np.asarray(ratio)]), groups, ids, subjects, target_ratio


def target_errors(groups, ids, subjects, target_ratio):
    return np.asarray([abs(np.log(mesh_ratio(subjects[int(sid)]["candidates"][cid]) / target_ratio[int(sid)])) * 100
                       for sid, cid in zip(groups.tolist(), ids)], float)


def fit_oof(x, y, groups):
    pred = np.full(len(y), np.nan)
    for train, test in GroupKFold(n_splits=5).split(x, y, groups):
        m = model(); m.fit(x[train], y[train]); pred[test] = m.predict(x[test])
    return pred


def select(pred, groups, ids):
    out = {}
    for sid in sorted(set(groups)):
        ix = np.flatnonzero(groups == sid)
        out[int(sid)] = ids[ix[int(np.argmin(pred[ix]))]]
    return out


def score_global(subjects, picks, target_ratio):
    rows = []
    for sid, item in subjects.items():
        base = item["candidates"]["baseline"]; cand = item["candidates"][picks[sid]]
        truth = target_ratio[sid]; be = abs(mesh_ratio(base)/truth-1)*100; ce = abs(mesh_ratio(cand)/truth-1)*100
        rows.append({"subject": sid, "baselineErrorPercent": float(be), "candidateErrorPercent": float(ce), "gainPp": float(be-ce), "selected": picks[sid]})
    return rows


def summarize(rows):
    b=np.asarray([r["baselineErrorPercent"] for r in rows]); c=np.asarray([r["candidateErrorPercent"] for r in rows])
    return {"subjects":len(rows),"baselineRatioMapePercent":float(b.mean()),"candidateRatioMapePercent":float(c.mean()),"gainPp":float((b-c).mean()),"improvedSubjects":int(np.sum(c<b)),"rows":rows}


def main():
    tx,tg,ti,train_sub,train_targets = None,None,None,None,None
    xtr, groups, ids, train_sub, train_targets = feature_matrix("train")
    xval, vgroups, vids, val_sub, val_targets = feature_matrix("validation")
    ytr = target_errors(groups, ids, train_sub, train_targets)
    oof = fit_oof(xtr, ytr, groups)
    train_pick = select(oof, groups, ids)
    m = model(); m.fit(xtr, ytr); val_pick = select(m.predict(xval), vgroups, vids)
    report = {"method":"direct ratio-error counterfactual selector", "protocol":"five-fold grouped OOF ratio-error prediction; candidate ratio included as an inference feature; no external labels used", "featureDimension":int(xtr.shape[1]), "trainingSubjects":int(len(set(groups))), "validationSubjects":int(len(set(vgroups))), "trainingOof":summarize(score_global(train_sub, train_pick, train_targets)), "validation":summarize(score_global(val_sub, val_pick, val_targets)), "external":{}}
    for cohort in ("multiface-holdout","multiface-expansion","multiface-fresh-v1","multiface-fresh-v2"):
        ext=load_external(DATA/cohort); rows=[]
        for item in ext:
            ids2=list(item["candidates"]); feats=[]
            for cid in ids2:
                feat=np.concatenate([candidate_features(item["views_by_id"][cid],item["landmarks"],{},item["subject"],"detector")[r] for r in REGIONS])
                feats.append(np.r_[feat, mesh_ratio(item["candidates"][cid])])
            pred=m.predict(np.asarray(feats)); pick=ids2[int(np.argmin(pred))]; base=item["candidates"]["baseline"]; cand=item["candidates"][pick]; truth=item["targetRatio"]; be=abs(mesh_ratio(base)/truth-1)*100; ce=abs(mesh_ratio(cand)/truth-1)*100; rows.append({"subject":item["subject"],"baselineErrorPercent":be,"candidateErrorPercent":ce,"gainPp":be-ce,"selected":pick})
        if rows: report["external"][cohort]=summarize(rows)
    out=DATA/"realdenseface-ratio-aware-counterfactual-selector.json"; out.write_text(json.dumps(report,indent=2)+"\n"); print(json.dumps(report,indent=2)); print(out)


if __name__ == "__main__": main()
