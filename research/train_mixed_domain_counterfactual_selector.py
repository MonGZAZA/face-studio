"""Leave-one-Multiface-cohort-out mixed-domain counterfactual selector.

RealDenseFace train labels are always included. For each held-out Multiface
cohort, labels from that cohort are excluded from training; the other real
cohorts may be used. This prevents subject/cohort leakage while testing whether
real-photo supervision rescues cross-rig transfer.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from train_counterfactual_view_selector import feature_vector, mesh_ratio, build_rows
from train_domain_robust_counterfactual_selector import robust_feature

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
COHORTS = ("multiface-expansion", "multiface-holdout", "multiface-fresh-v1", "multiface-fresh-v2")

def model():
    return ExtraTreesRegressor(n_estimators=350, min_samples_leaf=8, max_features=.8,
                               random_state=20261218, n_jobs=-1)

def external_rows(dataset: str, kind: str):
    root = DATA / dataset
    doc = json.loads((root / "counterfactual-five.json").read_text())
    lm_rows = json.loads((root / "eight-view-landmarks.json").read_text())["rows"]
    lm = {(int(r["subject"]), int(r["view"])): r for r in lm_rows if r["detected"]}
    ref_path = root / "reference-ratios.json"
    if ref_path.exists():
        refs = {str(r["subject"]): r["reference"]["ratio"]
                for r in json.loads(ref_path.read_text())["rows"]}
    else:
        key = "multiface_heldout_cameras" if dataset == "multiface-holdout" else "multiface_expansion_cameras"
        refs = {str(k): v["reference"]["measurements"][2]
                for k, v in json.loads((DATA / "cross-dataset-ratios.json").read_text())[key].items()}
    xs, ys, groups, ids = [], [], [], []
    for subject in doc["rows"]:
        sid = int(subject["subject"])
        truth = float(refs[str(sid)])
        for candidate in subject["predictions"]:
            vertices = np.asarray(candidate["positionsCm"], dtype=float).reshape(-1, 3)
            fn = robust_feature if kind == "robust" else feature_vector
            xs.append(fn(vertices, candidate["views"], lm, sid, candidate.get("meanResidualCm")))
            ys.append(abs(mesh_ratio(vertices) / truth - 1) * 100)
            groups.append(sid); ids.append(candidate["id"])
    return np.asarray(xs), np.asarray(ys), np.asarray(groups), ids

def choose(pred, labels, groups, ids):
    picks = {}
    for sid in sorted(set(groups)):
        idx = np.flatnonzero(groups == sid)
        picks[sid] = idx[int(np.argmin(pred[idx]))]
    base = {sid: next(i for i, (g, cid) in enumerate(zip(groups, ids)) if g == sid and cid == "baseline")
            for sid in set(groups)}
    selected = np.asarray([labels[i] for i in picks.values()])
    baseline = np.asarray([labels[i] for i in base.values()])
    return {"subjects": len(picks), "baselineRatioApePercent": float(baseline.mean()),
            "selectedRatioApePercent": float(selected.mean()),
            "selectedAbsoluteImprovementPp": float(baseline.mean() - selected.mean()),
            "selectedRelativeImprovementPercent": float(100 * (baseline.mean() - selected.mean()) / baseline.mean()),
            "subjectsImproved": int(np.sum(selected < baseline)),
            "baselineErrors": {str(s): float(labels[i]) for s, i in base.items()},
            "selectedErrors": {str(s): float(labels[i]) for s, i in picks.items()},
            "selectedCandidates": {str(s): ids[i] for s, i in picks.items()}}

def main():
    train_doc = json.loads((DATA / "realdenseface-train-alternative-five.json").read_text())
    targets = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text())
    target_map = {str(r["subject"]): r for r in targets["datasets"]["train"]["rows"]}
    train_lm = {(int(r["subject"]), int(r["view"])): r for r in json.loads(
        (DATA / "realdenseface-train-alt-face-studio-landmarks.json").read_text())["rows"] if r["detected"]}
    reports = {}
    val_doc = json.loads((DATA / "realdenseface-validation-alternative-five.json").read_text())
    val_targets = {str(r["subject"]): r for r in targets["datasets"]["validation"]["rows"]}
    val_lm = {(int(r["subject"]), int(r["view"])): r for r in json.loads(
        (DATA / "realdenseface-validation-24-face-studio-landmarks.json").read_text())["rows"] if r["detected"]}
    for kind in ("raw", "robust"):
        ax, ay, _, ag, aid, _ = build_rows(train_doc, target_map, train_lm)
        ext = {c: external_rows(c, kind) for c in COHORTS}
        # Rebuild AST features with the same feature family as the external data.
        if kind == "robust":
            source = train_doc["datasets"]["train"]["rows"]
            ax, ay, ag, aid = [], [], [], []
            for subject in source:
                sid = int(subject["subject"]); ref = float(subject["referenceRatio"])
                for cand in subject["predictions"]:
                    v = np.asarray(cand["positionsCm"], float).reshape(-1, 3)
                    ax.append(robust_feature(v, cand["views"], train_lm, sid, cand.get("meanResidualCm")))
                    ay.append(abs(mesh_ratio(v) / ref - 1) * 100); ag.append(sid); aid.append(cand["id"])
            ax, ay, ag = np.asarray(ax), np.asarray(ay), np.asarray(ag)
        else:
            ax, ay, ag = np.asarray(ax), np.asarray(ay), np.asarray(ag)
        reports[kind] = {}
        for heldout in COHORTS:
            train_x = [ax]; train_y = [ay]; weights = [np.asarray([1 / np.sum(ag == s) for s in ag])]
            for other in COHORTS:
                if other == heldout: continue
                x, y, g, ids = ext[other]
                train_x.append(x); train_y.append(y); weights.append(np.asarray([1 / np.sum(g == s) for s in g]))
            xtr, ytr, wtr = np.concatenate(train_x), np.concatenate(train_y), np.concatenate(weights)
            fitted = model(); fitted.fit(xtr, ytr, sample_weight=wtr)
            xte, yte, gte, idte = ext[heldout]
            reports[kind][heldout] = choose(fitted.predict(xte), yte, gte, idte)
        # Train-fold-only reference point on the external cohorts, no real labels.
        fitted = model(); fitted.fit(ax, ay, sample_weight=weights[0])
        reports[kind]["ast_only"] = {c: choose(fitted.predict(ext[c][0]), ext[c][1], ext[c][2], ext[c][3]) for c in COHORTS}
        # A separate in-domain check after adding all external labels.
        if kind == "raw":
            vx, vy, _, vg, vid, _ = build_rows(val_doc, val_targets, val_lm)
        else:
            vx, vy, _, vg, vid = [], [], [], [], []
            for subject in val_doc["datasets"]["validation"]["rows"]:
                sid = int(subject["subject"]); ref = float(subject["referenceRatio"])
                for cand in subject["predictions"]:
                    v = np.asarray(cand["positionsCm"], float).reshape(-1, 3)
                    vx.append(robust_feature(v, cand["views"], val_lm, sid, cand.get("meanResidualCm")))
                    vy.append(abs(mesh_ratio(v) / ref - 1) * 100); vg.append(sid); vid.append(cand["id"])
            vx, vy, vg = np.asarray(vx), np.asarray(vy), np.asarray(vg)
        fitted = model(); fitted.fit(np.concatenate([ax] + [ext[c][0] for c in COHORTS]),
                                     np.concatenate([ay] + [ext[c][1] for c in COHORTS]),
                                     sample_weight=np.concatenate([weights[0]] + [np.asarray([1 / np.sum(ext[c][2] == s) for s in ext[c][2]]) for c in COHORTS]))
        reports[kind]["realdenseface_validation_after_mixed_training"] = choose(fitted.predict(vx), vy, vg, vid)
    out = DATA / "mixed-domain-counterfactual-selector-results.json"
    out.write_text(json.dumps({"protocol": "Leave-one-Multiface-cohort-out; held-out cohort labels excluded; subject-balanced ExtraTrees; AST train always included", "cohorts": COHORTS, "results": reports}, indent=2) + "\n")
    print(json.dumps(reports, indent=2)); print(out)

if __name__ == "__main__": main()
