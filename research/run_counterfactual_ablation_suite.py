"""Run the reproducible first-stage E1-E7/E9 counterfactual ablation suite.

This is deliberately a lightweight tabular utility predictor, not the final
graph-refinement network.  It uses the frozen Face Studio candidate meshes and
landmarks already produced by the strict five-photo protocol.  No validation
scan target enters a feature or a model fit.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from train_counterfactual_view_selector import (
    ANCHORS, DATA, TARGETS, TRAIN, TRAIN_LM, VALID, VALID_LM,
    build_rows, feature_vector, mesh_ratio,
)


def load_rows(doc_path: Path, target_map: dict, landmark_map: dict):
    doc = json.loads(doc_path.read_text(encoding="utf-8"))
    x, yr, yg, groups, ids, rows = build_rows(doc, target_map, landmark_map)
    # Keep a parallel record of each candidate's target-free residual and views.
    records = []
    split = "train" if "train" in doc["datasets"] else "validation"
    for subject in doc["datasets"][split]["rows"]:
        for candidate in subject["predictions"]:
            records.append((int(subject["subject"]), candidate["id"],
                            candidate["views"], float(candidate.get("meanResidualCm", 0.0))))
    assert len(records) == len(x), (len(records), len(x))
    return x, yr, yg, groups, ids, records


def select(pred, groups):
    out = {}
    for sid in sorted(set(groups)):
        idx = np.flatnonzero(groups == sid)
        out[sid] = int(idx[np.argmin(pred[idx])])
    return out


def baseline_indices(groups, ids):
    return {sid: next(i for i, (g, cid) in enumerate(zip(groups, ids))
            if g == sid and cid == "baseline") for sid in set(groups)}


def summarize(chosen, base, yr, yg, groups):
    rv = np.asarray([yr[i] for i in chosen.values()]); rb = np.asarray([yr[i] for i in base.values()])
    gv = np.asarray([yg[i] for i in chosen.values()]); gb = np.asarray([yg[i] for i in base.values()])
    return {
        "ratioApePercent": float(rv.mean()),
        "geometryRmseMm": float(gv.mean()),
        "ratioBaselineApePercent": float(rb.mean()),
        "geometryBaselineRmseMm": float(gb.mean()),
        "ratioGainPp": float(rb.mean() - rv.mean()),
        "geometryGainMm": float(gb.mean() - gv.mean()),
        "ratioSubjectsImproved": int(np.sum(rv < rb)),
        "geometrySubjectsImproved": int(np.sum(gv < gb)),
        "subjects": int(len(chosen)),
    }


def fit_select(train_x, train_y, eval_x, eval_groups, seed=20261218):
    model = ExtraTreesRegressor(n_estimators=350, min_samples_leaf=8,
                                max_features=0.8, random_state=seed, n_jobs=-1)
    model.fit(train_x, train_y)
    return select(model.predict(eval_x), eval_groups)


def main():
    targets = json.loads(TARGETS.read_text(encoding="utf-8"))
    train_targets = {str(r["subject"]): r for r in targets["datasets"]["train"]["rows"]}
    valid_targets = {str(r["subject"]): r for r in targets["datasets"]["validation"]["rows"]}
    train_lm = {(int(r["subject"]), int(r["view"])): r for r in
                json.loads(TRAIN_LM.read_text(encoding="utf-8"))["rows"] if r["detected"]}
    valid_lm = {(int(r["subject"]), int(r["view"])): r for r in
                json.loads(VALID_LM.read_text(encoding="utf-8"))["rows"] if r["detected"]}
    tx, tyr, tyg, tg, tids, trec = load_rows(TRAIN, train_targets, train_lm)
    vx, vyr, vyg, vg, vids, vrec = load_rows(VALID, valid_targets, valid_lm)
    vb = baseline_indices(vg, vids)

    # The feature layout is stable: first 15 are mesh summary; the next 48 are
    # landmark aggregate statistics; final feature is the target-free residual.
    variants = {
        "E3_geometry_attention_control": (slice(0, 15), slice(0, 15)),
        "E3_landmark_attention_control": (slice(15, -1), slice(15, -1)),
        "E5_whole_face_utility": (slice(None), slice(None)),
    }
    results = {
        "protocol": "Strict five-photo candidates; target-free features; train-fit locked before validation",
        "candidateCounts": {"train": len(tx), "validation": len(vx)},
        "methods": {},
    }
    # B0 / E1: fixed baseline and uniform expected choice.
    base = vb
    results["methods"]["B0_fixed_face_studio"] = summarize(base, base, vyr, vyg, vg)
    rng = np.random.default_rng(20261218)
    uniform_ratio = []; uniform_geom = []
    for sid in sorted(set(vg)):
        ii = np.flatnonzero(vg == sid); uniform_ratio.append(float(np.mean(vyr[ii]))); uniform_geom.append(float(np.mean(vyg[ii])))
    results["methods"]["E1_uniform_candidate_expectation"] = {
        "ratioApePercent": float(np.mean(uniform_ratio)), "geometryRmseMm": float(np.mean(uniform_geom)),
        "ratioBaselineApePercent": results["methods"]["B0_fixed_face_studio"]["ratioApePercent"],
        "geometryBaselineRmseMm": results["methods"]["B0_fixed_face_studio"]["geometryRmseMm"],
        "ratioGainPp": float(results["methods"]["B0_fixed_face_studio"]["ratioApePercent"] - np.mean(uniform_ratio)),
        "geometryGainMm": float(results["methods"]["B0_fixed_face_studio"]["geometryRmseMm"] - np.mean(uniform_geom)),
        "subjects": len(vb),
    }
    # E2: target-free residual and E4: view/pose-only candidate controls.
    for name, key in [("E2_residual_only", 3), ("E4_view_pose_only", 2)]:
        chosen = {}
        for sid in sorted(set(vg)):
            ii = np.flatnonzero(vg == sid)
            if key == 3:
                chosen[sid] = int(ii[np.argmin([vrec[i][3] for i in ii])])
            else:
                # Rig-independent summary of the candidate's angular spread;
                # this is a control, not a learned method.
                chosen[sid] = int(ii[np.argmax([np.std(vrec[i][2]) for i in ii])])
        results["methods"][name] = summarize(chosen, base, vyr, vyg, vg)

    for name, (tr_slice, ev_slice) in variants.items():
        for objective, ytr, yv in [("ratio", tyr, vyr), ("geometry", tyg, vyg)]:
            chosen = fit_select(tx[:, tr_slice], ytr, vx[:, ev_slice], vg)
            # Preserve both metric summaries; the objective-specific selections
            # are stored separately to avoid pretending one head optimizes both.
            results["methods"][f"{name}_{objective}"] = summarize(chosen, base, vyr, vyg, vg)

    # E9: shuffled-label negative control, repeated with fixed seeds.
    shuffled = []
    for seed in (20261218, 20261219, 20261220, 20261221, 20261222):
        perm = np.random.default_rng(seed).permutation(len(tyr))
        chosen = fit_select(tx, tyr[perm], vx, vg, seed=seed)
        shuffled.append(summarize(chosen, base, vyr, vyg, vg))
    results["methods"]["E9_shuffled_utility_labels"] = {
        "runs": shuffled,
        "ratioApePercent": float(np.mean([r["ratioApePercent"] for r in shuffled])),
        "geometryRmseMm": float(np.mean([r["geometryRmseMm"] for r in shuffled])),
        "ratioGainPp": float(results["methods"]["B0_fixed_face_studio"]["ratioApePercent"] - np.mean([r["ratioApePercent"] for r in shuffled])),
        "geometryGainMm": float(results["methods"]["B0_fixed_face_studio"]["geometryRmseMm"] - np.mean([r["geometryRmseMm"] for r in shuffled])),
    }
    regional_path = DATA / "realdenseface-regional-counterfactual-selector-results.json"
    if regional_path.exists():
        regional = json.loads(regional_path.read_text(encoding="utf-8"))
        results["methods"]["E6_regional_utility_prediction"] = {
            "regions": {r: {k: regional["regions"][r][k] for k in
                              ("selectedMeanMm", "baselineMeanMm", "gainMm", "subjectsImproved")}
                        for r in regional["regions"]},
            "relativeUtility": {r: {k: regional["relativeUtility"][r][k] for k in
                                      ("selectedMeanMm", "baselineMeanMm", "gainMm", "subjectsImproved")}
                              for r in regional.get("relativeUtility", {})},
        }
    out = DATA / "realdenseface-counterfactual-ablation-suite.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2)); print(out)


if __name__ == "__main__":
    main()
