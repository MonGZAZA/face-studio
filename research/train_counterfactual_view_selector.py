"""Train a target-free candidate selector on the RealDenseFace train fold.

The selector sees only detector landmarks and the candidate Face Studio mesh.
Registered targets are used to create labels on the train fold and to score the
locked validation run; they are never features.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TRAIN = DATA / "realdenseface-train-alternative-five.json"
VALID = DATA / "realdenseface-validation-alternative-five.json"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
TRAIN_LM = DATA / "realdenseface-train-alt-face-studio-landmarks.json"
VALID_LM = DATA / "realdenseface-validation-24-face-studio-landmarks.json"
ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)


def mesh_ratio(vertices: np.ndarray) -> float:
    return float(np.linalg.norm(vertices[ANCHORS[0]] - vertices[ANCHORS[1]]) /
                 np.linalg.norm(vertices[ANCHORS[2]] - vertices[ANCHORS[3]]))


def feature_vector(vertices: np.ndarray, views: list[int], landmark_map: dict[tuple[int, int], dict], subject: int,
                   mean_residual_cm: float | None = None) -> np.ndarray:
    """Features available before reading any scan target."""
    xyz = vertices
    anchor = xyz[ANCHORS]
    feature = [mesh_ratio(xyz),
               float(np.linalg.norm(anchor[0] - anchor[1])),
               float(np.linalg.norm(anchor[2] - anchor[3]))]
    for axis in range(3):
        feature += [float(xyz[:, axis].mean()), float(xyz[:, axis].std()),
                    float(xyz[:, axis].min()), float(xyz[:, axis].max())]
    per_view = []
    for view in views:
        row = landmark_map[(int(subject), int(view))]
        points = np.asarray(row["landmarks"], dtype=float)[:468]
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        per_view.append([x.min(), x.max(), y.min(), y.max(), x.ptp(), y.ptp(),
                         float(x.mean()), float(y.mean()), float(z.mean()), float(z.std()),
                         float(np.percentile(z, 10)), float(np.percentile(z, 90))])
    pv = np.asarray(per_view, dtype=float)
    feature += pv.mean(axis=0).tolist() + pv.std(axis=0).tolist() + pv.min(axis=0).tolist() + pv.max(axis=0).tolist()
    feature.append(float(mean_residual_cm) if mean_residual_cm is not None else 0.0)
    return np.asarray(feature, dtype=float)


def build_rows(doc: dict, target_map: dict[str, dict], landmarks: dict[tuple[int, int], dict]):
    features, ratio_labels, geom_labels, groups, ids, rows = [], [], [], [], [], []
    for subject in doc["datasets"]["train"]["rows"] if "train" in doc["datasets"] else doc["datasets"]["validation"]["rows"]:
        sid = int(subject["subject"])
        target = target_map[str(subject["subject"])]
        target_vertices = np.asarray(target["targetPositionsCm"], dtype=float).reshape(-1, 3)
        for candidate in subject["predictions"]:
            vertices = np.asarray(candidate["positionsCm"], dtype=float).reshape(-1, 3)
            features.append(feature_vector(vertices, candidate["views"], landmarks, sid, candidate.get("meanResidualCm")))
            ratio_labels.append(abs(mesh_ratio(vertices) / float(subject["referenceRatio"]) - 1) * 100)
            geom_labels.append(np.sqrt(np.mean(np.sum((vertices - target_vertices) ** 2, axis=1))) * 10)
            groups.append(sid); ids.append(candidate["id"])
            rows.append((sid, candidate["id"]))
    return np.asarray(features), np.asarray(ratio_labels), np.asarray(geom_labels), np.asarray(groups), ids, rows


def fit_model(kind: str):
    if kind == "extra_trees":
        return ExtraTreesRegressor(n_estimators=350, min_samples_leaf=8, max_features=0.8,
                                   random_state=20261218, n_jobs=-1)
    return HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=20, l2_regularization=1.0,
                                         random_state=20261218)


def select_and_score(predicted: np.ndarray, labels: np.ndarray, groups: np.ndarray, ids: list[str]):
    chosen = {}
    for group in sorted(set(groups)):
        idx = np.flatnonzero(groups == group)
        pick = idx[int(np.argmin(predicted[idx]))]
        chosen[group] = pick
    return chosen


def evaluate_model(kind: str, x: np.ndarray, y_ratio: np.ndarray, y_geom: np.ndarray,
                   groups: np.ndarray, ids: list[str], subject_count: int):
    folds = GroupKFold(n_splits=5)
    oof_ratio = np.full(len(x), np.nan); oof_geom = np.full(len(x), np.nan)
    for train_idx, test_idx in folds.split(x, y_ratio, groups):
        mr, mg = fit_model(kind), fit_model(kind)
        mr.fit(x[train_idx], y_ratio[train_idx]); mg.fit(x[train_idx], y_geom[train_idx])
        oof_ratio[test_idx] = mr.predict(x[test_idx]); oof_geom[test_idx] = mg.predict(x[test_idx])
    selected_r = select_and_score(oof_ratio, y_ratio, groups, ids)
    selected_g = select_and_score(oof_geom, y_geom, groups, ids)
    baseline = {sid: next(i for i, (g, cid) in enumerate(zip(groups, ids)) if g == sid and cid == "baseline")
                for sid in set(groups)}
    return {
        "ratioModel": {
            "selectedMean": float(np.mean([y_ratio[i] for i in selected_r.values()])),
            "baselineMean": float(np.mean([y_ratio[i] for i in baseline.values()])),
            "selectedSubjectsImproved": int(sum(y_ratio[selected_r[sid]] < y_ratio[baseline[sid]] for sid in baseline)),
        },
        "geometryModel": {
            "selectedMean": float(np.mean([y_geom[i] for i in selected_g.values()])),
            "baselineMean": float(np.mean([y_geom[i] for i in baseline.values()])),
            "selectedSubjectsImproved": int(sum(y_geom[selected_g[sid]] < y_geom[baseline[sid]] for sid in baseline)),
        },
    }


def apply_model(kind: str, train_x, train_ratio, train_geom, train_groups, train_ids,
                eval_doc, eval_targets, eval_landmarks):
    eval_x, eval_ratio, eval_geom, eval_groups, eval_ids, eval_rows = build_rows(eval_doc, eval_targets, eval_landmarks)
    mr, mg = fit_model(kind), fit_model(kind)
    mr.fit(train_x, train_ratio); mg.fit(train_x, train_geom)
    p_ratio, p_geom = mr.predict(eval_x), mg.predict(eval_x)
    selected_ratio, selected_geom = select_and_score(p_ratio, eval_ratio, eval_groups, eval_ids), select_and_score(p_geom, eval_geom, eval_groups, eval_ids)
    baseline = {sid: next(i for i, (g, cid) in enumerate(zip(eval_groups, eval_ids)) if g == sid and cid == "baseline")
                for sid in set(eval_groups)}
    return {
        "ratio": summarize_selection(selected_ratio, baseline, eval_ratio, eval_groups, eval_ids),
        "geometry": summarize_selection(selected_geom, baseline, eval_geom, eval_groups, eval_ids),
        "selectedRatioRows": {str(sid): {"candidate": eval_ids[i], "error": float(eval_ratio[i])}
                              for sid, i in selected_ratio.items()},
        "selectedGeometryRows": {str(sid): {"candidate": eval_ids[i], "error": float(eval_geom[i])}
                                 for sid, i in selected_geom.items()},
    }


def summarize_selection(selected, baseline, labels, groups, ids):
    selected_values = np.asarray([labels[i] for i in selected.values()])
    base_values = np.asarray([labels[i] for i in baseline.values()])
    return {"selectedMean": float(selected_values.mean()), "baselineMean": float(base_values.mean()),
            "absoluteImprovement": float(base_values.mean() - selected_values.mean()),
            "relativeImprovementPercent": float(100 * (base_values.mean() - selected_values.mean()) / base_values.mean()),
            "subjectsImproved": int(np.sum(selected_values < base_values)),
            "selectedIds": {k: sum(i == k for i in [ids[j] for j in selected.values()])
                            for k in sorted({ids[j] for j in selected.values()})}}


def main() -> None:
    train_doc = json.loads(TRAIN.read_text(encoding="utf-8")); valid_doc = json.loads(VALID.read_text(encoding="utf-8"))
    target_doc = json.loads(TARGETS.read_text(encoding="utf-8"))
    train_targets = {str(r["subject"]): r for r in target_doc["datasets"]["train"]["rows"]}
    valid_targets = {str(r["subject"]): r for r in target_doc["datasets"]["validation"]["rows"]}
    train_lm = {(int(r["subject"]), int(r["view"])): r for r in json.loads(TRAIN_LM.read_text(encoding="utf-8"))["rows"] if r["detected"]}
    valid_lm = {(int(r["subject"]), int(r["view"])): r for r in json.loads(VALID_LM.read_text(encoding="utf-8"))["rows"] if r["detected"]}
    train_x, train_ratio, train_geom, train_groups, train_ids, _ = build_rows(train_doc, train_targets, train_lm)
    report = {"protocol": "Candidate features use only predicted mesh and detector landmarks; target labels are train-fold only. Grouped five-fold CV precedes a locked train-to-validation fit.",
              "trainSubjects": int(len(set(train_groups))), "trainCandidates": int(len(train_x)), "models": {}}
    for kind in ("extra_trees", "hist_gradient_boosting"):
        report["models"][kind] = {"groupedTrainCv": evaluate_model(kind, train_x, train_ratio, train_geom, train_groups, train_ids, len(set(train_groups))),
                                   "validation": apply_model(kind, train_x, train_ratio, train_geom, train_groups, train_ids,
                                                             valid_doc, valid_targets, valid_lm)}
    # Lock the model from training-fold grouped CV only. A model that looks
    # better on validation is retained as exploratory evidence, never selected.
    primary = min(report["models"], key=lambda kind: (
        report["models"][kind]["groupedTrainCv"]["ratioModel"]["selectedMean"],
        report["models"][kind]["groupedTrainCv"]["geometryModel"]["selectedMean"]))
    report["primaryModelLockedByTrainCv"] = primary
    output = DATA / "realdenseface-counterfactual-selector-results.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["models"], indent=2))
    print(output)


if __name__ == "__main__": main()
