"""Build a target-free regional mesh blend from visibility utility predictions.

Each region selects a five-photo candidate with the frozen visibility utility
model. The selected candidate displacements are blended into the baseline with
soft distance masks. Radius/strength are chosen from subject-disjoint OOF
training predictions, then frozen for the locked validation identities.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from evaluate_visibility_utility_predictability import load_split, model
from score_regional_counterfactual_utility import REGIONS, rmse
from train_counterfactual_view_selector import mesh_ratio

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SEED = 20261224
REGION_ORDER = ("nose", "mouth", "jaw")  # eyes are deliberately frozen to baseline
ANCHOR_IDS = np.asarray([129, 358, 133, 362], dtype=int)


def load_candidates(split: str):
    name = "train" if split == "train" else "validation"
    doc = json.loads((DATA / f"realdenseface-{name}-alternative-five.json").read_text())
    target_doc = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text())
    targets = {int(r["subject"]): np.asarray(r["targetPositionsCm"], float).reshape(468, 3)
               for r in target_doc["datasets"][name]["rows"]}
    subjects = {}
    for row in doc["datasets"][name]["rows"]:
        sid = int(row["subject"])
        subjects[sid] = {
            "target": targets[sid],
            "candidates": {c["id"]: np.asarray(c["positionsCm"], float).reshape(468, 3)
                           for c in row["predictions"]}
        }
    return subjects


def soft_masks(base: np.ndarray, radius: float, strength: float) -> dict[str, np.ndarray]:
    iod = max(float(np.linalg.norm(base[133] - base[362])), 1e-8)
    masks = {}
    for region in REGION_ORDER:
        seeds = base[np.asarray(REGIONS[region], dtype=int)]
        d = np.min(np.linalg.norm(base[:, None, :] - seeds[None, :, :], axis=2), axis=1)
        masks[region] = np.exp(-d / max(radius * iod, 1e-8)) * strength
    return masks


def blend(base: np.ndarray, selected: dict[str, np.ndarray], radius: float, strength: float) -> np.ndarray:
    masks = soft_masks(base, radius, strength)
    out = base.copy()
    total = np.zeros(len(base), dtype=float)
    delta = np.zeros_like(base)
    for region, mesh in selected.items():
        w = masks[region]
        delta += w[:, None] * (mesh - base)
        total += w
    # Keep the baseline in overlap zones so local corrections cannot amplify
    # merely because two regional supports intersect.
    return base + delta / np.maximum(1.0, total[:, None])


def choose_oof(x: np.ndarray, y: np.ndarray, groups: np.ndarray, ids: list[str]):
    from sklearn.model_selection import GroupKFold
    pred = np.full(len(y), np.nan)
    for train, test in GroupKFold(n_splits=5).split(x, y, groups):
        m = model(); m.fit(x[train], y[train]); pred[test] = m.predict(x[test])
    picks = {}
    for sid in sorted(set(groups)):
        ix = np.flatnonzero(groups == sid)
        picks[int(sid)] = ids[ix[int(np.argmin(pred[ix]))]]
    return picks


def choose_full(x: np.ndarray, y: np.ndarray, train_groups: np.ndarray, vx: np.ndarray,
                val_groups: np.ndarray, val_ids: list[str]):
    m = model(); m.fit(x, y); pred = m.predict(vx)
    picks = {}
    for sid in sorted(set(val_groups)):
        ix = np.flatnonzero(val_groups == sid)
        picks[int(sid)] = val_ids[ix[int(np.argmin(pred[ix]))]]
    return picks


def scores(subjects, picks_by_region, radius, strength):
    rows = []
    for sid, item in subjects.items():
        base = item["candidates"]["baseline"]
        chosen = {r: item["candidates"][picks_by_region[r][sid]] for r in REGION_ORDER}
        candidate = blend(base, chosen, radius, strength)
        target = item["target"]
        errors = {r: rmse(candidate, target, REGIONS[r]) for r in REGIONS}
        baseline_errors = {r: rmse(base, target, REGIONS[r]) for r in REGIONS}
        rows.append({"subject": sid, "baselineRatio": mesh_ratio(base),
                     "candidateRatio": mesh_ratio(candidate),
                     "targetRatio": mesh_ratio(target),
                     "baselineWholeMm": float(np.sqrt(np.mean(np.sum((base-target)**2, axis=1))) * 10),
                     "candidateWholeMm": float(np.sqrt(np.mean(np.sum((candidate-target)**2, axis=1))) * 10),
                     "baselineRegions": baseline_errors, "candidateRegions": errors})
    return rows


def summary(rows):
    def m(key): return float(np.mean([r[key] for r in rows]))
    base_ratio = np.asarray([abs(r["baselineRatio"] / r["targetRatio"] - 1) * 100 for r in rows])
    cand_ratio = np.asarray([abs(r["candidateRatio"] / r["targetRatio"] - 1) * 100 for r in rows])
    return {"subjects": len(rows), "baselineRatioMapePercent": float(base_ratio.mean()),
            "candidateRatioMapePercent": float(cand_ratio.mean()),
            "ratioGainPp": float((base_ratio-cand_ratio).mean()),
            "baselineWholeMm": m("baselineWholeMm"), "candidateWholeMm": m("candidateWholeMm"),
            "wholeGainMm": float(m("baselineWholeMm")-m("candidateWholeMm")),
            "regionalBaselineMm": {r: float(np.mean([x["baselineRegions"][r] for x in rows])) for r in REGIONS},
            "regionalCandidateMm": {r: float(np.mean([x["candidateRegions"][r] for x in rows])) for r in REGIONS}}


def main():
    pose_mode = os.environ.get("FACE_STUDIO_POSE_MODE", "detector")
    if pose_mode not in {"detector", "calibrated"}:
        raise ValueError("FACE_STUDIO_POSE_MODE must be detector or calibrated")
    tx, ty, tg, ti = load_split("train", pose_mode)
    vx, vy, vg, vi = load_split("validation", pose_mode)
    train_subjects, val_subjects = load_candidates("train"), load_candidates("validation")
    train_picks, val_picks = {}, {}
    for region in REGION_ORDER:
        train_picks[region] = choose_oof(tx[region], ty[region], tg, ti)
        val_picks[region] = choose_full(tx[region], ty[region], tg, vx[region], vg, vi)
    radius_grid = (.25, .5, .75, 1.0, 1.5, 2.0)
    strength_grid = (.25, .5, .75, 1.0)
    sweep = []
    for radius in radius_grid:
        for strength in strength_grid:
            rows = scores(train_subjects, train_picks, radius, strength)
            s = summary(rows)
            s.update({"radiusIod": radius, "strength": strength})
            # Equal relative emphasis on mesh and ratio; no validation labels.
            s["balancedScore"] = float(.5 * s["candidateWholeMm"] / s["baselineWholeMm"] +
                                        .5 * s["candidateRatioMapePercent"] / s["baselineRatioMapePercent"])
            sweep.append(s)
    selected = min(sweep, key=lambda x: (x["balancedScore"], x["radiusIod"], x["strength"]))
    val_rows = scores(val_subjects, val_picks, selected["radiusIod"], selected["strength"])
    out = {"method": f"{pose_mode} visibility-utility regional candidate selection with soft anatomical mesh blending",
           "poseMode": ("detector-only landmark pose proxy; no calibrated camera metadata" if pose_mode == "detector"
                        else "calibrated RealDenseFace rig camera pose; diagnostic upper bound"),
           "regionsRefined": list(REGION_ORDER), "eyesPolicy": "baseline frozen; all eye utility predictors failed locked validation",
           "selectionProtocol": "OOF subject-disjoint utility selection and train-only radius/strength sweep; validation labels untouched",
           "selected": selected, "trainingSweep": sweep,
           "validation": {**summary(val_rows), "rows": val_rows}}
    suffix = "" if pose_mode == "detector" else "-calibrated"
    path = DATA / f"realdenseface-regional-visibility-mesh-blend{suffix}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"selected": selected, "validation": out["validation"]}, indent=2)); print(path)


if __name__ == "__main__":
    main()
