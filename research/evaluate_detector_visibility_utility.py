"""Run the phone-ready detector-only visibility utility control."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from evaluate_visibility_utility_predictability import load_split, model, selection

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"


def fit_oof(x, y, groups):
    from sklearn.model_selection import GroupKFold
    pred = np.full(len(y), np.nan)
    for train, test in GroupKFold(n_splits=5).split(x, y, groups):
        m = model(); m.fit(x[train], y[train]); pred[test] = m.predict(x[test])
    return pred


def main():
    tx, ty, tg, ti = load_split("train", "detector")
    vx, vy, vg, vi = load_split("validation", "detector")
    report = {"protocol": "Detector-only phone-ready visibility utility; no calibrated camera metadata",
              "train_subjects": int(len(set(tg))), "validation_subjects": int(len(set(vg))), "regions": {}}
    for region in ty:
        oof = fit_oof(tx[region], ty[region], tg)
        m = model(); m.fit(tx[region], ty[region]); pred = m.predict(vx[region])
        report["regions"][region] = {
            "feature_dimension": int(tx[region].shape[1]),
            "train_oof_spearman": float(spearmanr(oof, ty[region]).statistic),
            "validation_spearman": float(spearmanr(pred, vy[region]).statistic),
            "validation_selection": selection(pred, vy[region], vg, vi),
        }
    out = DATA / "realdenseface-detector-visibility-utility.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2)); print(out)


if __name__ == "__main__":
    main()
