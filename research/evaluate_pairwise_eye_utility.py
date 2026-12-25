"""Pairwise ranking experiment for counterfactual eye utility.

Absolute-error regression can have positive correlation yet choose the wrong
candidate within each subject.  This script trains directly on within-subject
better/worse pairs, with PCA and the ranking model fit inside each identity
fold.  It is an analysis-only model and never reads scan features at inference.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from evaluate_dinov2_eye_utility import candidate_matrix, load_split, embed_views

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SEED = 20261218


def pair_data(x, y, groups):
    diffs, labels, pair_groups = [], [], []
    for sid in sorted(set(groups)):
        ix = np.flatnonzero(groups == sid)
        for a in range(len(ix)):
            for b in range(a + 1, len(ix)):
                i, j = ix[a], ix[b]
                if y[i] == y[j]:
                    continue
                # Positive class means the first candidate is better (lower error).
                if y[i] < y[j]:
                    good, bad = i, j
                else:
                    good, bad = j, i
                diffs.append(x[good] - x[bad]); labels.append(1)
                diffs.append(x[bad] - x[good]); labels.append(0)
                pair_groups.extend((sid, sid))
    return np.asarray(diffs), np.asarray(labels), np.asarray(pair_groups)


def fit_ranker(x, y, groups):
    # Pairwise differences are formed from candidates in the training fold only.
    diffs, labels, _ = pair_data(x, y, groups)
    pca = PCA(n_components=min(64, x.shape[1], len(x) - 1), random_state=SEED)
    z = pca.fit_transform(x)
    pair_z, _, _ = pair_data(z, y, groups)
    model = LogisticRegression(C=.1, max_iter=300, random_state=SEED)
    model.fit(pair_z, labels)
    return pca, model


def score(model, pca, x):
    # For a difference x_i-x_j labelled better=1, a larger linear score means
    # a better candidate.  The intercept cancels when ranking within a subject.
    return pca.transform(x) @ model.coef_[0]


def summarize(pred, y, groups, ids):
    rows = []
    for sid in sorted(set(groups)):
        ix = np.flatnonzero(groups == sid)
        base = next(i for i in ix if ids[i] == "baseline")
        pick = ix[int(np.argmax(pred[ix]))]
        oracle = ix[int(np.argmin(y[ix]))]
        rows.append((y[base], y[pick], y[oracle], ids[pick]))
    a = np.asarray([r[:3] for r in rows])
    return {"baseline_mean": float(a[:, 0].mean()), "selected_mean": float(a[:, 1].mean()),
            "oracle_mean": float(a[:, 2].mean()),
            "selected_gain_mm": float(a[:, 0].mean() - a[:, 1].mean()),
            "selected_subjects_improved": int(np.sum(a[:, 1] < a[:, 0])),
            "selected_ids": [r[3] for r in rows]}


def main():
    train_rows, val_rows = load_split("train"), load_split("validation")
    _, embeddings, key_map = embed_views(train_rows + val_rows)
    tx, ty, tg, ti = candidate_matrix(train_rows, embeddings, key_map)
    vx, vy, vg, vi = candidate_matrix(val_rows, embeddings, key_map)
    ytr, yva = ty["eyes"], vy["eyes"]
    # Grouped OOF ranking on training identities.
    oof = np.full(len(ytr), np.nan)
    for fit, hold in GroupKFold(5).split(tx, ytr, tg):
        pca, ranker = fit_ranker(tx[fit], ytr[fit], tg[fit])
        oof[hold] = score(ranker, pca, tx[hold])
    pca, ranker = fit_ranker(tx, ytr, tg)
    val = score(ranker, pca, vx)
    report = {"protocol": "Within-subject pairwise eye-error ranking; five-fold identity OOF; frozen DINOv2 eye embeddings; scan labels only form training pairs",
              "train_subjects": int(len(set(tg))), "validation_subjects": int(len(set(vg))),
              "train_oof": summarize(oof, ytr, tg, ti), "validation": summarize(val, yva, vg, vi)}
    out = DATA / "realdenseface-pairwise-eye-utility.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2)); print(out)


if __name__ == "__main__": main()
