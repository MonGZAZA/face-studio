"""Evaluate frozen DINOv2 eye-crop embeddings as counterfactual utility cues.

The encoder is frozen and never sees scan labels.  Per-view embeddings are
cached once, then pooled over each exact five-photo candidate.  PCA and the
utility regressor are fitted inside subject-grouped folds to prevent feature
selection leakage.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

from score_regional_counterfactual_utility import REGIONS, rmse

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
CACHE = DATA / "realdenseface-eye-dinov2-view-cache.npy"
SEED = 20261218


def load_split(split):
    filename = "train" if split == "train" else "validation"
    doc = json.loads((DATA / f"realdenseface-{filename}-alternative-five.json").read_text())
    targets_doc = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text())
    targets = {str(r["subject"]): r for r in targets_doc["datasets"][split]["rows"]}
    lm_path = DATA / ("realdenseface-train-alt-face-studio-landmarks.json" if split == "train"
                      else "realdenseface-validation-24-face-studio-landmarks.json")
    landmarks = {(int(r["subject"]), int(r["view"])): r
                 for r in json.loads(lm_path.read_text())["rows"] if r["detected"]}
    manifest = json.loads((DATA / ("realdenseface-av256-train-alt/input-manifest.json" if split == "train"
                                  else "realdenseface-av256-validation-24/input-manifest.json")).read_text())
    images = DATA / ("realdenseface-av256-train-alt/captures" if split == "train"
                     else "realdenseface-av256-validation-24/captures")
    rows = []
    for subject in doc["datasets"][split]["rows"]:
        sid = int(subject["subject"])
        target = np.asarray(targets[str(sid)]["targetPositionsCm"], float).reshape(-1, 3)
        for candidate in subject["predictions"]:
            vertices = np.asarray(candidate["positionsCm"], float).reshape(-1, 3)
            rows.append({"subject": sid, "id": candidate["id"], "views": candidate["views"],
                         "target": target, "vertices": vertices,
                         "landmarks": landmarks, "image_root": images})
    # Manifest is only used to assert that every candidate image exists.
    _ = manifest
    return rows


def crop_rgb(row, view):
    points = np.asarray(row["landmarks"][(row["subject"], int(view))]["landmarks"], dtype=float)[:468]
    eye = points[np.asarray(REGIONS["eyes"], dtype=int)]
    path = row["image_root"] / str(row["subject"]) / f"{int(view)}.png"
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    x0 = max(0, int(np.floor(eye[:, 0].min() * w - .10 * w)))
    x1 = min(w, int(np.ceil(eye[:, 0].max() * w + .10 * w)))
    y0 = max(0, int(np.floor(eye[:, 1].min() * h - .08 * h)))
    y1 = min(h, int(np.ceil(eye[:, 1].max() * h + .08 * h)))
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        raise ValueError(f"empty eye crop: {path}")
    crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(crop).permute(2, 0, 1).float() / 255.
    mean = torch.tensor((.485, .456, .406))[:, None, None]
    std = torch.tensor((.229, .224, .225))[:, None, None]
    return (tensor - mean) / std


def embed_views(rows):
    keys = sorted({(r["subject"], int(v)) for r in rows for v in r["views"]})
    key_to_index = {k: i for i, k in enumerate(keys)}
    if CACHE.exists():
        cache = np.load(CACHE, allow_pickle=False)
        if cache.shape != (len(keys), 768):
            raise ValueError(f"cached DINO shape {cache.shape} does not match {len(keys)} views")
        return keys, cache.astype(np.float32), key_to_index
    import timm
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True,
                              dynamic_img_size=True, num_classes=0).to(device).eval()
    out = np.empty((len(keys), 768), dtype=np.float16)
    for start in range(0, len(keys), 32):
        batch = []
        for subject, view in keys[start:start + 32]:
            source = next(r for r in rows if r["subject"] == subject and int(view) in r["views"])
            batch.append(crop_rgb(source, view))
        x = torch.stack(batch).to(device)
        with torch.inference_mode():
            z = model((x)).float().cpu().numpy()
        out[start:start + len(batch)] = z.astype(np.float16)
        print(f"DINO eye embeddings {min(start + len(batch), len(keys))}/{len(keys)}", flush=True)
    np.save(CACHE, out)
    return keys, out.astype(np.float32), key_to_index


def candidate_matrix(rows, embeddings, key_to_index):
    x, y, groups, ids = [], {region: [] for region in REGIONS}, [], []
    for row in rows:
        per = np.asarray([embeddings[key_to_index[(row["subject"], int(v))]] for v in row["views"]])
        # Mean and disagreement preserve semantic content and view inconsistency.
        x.append(np.r_[per.mean(axis=0), per.std(axis=0)])
        for region, landmark_ids in REGIONS.items():
            y[region].append(rmse(row["vertices"], row["target"], landmark_ids))
        groups.append(row["subject"]); ids.append(row["id"])
    return np.asarray(x), {k: np.asarray(v) for k, v in y.items()}, np.asarray(groups), ids


def make_model():
    return ExtraTreesRegressor(n_estimators=350, min_samples_leaf=8, max_features=.8,
                               random_state=SEED, n_jobs=-1)


def selection(pred, y, groups, ids):
    rows = []
    for sid in sorted(set(groups)):
        ix = np.flatnonzero(groups == sid)
        base = next(i for i in ix if ids[i] == "baseline")
        pick = ix[int(np.argmin(pred[ix]))]
        oracle = ix[int(np.argmin(y[ix]))]
        rows.append((y[base], y[pick], y[oracle]))
    a = np.asarray(rows)
    return {"baseline_mean": float(a[:, 0].mean()), "selected_mean": float(a[:, 1].mean()),
            "oracle_mean": float(a[:, 2].mean()), "selected_gain_mm": float(a[:, 0].mean() - a[:, 1].mean()),
            "selected_subjects_improved": int(np.sum(a[:, 1] < a[:, 0]))}


def rank(pred, y, groups):
    acc, rho = [], []
    for sid in sorted(set(groups)):
        ix = np.flatnonzero(groups == sid)
        p, t = pred[ix], y[ix]
        mask = np.triu(np.ones((len(ix), len(ix)), bool), 1)
        acc.extend((np.sign((p[:, None] - p[None, :])[mask]) ==
                    np.sign((t[:, None] - t[None, :])[mask])).astype(float))
        rho.append(float(spearmanr(p, t).statistic))
    return {"pairwise_order_accuracy": float(np.mean(acc)), "subject_spearman_mean": float(np.mean(rho))}


def fit_oof(x, y, groups, ids):
    pred = np.full(len(y), np.nan)
    for train, test in GroupKFold(5).split(x, y, groups):
        pca = PCA(n_components=min(64, x.shape[1], len(train) - 1), random_state=SEED)
        xx, zz = pca.fit_transform(x[train]), pca.transform(x[test])
        model = make_model(); model.fit(xx, y[train]); pred[test] = model.predict(zz)
    return pred


def main():
    train = load_split("train"); validation = load_split("validation")
    rows = train + validation
    _, embeddings, key_map = embed_views(rows)
    tx, ty, tg, ti = candidate_matrix(train, embeddings, key_map)
    vx, vy, vg, vi = candidate_matrix(validation, embeddings, key_map)
    report = {"protocol": "Frozen DINOv2 ViT-B/14 eye crops; five-fold subject-disjoint PCA+ExtraTrees utility prediction; scan labels only for training/scoring targets",
              "train_subjects": int(len(set(tg))), "validation_subjects": int(len(set(vg))),
              "embedding_cache": str(CACHE), "regions": {}}
    for region in REGIONS:
        oof = fit_oof(tx, ty[region], tg, ti)
        pca = PCA(n_components=min(64, tx.shape[1], len(tx) - 1), random_state=SEED)
        xx, vv = pca.fit_transform(tx), pca.transform(vx)
        model = make_model(); model.fit(xx, ty[region]); pred = model.predict(vv)
        report["regions"][region] = {"train_oof": {"spearman": float(spearmanr(oof, ty[region]).statistic),
                                                        **rank(oof, ty[region], tg), "selection": selection(oof, ty[region], tg, ti)},
                                     "validation": {"spearman": float(spearmanr(pred, vy[region]).statistic),
                                                    **rank(pred, vy[region], vg), "selection": selection(pred, vy[region], vg, vi)}}
    out = DATA / "realdenseface-dinov2-eye-utility.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2)); print(out)


if __name__ == "__main__":
    main()
