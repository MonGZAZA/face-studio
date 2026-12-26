"""Fold-isolated 31-coalition Shapley study using cached subset-mean meshes."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import run_cgf_v3_suite as suite  # noqa: E402

CACHE = ROOT / "research-data" / "cgf-geometric-cache.npz"
OUT = ROOT / "artifacts" / "paper_studies" / "oof_fuseshape_shapley.json"
N_VIEWS = 5
N_MASKS = 1 << N_VIEWS
N_REGIONS = 8


def region_rmse(pred: np.ndarray, target: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return np.asarray([np.sqrt(np.mean(np.sum((pred[labels == r]-target[labels == r])**2, axis=-1)))*10
                       for r in range(N_REGIONS)])


def shapley(values: np.ndarray) -> np.ndarray:
    factorial = (1, 1, 2, 6, 24, 120)
    out = np.zeros((N_VIEWS, N_REGIONS), dtype=float)
    for view in range(N_VIEWS):
        bit = 1 << view
        for mask in range(N_MASKS):
            if mask & bit: continue
            size = mask.bit_count()
            weight = factorial[size]*factorial[N_VIEWS-size-1]/factorial[N_VIEWS]
            out[view] += weight*(values[mask|bit]-values[mask])
    return out


def rank_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    x, y = np.asarray(a).ravel(), np.asarray(b).ravel()
    pair = (x[:, None]-x[None, :])*(y[:, None]-y[None, :])
    return {"spearman": float(spearmanr(x, y).statistic), "pearson": float(pearsonr(x, y).statistic),
            "signAccuracy": float(np.mean(np.sign(x) == np.sign(y))),
            "pairwiseAccuracy": float(np.mean(pair[np.triu_indices(len(x), 1)] > 0))}


def rank_bootstrap_ci(subject_a: np.ndarray, subject_b: np.ndarray, n_boot: int, seed: int) -> dict[str, list[float]]:
    """Paired subject bootstrap for rank agreement between mean view-region scores."""
    if subject_a.shape != subject_b.shape or subject_a.ndim != 3:
        raise ValueError("Expected matched [subject, view, region] score arrays")
    rng = np.random.default_rng(seed)
    names = ("spearman", "pearson", "signAccuracy", "pairwiseAccuracy")
    samples = {name: np.empty(n_boot, dtype=float) for name in names}
    for i in range(n_boot):
        take = rng.integers(0, len(subject_a), len(subject_a))
        measured = rank_metrics(subject_a[take].mean(axis=0), subject_b[take].mean(axis=0))
        for name in names:
            samples[name][i] = measured[name]
    return {name: [float(x) for x in np.quantile(values, [.025, .975])] for name, values in samples.items()}


def boot_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int) -> list[float]:
    n = len(values)
    sampled = np.asarray([values[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return [float(x) for x in np.quantile(sampled, [.025, .975])]


def block(cache: np.lib.npyio.NpzFile, prefix: str, key: str, ix: np.ndarray | None = None) -> np.ndarray:
    values = cache[f"{prefix}_b_{key}"]
    return values if ix is None else values[ix]


def context(cache: np.lib.npyio.NpzFile, ix: np.ndarray) -> dict:
    return {key: cache[f"tr_c_{key}"][ix] for key in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}


def evaluate_model(enc, fusion, b: dict, labels: np.ndarray, template: np.ndarray, alpha: torch.Tensor) -> dict:
    n = len(b["X"])
    sub_shapley = np.zeros((n, N_VIEWS, N_REGIONS), dtype=float)
    sub_coalition_utility = np.zeros((n, N_MASKS, N_REGIONS), dtype=float)
    sub_loo = np.zeros_like(sub_shapley)
    sub_utility = np.zeros_like(sub_shapley)
    additivity = np.zeros((n, N_REGIONS), dtype=float)
    with torch.inference_mode():
        _, utility_full = enc(torch.from_numpy(b["X"]).to(suite.DEVICE))
        utility_full = utility_full.detach().cpu().numpy()
        full_pred = fusion(
            torch.from_numpy(b["X_views"]).to(suite.DEVICE),
            torch.from_numpy(b["d_rays"]).to(suite.DEVICE),
            torch.from_numpy(b["vis"]).to(suite.DEVICE),
            torch.from_numpy(b["m_full"]).to(suite.DEVICE),
            torch.from_numpy(b["m_loo"]).to(suite.DEVICE),
            torch.from_numpy(utility_full).to(suite.DEVICE), alpha,
        )[0].cpu().numpy()
        for i in range(n):
            target = b["target"][i]
            loss = np.zeros((N_MASKS, N_REGIONS), dtype=float)
            loss[0] = region_rmse(template, target, labels)
            for mask in range(1, N_MASKS):
                chosen = [view for view in range(N_VIEWS) if mask & (1 << view)]
                xv = torch.from_numpy(b["X_views"][i:i+1, chosen]).to(suite.DEVICE)
                rays = torch.from_numpy(b["d_rays"][i:i+1, chosen]).to(suite.DEVICE)
                vis = torch.from_numpy(b["vis"][i:i+1, chosen]).to(suite.DEVICE)
                feats = torch.from_numpy(b["X"][i:i+1, chosen]).to(suite.DEVICE)
                base_np = b["X_views"][i, chosen].mean(axis=0)
                if len(chosen) > 1:
                    loo_np = np.stack([b["X_views"][i, [j for j in chosen if j != k]].mean(axis=0) for k in chosen])
                else:
                    loo_np = base_np[None]
                base = torch.from_numpy(base_np[None]).to(suite.DEVICE)
                loo = torch.from_numpy(loo_np[None]).to(suite.DEVICE)
                u = enc(feats)[1]
                pred = fusion(xv, rays, vis, base, loo, u, alpha)[0][0].cpu().numpy()
                loss[mask] = region_rmse(pred, target, labels)
            utility = loss[0][None, :] - loss
            sub_coalition_utility[i] = utility
            sub_shapley[i] = shapley(utility)
            full_loss = loss[-1]
            for view in range(N_VIEWS):
                sub_loo[i, view] = loss[(N_MASKS-1) ^ (1 << view)] - full_loss
            sub_utility[i] = utility_full[i]
            additivity[i] = np.abs(sub_shapley[i].sum(axis=0) - (utility[-1]-utility[0]))
    return {"shapley": sub_shapley, "coalitionUtility": sub_coalition_utility, "loo": sub_loo, "learnedUtility": sub_utility, "fullPrediction": full_pred,
            "additivityMaxMm": float(additivity.max()), "additivityMeanMm": float(additivity.mean())}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=10_000)
    args = parser.parse_args()
    data = np.load(CACHE, allow_pickle=False)
    labels, template = data["region_labels"], data["template"]
    alpha = torch.from_numpy(data["region_alpha"]).to(suite.DEVICE)
    all_b = {key: data[f"tr_b_{key}"] for key in ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")}
    all_c_subject = data["tr_c_subject"]
    split = GroupKFold(n_splits=5)
    model_results = {"CGF-v3": {key: None for key in ("shapley", "coalitionUtility", "loo", "learnedUtility")},
                     "E3": {key: None for key in ("shapley", "coalitionUtility", "loo", "learnedUtility")}}
    model_results = {name: {key: [] for key in (*values, "fullPrediction")} for name, values in model_results.items()}
    test_subjects, test_angles, fold_records = [], [], []

    for fold, (train_i, test_i) in enumerate(split.split(all_b["X"], groups=all_b["subject"])):
        train_subject = set(all_b["subject"][train_i].tolist())
        test_subject = set(all_b["subject"][test_i].tolist())
        assert not (train_subject & test_subject)
        context_i = np.flatnonzero(np.isin(all_c_subject, list(train_subject)))
        b_train = {key: values[train_i] for key, values in all_b.items()}
        b_test = {key: values[test_i] for key, values in all_b.items()}
        c_train = context(data, context_i)
        fold_record = {"fold": fold, "trainSubjects": len(train_subject), "testSubjects": len(test_subject), "counterfactualContexts": len(context_i)}
        for model_name, mode in (("CGF-v3", "CGF-v3"), ("E3", "E3")):
            enc, fusion = suite.train_stage1_v3(mode, b_train, c_train, torch.from_numpy(data["L_cot"]), alpha,
                                                 seed=suite.BASE_SEED+fold, lambda_u=0.25)
            evaluated = evaluate_model(enc, fusion, b_test, labels, template, alpha)
            for key in model_results[model_name]: model_results[model_name][key].append(evaluated[key])
            fold_record[f"{model_name}AdditivityMaxMm"] = evaluated["additivityMaxMm"]
            del enc, fusion
            if suite.DEVICE.type == "cuda": torch.cuda.empty_cache()
        test_subjects.extend(all_b["subject"][test_i].astype(int).tolist())
        view_features = all_b["X"][test_i]
        yaw = np.degrees(np.arctan2(view_features[:, :, 0, 0], view_features[:, :, 0, 1]))
        pitch = np.degrees(np.arctan2(view_features[:, :, 0, 2], view_features[:, :, 0, 3]))
        test_angles.extend(np.stack([yaw, pitch], axis=-1).tolist())
        fold_records.append(fold_record)
        print(f"completed fold {fold+1}/5, test={len(test_i)} subjects", flush=True)

    result_models = {}
    rng = np.random.default_rng(20261229)
    for model_name, arrays in model_results.items():
        combined = {key: np.concatenate(value, axis=0) for key, value in arrays.items()}
        phi = combined["shapley"].mean(axis=0)
        loo = combined["loo"].mean(axis=0)
        learned = combined["learnedUtility"].mean(axis=0)
        coalition = combined["coalitionUtility"]
        marginal_by_size = np.zeros((len(coalition), N_VIEWS, N_VIEWS, N_REGIONS), dtype=float)
        for view in range(N_VIEWS):
            for mask in range(N_MASKS):
                if mask & (1 << view):
                    continue
                size = int(mask.bit_count())
                marginal_by_size[:, view, size] += coalition[:, mask | (1 << view)] - coalition[:, mask]
        for size in range(N_VIEWS):
            marginal_by_size[:, :, size] /= math.comb(N_VIEWS - 1, size)
        truncated = marginal_by_size[:, :, 2:5].mean(axis=2)
        cardinality = {}
        for size in range(N_VIEWS):
            value = marginal_by_size[:, :, size].mean(axis=0)
            cardinality[str(size + 1)] = {"coalitionSize": size + 1, "rankAgreementVsFullShapley": rank_metrics(phi, value),
                "subjectBootstrap95CiVsFullShapley": rank_bootstrap_ci(combined["shapley"], marginal_by_size[:, :, size], args.bootstrap, 46300 + size)}
        ci = np.empty((N_VIEWS, N_REGIONS, 2), dtype=float)
        for view in range(N_VIEWS):
            for region in range(N_REGIONS):
                ci[view, region] = boot_ci(combined["shapley"][:, view, region], rng, args.bootstrap)
        result_models[model_name] = {"shapleyMeanMm": phi.tolist(), "shapleyBootstrap95CiMm": ci.tolist(),
            "cardinalityMarginalAgreement": cardinality,
            "stereoValidTruncatedShapley": {"includedAddedViewCoalitionSizes": [3, 4, 5], "rankAgreementVsFullShapley": rank_metrics(phi, truncated.mean(axis=0)),
                "subjectBootstrap95CiVsFullShapley": rank_bootstrap_ci(combined["shapley"], truncated, args.bootstrap, 46350)},
            "looVsSubsetMeanProxyShapleyRanks": rank_metrics(phi, loo), "learnedUtilityVsSubsetMeanProxyShapleyRanks": rank_metrics(phi, learned),
            "looVsSubsetMeanProxyShapleyRankSubjectBootstrap95Ci": rank_bootstrap_ci(combined["shapley"], combined["loo"], args.bootstrap, 46011 + (model_name == "E3")),
            "learnedUtilityVsSubsetMeanProxyShapleyRankSubjectBootstrap95Ci": rank_bootstrap_ci(combined["shapley"], combined["learnedUtility"], args.bootstrap, 46021 + (model_name == "E3")),
            "subsetMeanProxyShapleyVsLooPairwiseAgreementPercent": float(rank_metrics(phi, loo)["pairwiseAccuracy"]*100),
            "subsetEvaluations": 31, "looSubsetEvaluations": 5,
            "maxAdditivityErrorMm": float(max(x["CGF-v3AdditivityMaxMm"] if model_name == "CGF-v3" else x["E3AdditivityMaxMm"] for x in fold_records)),
            "subjectResults": [{"subject": int(test_subjects[i]), "viewYawPitchDeg": test_angles[i],
                "shapleyMm": combined["shapley"][i].tolist(), "coalitionUtilityMm": combined["coalitionUtility"][i].tolist(),
                "looUtilityMm": combined["loo"][i].tolist(),
                "learnedUtility": combined["learnedUtility"][i].tolist(),
                "fullStage1Prediction": combined["fullPrediction"][i].tolist()} for i in range(len(test_subjects))]}
    result = {"study": "Fold-isolated CGF Stage 1 Shapley attribution using cached subset-mean mesh proxy", "dataset": "RealDenseFace-Ava256 train OOF",
              "subjects": len(test_subjects), "uniqueSubjects": len(set(test_subjects)), "folds": fold_records,
              "models": result_models, "regions": [str(x) for x in data["region_names"]],
              "protocol": "Five GroupKFold folds by subject. In each fold, CGF and E3 Stage 1 encoders/fusions are trained only on fold-train baseline subjects and counterfactual contexts. Every non-empty subset of five held-out views is passed through the trained fusion model with a cached-geometry subset mean mesh and subset leave-one-out mean meshes. Region utility is improvement in regional RMSE over the canonical template. Shapley is exact for this defined subset-mean proxy game and uses all 31 non-empty coalitions; this is not exact production fuseShape. Stage 2 is omitted. Fold models are trained in this isolated study and are not added to production checkpoints.",
              "bootstrapResamples": args.bootstrap,
              "limitations": ["This evaluates Stage 1 fusion only; the trained Stage 2 correction is conditioned on five-view parallax and is omitted for subset sizes.", "The coalition uses cached subset-mean meshes and existing 468-view geometry and 20D features, not production fuseShape or a rerun of image detection for each subset.", "Fold assignment follows sklearn GroupKFold on subject IDs."]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    for model, metrics in result_models.items(): print(model, metrics["looVsExactShapleyRanks"], metrics["learnedUtilityVsExactShapleyRanks"])


if __name__ == "__main__":
    main()
