"""Paired k=0..3 corrupted-view evaluation on locked RealDenseFace validation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

import run_cgf_v3_all_external as external  # noqa: E402

CACHE = ROOT / "research-data" / "cgf-geometric-cache.npz"
OUT = ROOT / "artifacts" / "paper_studies" / "corruption_curve.json"
METHODS = ("B0", "CGF-v3-E3-Control", "CGF-v3-Full")


def bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int = 10_000) -> list[float]:
    n = len(values)
    samples = np.empty(n_boot)
    for i in range(n_boot):
        samples[i] = values[rng.integers(0, n, n)].mean()
    return [float(x) for x in np.quantile(samples, [0.025, 0.975])]


def bootstrap_delta_ci(values: np.ndarray, baseline: np.ndarray, rng: np.random.Generator, n_boot: int = 10_000) -> list[float]:
    n = len(values)
    samples = np.empty(n_boot)
    for i in range(n_boot):
        ix = rng.integers(0, n, n)
        samples[i] = np.mean(values[ix] - baseline[ix])
    return [float(x) for x in np.quantile(samples, [0.025, 0.975])]


def main() -> None:
    cache = np.load(CACHE, allow_pickle=False)
    models = {name: external.load_v3_ckpt(name) for name in METHODS if name != "B0"}
    subjects = cache["va_b_subject"].astype(int)
    rows: list[dict] = []
    noise_rng = np.random.default_rng(20261226)

    # Materialize each subject's corruption once so all methods see identical perturbations.
    corruptions: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for i, subject in enumerate(subjects):
        for k in range(1, 4):
            chosen = noise_rng.choice(5, size=k, replace=False)
            noise = noise_rng.normal(0.0, 0.8, size=(k, 468, 3)).astype(np.float32)
            corruptions[(i, k)] = chosen, noise

    for i, subject in enumerate(subjects):
        baseline = cache["va_b_X_views"][i].copy()
        for k in range(4):
            xv = baseline.copy()
            f20 = cache["va_b_X"][i].copy()
            if k:
                chosen, noise = corruptions[(i, k)]
                for index, view in enumerate(chosen):
                    xv[view] += noise[index]
                    f20[view, :, 15] += 2.5
                    f20[view, :, 17] += 2.5
                    f20[view, :, 18] += 2.5
            target = cache["va_b_target"][i].astype(np.float64)
            m_full = cache["va_b_m_full"][i].astype(np.float64)
            common = {
                "f20": f20,
                "xv": xv,
                "dr": cache["va_b_d_rays"][i].copy(),
                "vs": cache["va_b_vis"][i].copy(),
                "m_full": m_full,
                "m_loo": cache["va_b_m_loo"][i].copy(),
            }
            nose = np.flatnonzero(cache["region_labels"] == 3)
            for method in METHODS:
                if method == "B0":
                    pred = m_full + (xv.mean(axis=0) - baseline.mean(axis=0)) * 0.2
                    conf, flips = 1.0, 0
                else:
                    enc, fusion, refiner, _, alpha, faces, adj, rigid, _ = models[method]
                    pred, _, flips, conf = external.infer_single_v3(
                        enc, fusion, refiner, **common, alpha_t=alpha, faces_t=faces,
                        adj_t=adj, rigid_t=rigid, domain="rdf", eta_perp=0.0, use_ood=True,
                    )
                whole = external.whole_rmse_mm(pred, target)
                nose_rmse = float(np.sqrt(np.mean(np.sum((pred[nose] - target[nose]) ** 2, axis=1))) * 10.0)
                ratio = abs(external.mesh_ratio(pred) / cache["va_b_ref_ratio"][i] - 1.0) * 100.0
                rows.append({"subject": int(subject), "k": k, "method": method, "wholeRmseMm": whole,
                             "noseRmseMm": nose_rmse, "refRatioApePercent": float(ratio),
                             "oodConfidence": conf, "topologyFlips": flips})
        print(f"scored subject {subject}", flush=True)

    summaries = {}
    rng = np.random.default_rng(20261227)
    for method in METHODS:
        summaries[method] = {}
        by_k: dict[int, dict[str, np.ndarray]] = {}
        for k in range(4):
            selected = [row for row in rows if row["method"] == method and row["k"] == k]
            by_k[k] = {metric: np.array([r[metric] for r in selected], dtype=float) for metric in
                       ("wholeRmseMm", "noseRmseMm", "refRatioApePercent")}
            summaries[method][str(k)] = {
                metric: {"mean": float(vals.mean()), "bootstrap95Ci": bootstrap_mean_ci(vals, rng)}
                for metric, vals in by_k[k].items()
            }
            if k:
                for metric, vals in by_k[k].items():
                    summaries[method][str(k)][metric]["deltaFromK0"] = float((vals - by_k[0][metric]).mean())
                    summaries[method][str(k)][metric]["pairedDeltaBootstrap95Ci"] = bootstrap_delta_ci(vals, by_k[0][metric], rng)
            summaries[method][str(k)]["meanOodConfidence"] = float(np.mean([r["oodConfidence"] for r in selected]))
            summaries[method][str(k)]["totalTopologyFlips"] = int(sum(r["topologyFlips"] for r in selected))

    result = {
        "dataset": "RealDenseFace-Ava256 locked validation",
        "subjects": len(subjects),
        "methods": list(METHODS),
        "protocol": "For each subject and k, choose k of five views without replacement and add independent N(0, 0.8 cm) noise to their 468x3 aligned meshes. Add the existing +2.5 feature perturbation to feature indices 15, 17, and 18 for those views. One corruption realization per subject/k is shared by all methods. B0, E3, and Full are evaluated on each identical realization. Subject bootstrap uses 10,000 paired resamples.",
        "seed": 20261226,
        "bootstrapResamples": 10_000,
        "rows": rows,
        "summary": summaries,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
