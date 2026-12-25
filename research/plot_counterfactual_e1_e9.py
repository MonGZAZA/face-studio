"""Plot the E1-E9 Counterfactual View Supervision ablation comparison."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = ROOT / "research-output" / "counterfactual-e1-e9-comparison.png"

ORDER = ("B0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9")
LABELS = (
    "B0\nBase", "E1\nUnif", "E2\nVis", "E3\nAttn", "E4\nOmit",
    "E5\nWholeU", "E6\nRegU", "E7\nReg+Rk", "E8\nFull", "E9\nShuf",
)


def main():
    doc = json.loads((DATA / "counterfactual-e1-e9-suite.json").read_text(encoding="utf-8"))
    cv = doc["fiveFoldCV_n232"]
    boot = doc["pairedBootstrapCV_n232"]

    whole = [cv[m]["wholeRmseMm"] for m in ORDER]
    nose = [cv[m]["noseRmseMm"] for m in ORDER]
    tgt_mape = [cv[m]["targetRatioMapePercent"] for m in ORDER]

    colors = ["#64748b", "#94a3b8", "#94a3b8", "#2563eb", "#94a3b8",
              "#0891b2", "#0d9488", "#059669", "#16a34a", "#dc2626"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=140)
    fig.suptitle("Counterfactual View Supervision: E1-E9 Ablation (5-Fold Subject-Disjoint CV, n=232)", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    ax.bar(range(len(ORDER)), whole, color=colors)
    ax.set_xticks(range(len(ORDER))); ax.set_xticklabels(LABELS, fontsize=8)
    ax.set_ylabel("Whole-Face RMSE (mm)")
    ax.set_title("Whole-Face Error (lower is better)")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[0, 1]
    ax.bar(range(len(ORDER)), nose, color=colors)
    ax.set_xticks(range(len(ORDER))); ax.set_xticklabels(LABELS, fontsize=8)
    ax.set_ylabel("Nose RMSE (mm)")
    ax.set_title("Nose Region Error (lower is better)")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1, 0]
    ax.bar(range(len(ORDER)), tgt_mape, color=colors)
    ax.set_xticks(range(len(ORDER))); ax.set_xticklabels(LABELS, fontsize=8)
    ax.set_ylabel("Mapped-468 Ratio MAPE (%)")
    ax.set_title("Width/ICD Ratio MAPE (lower is better)")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1, 1]
    comps = ("E7_minus_E3", "E8_minus_E3", "E7_minus_E9", "E6_minus_E3", "E5_minus_E3")
    c_labels = ("E7 - E3\n(key test)", "E8 - E3", "E7 - E9\n(vs shuf)", "E6 - E3", "E5 - E3")
    means = [boot[c]["wholeRmseMm"]["meanDelta"] for c in comps]
    lo = [means[i] - boot[c]["wholeRmseMm"]["ci95"][0] for i, c in enumerate(comps)]
    hi = [boot[c]["wholeRmseMm"]["ci95"][1] - means[i] for i, c in enumerate(comps)]
    y_pos = np.arange(len(comps))
    ax.errorbar(means, y_pos, xerr=[lo, hi], fmt="o", color="#0f172a", ecolor="#2563eb", capsize=4, linewidth=2)
    ax.axvline(0.0, color="#dc2626", linestyle="--", linewidth=1)
    ax.set_yticks(y_pos); ax.set_yticklabels(c_labels, fontsize=9)
    ax.set_xlabel("Paired Delta Whole-Face RMSE (mm)  [< 0 favors left]")
    ax.set_title("Paired Subject Bootstrap 95% CIs (10,000 resamples)")
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
