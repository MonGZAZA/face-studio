"""Create paired validation plots for the counterfactual selector experiment."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = ROOT / "research-output" / "counterfactual-view-selector-validation.png"


def main() -> None:
    oracle = json.loads((DATA / "realdenseface-validation-alternative-five-oracle.json").read_text())['validation']['rows']
    learned = json.loads((DATA / "realdenseface-counterfactual-selector-results.json").read_text())['models']['extra_trees']['validation']
    baseline_ratio = np.asarray([r['baseline']['ratioApePercent'] for r in oracle])
    oracle_ratio = np.asarray([r['ratioOracle']['ratioApePercent'] for r in oracle])
    baseline_geom = np.asarray([r['baseline']['vertexRmseMm'] for r in oracle])
    oracle_geom = np.asarray([r['geometryOracle']['vertexRmseMm'] for r in oracle])
    # The learned report contains selected values by subject, in the same key order.
    selected_ratio = np.asarray([v['error'] for _, v in sorted(learned['selectedRatioRows'].items(), key=lambda x: int(x[0]))])
    selected_geom = np.asarray([v['error'] for _, v in sorted(learned['selectedGeometryRows'].items(), key=lambda x: int(x[0]))])
    order = [int(r['subject']) for r in oracle]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for ax, base, learned_values, upper, title, ylabel in [
        (axes[0], baseline_ratio, selected_ratio, oracle_ratio, 'Ratio error (lower is better)', 'absolute percentage error (%)'),
        (axes[1], baseline_geom, selected_geom, oracle_geom, 'Full-mesh error (lower is better)', 'vertex RMSE (mm)'),
    ]:
        x = np.arange(len(order))
        ax.plot(x, base, color='#6B7280', marker='o', linewidth=1.5, label='Fixed five-view')
        ax.plot(x, learned_values, color='#0F766E', marker='s', linewidth=1.5, label='Learned selector')
        ax.plot(x, upper, color='#B45309', marker='^', linewidth=1.2, linestyle='--', label='Target oracle')
        ax.set_xticks(x, [str(v) for v in order])
        ax.set_xlabel('Validation subject')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis='y', alpha=.25)
    axes[0].legend(frameon=False, fontsize=9, loc='upper right')
    fig.suptitle('RealDenseFace-Ava256: same five-photo budget, 11 held-out subjects', fontsize=13, fontweight='bold')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180)
    print(OUT)


if __name__ == '__main__': main()
