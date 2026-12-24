"""Compare fresh-cohort paired ratio errors and reference-mark sensitivity."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from score_multiface_low_resolution import APP, CONTROL
from score_nasal_weight_terms import INCIDENCE, SOFT, VISIBILITY
from score_panshot_benchmark import REGIONAL
from score_view_subsets import read


def main():
    root = Path('research-data')
    runs = [('Pan Shot fresh cohort', 'pan-shot-fresh'), ('Multiface v2 fresh cohort', 'multiface-fresh-v2')]
    chosen = [(APP, 'Original Face Studio'), (REGIONAL, 'Previous regional fit'), (VISIBILITY, 'Hard nasal visibility'),
              (INCIDENCE, 'Nasal incidence only'), (SOFT, 'Soft nasal visibility')]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), layout='constrained', sharey=True)
    for ax, (label, run) in zip(axes, runs, strict=True):
        series = read(root / run / 'visibility-results.json')['comparisons'][CONTROL]
        for y, (key, _) in enumerate(chosen):
            if key not in series:
                continue
            comparison = series[key]
            value = comparison['absolute_change']['mape']
            low, high = comparison['reference_perturbation_delta_pp']
            color = '#22758b' if key == SOFT else '#535f6a'
            ax.plot([low, high], [y, y], color=color, linewidth=2, alpha=.65)
            ax.scatter(value, y, color=color, zorder=3)
            ax.annotate(f"{value:+.2f} pp", (value, y), xytext=(0, -13), textcoords='offset points', ha='center',
                        color=color, fontsize=8)
        ax.axvline(0, color='#292e35', linewidth=.85, linestyle='--')
        ax.set(title=label, xlabel='Paired ratio MAPE change (pp)', yticks=range(len(chosen)),
               yticklabels=[label for _, label in chosen], ylim=(len(chosen) - .35, -.4))
        ax.spines[['left', 'right', 'top']].set_visible(False)
        ax.grid(axis='x', alpha=.2)
    fig.suptitle('Change versus calibrated UVFaceFusion with reference-mark sensitivity')
    fig.savefig(root / 'frozen-visibility-replication.png', dpi=170)


if __name__ == '__main__':
    main()
