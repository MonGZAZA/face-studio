"""Visualize matched errors from the different Face Studio reconstruction paths."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from score_multiface_low_resolution import APP
from score_production_baseline import PRODUCTION
from score_view_subsets import read


def main():
    data = Path('research-data')
    results = read(data / 'production-baseline-validation.json')
    columns = (('ast-face', 'AST-Face renders'), ('all-pan-shot', 'All Pan Shot'),
               ('multiface-low-resolution', 'Low-resolution Multiface'), ('multiface-fresh-v2', 'Multiface v2, wide'),
               ('multiface-v2-narrow', 'Multiface v2, narrow'))
    fig, ax = plt.subplots(figsize=(10.5, 4.8), layout='constrained')
    keys = (APP, *PRODUCTION)
    labels = ('Fixed 35 cm replay', 'Single photo upload', 'Five photos, upload settings', 'Five photos, scan settings')
    colors = ('#8d96a1', '#2e7b86', '#de8753', '#5370a7')
    positions = np.arange(len(columns))
    for j, (name, label, color) in enumerate(zip(keys, labels, colors, strict=True)):
        values = [results[key]['common_with_all_production_paths']['mape'][name] for key, _ in columns]
        bars = ax.bar(positions + (j - 1.5) * .19, values, width=.18, label=label, color=color)
        ax.bar_label(bars, fmt='%.1f', fontsize=8, padding=3)
    ax.set(ylabel='Mean absolute ratio error (%)',
           title='Face Studio reconstruction settings on matched photo sets',
           xticks=positions,
           xticklabels=[f"{label}\n{results[key]['common_with_all_production_paths']['evaluated']} matched"
                        for key, label in columns], ylim=(0, 21.5))
    ax.legend(ncol=2, frameon=False, loc='upper center')
    ax.spines[['right', 'top']].set_visible(False)
    ax.grid(axis='y', alpha=.2)
    fig.savefig(data / 'production-baseline-comparison.png', dpi=170)


if __name__ == '__main__':
    main()
