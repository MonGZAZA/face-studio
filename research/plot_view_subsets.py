"""Visualize the change in ratio error at equal counts and when dropping one view."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    data = Path('research-data')
    report = json.loads((data / 'view-subset-study.json').read_text())
    captures = report['captures']
    groups = [
        ('AST-Face renders', report['ast_face']),
        ('Multiface holdout', captures['multiface-holdout']),
        ('Multiface expansion', captures['multiface-expansion']),
        ('Multiface downsampled', captures['multiface-low-resolution']),
        ('Pan Shot', captures['pan-shot']),
        ('Stirling pilot', captures['stirling-public']),
        ('CaFCA renders', captures['cafca-sample']),
        ('4DMaja pilot', captures['4dmaja-real']),
    ]
    fig, (angles, omission) = plt.subplots(1, 2, figsize=(11.8, 5.4), layout='constrained',
                                          gridspec_kw={'width_ratios': (1, 1.1)})
    labels = [name for name, _ in groups]
    positions = np.arange(len(groups))
    wide_change = [row['wide_vs_narrow_three_views']['absolute_change']['mape'] for _, row in groups]
    angles.barh(positions, wide_change, color=['#187288' if value < 0 else '#ab5535' for value in wide_change])
    angles.axvline(0, color='#242b33', linewidth=.8)
    angles.set(yticks=positions, yticklabels=labels, title='Same count, different yaw span',
               xlabel='Wide minus narrow three-view MAPE (pp)')
    angles.invert_yaxis()
    matrix = np.array([[row['paired_vs_five_views'][f'Omit view {view}']['absolute_change']['mape']
                        for view in range(5)] for _, row in groups])
    heatmap = omission.imshow(matrix, cmap='RdBu_r', vmin=-5, vmax=5, aspect='auto')
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            omission.text(j, i, f'{value:+.1f}', ha='center', va='center', fontsize=8,
                          color='white' if abs(value) > 3.4 else '#1e242a')
    omission.set(yticks=[], xticks=range(5), xlabel='Omitted view index', title='Drop one photo from the same set')
    fig.colorbar(heatmap, ax=omission, label='Four minus five MAPE (pp)', extend='both', fraction=.08)
    for ax in (angles, omission):
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(data / 'view-subset-study.png', dpi=170)


if __name__ == '__main__':
    main()
