"""Plot matched ratio errors and physical component errors for regional view weights."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from score_panshot_benchmark import REGIONAL
from score_nasal_weight_terms import SOFT, VISIBILITY
from score_view_reliability import BOTH, CONTROL, EYES_WEIGHTED, NOSE
from score_view_subsets import read


def main():
    data = Path('research-data')
    external = read(data / 'regional-view-reliability-external.json')
    combined = read(data / 'regional-view-reliability-summary.json')['native_multiface']
    ablation = read(data / 'nasal-weight-terms.json')
    groups = [('Native Multiface', combined['metrics'], ablation['Native Multiface']),
              ('Downsampled Multiface', external['multiface-low-resolution']['study'], ablation['multiface-low-resolution']),
              ('Pan Shot', external['pan-shot']['study'], ablation['pan-shot']),
              ('Stirling pilot', external['stirling-public']['study'], ablation['stirling-public']),
              ('4DMaja pilot', external['4dmaja-real']['study'], ablation['4dmaja-real'])]
    keys = [(CONTROL, 'Calibrated UVFaceFusion'), (REGIONAL, 'Previous regional fit'), (NOSE, 'Nasal weights'),
            (EYES_WEIGHTED, 'Eye weights'), (BOTH, 'Both weights'), (VISIBILITY, 'Hard visibility'),
            (SOFT, 'Soft visibility')]
    fig, (ratios, widths) = plt.subplots(1, 2, figsize=(14, 5.8), layout='constrained',
                                         gridspec_kw={'width_ratios': (1.4, 1)})
    matrix = np.array([[(details[method]['vs_calibrated_uv'] if method in details else
                         terms['metrics'][method][CONTROL])['absolute_change']['mape']
                        for method, _ in keys[1:]] for _, details, terms in groups])
    heatmap = ratios.imshow(matrix, cmap='RdBu_r', vmin=-3, vmax=3, aspect='auto')
    for i, group in enumerate(matrix):
        for j, value in enumerate(group):
            ratios.text(j, i, f'{value:+.2f}', ha='center', va='center',
                        color='white' if abs(value) > 2.1 else '#26313b')
    ratios.set(yticks=range(len(groups)), yticklabels=[name for name, _, _ in groups],
               xticks=range(len(keys) - 1), xticklabels=[label for _, label in keys[1:]],
               title='Change versus calibrated UVFaceFusion')
    ratios.tick_params(axis='x', labelrotation=20)
    fig.colorbar(heatmap, ax=ratios, label='Ratio MAPE change (pp)', extend='both', fraction=.078)
    width_results = combined['width_mae_mm']
    for key in (VISIBILITY, SOFT):
        nasal_mae = np.mean([r['nasal_absolute_mm'][key] for r in ablation['Native Multiface']['subjects'].values()])
        width_results[key] = [nasal_mae, width_results[REGIONAL][1]]
    for i, (key, name) in enumerate(keys):
        nose, eye = width_results[key]
        widths.scatter(nose, i - .13, color='#19828e', label='Nose width' if not i else None)
        widths.scatter(eye, i + .13, color='#a95032', marker='D', label='Inner-eye distance' if not i else None)
    widths.set(yticks=range(len(keys)), yticklabels=['UVFaceFusion mesh', *[label for _, label in keys[1:]]],
               xlabel='Mean absolute width error (mm, rig scale)', title='Native Multiface component errors')
    widths.invert_yaxis()
    widths.grid(axis='x', alpha=.24)
    widths.legend(loc='lower right', frameon=False)
    widths.spines[['left', 'right', 'top']].set_visible(False)
    fig.savefig(data / 'regional-view-reliability.png', dpi=170)


if __name__ == '__main__':
    main()
