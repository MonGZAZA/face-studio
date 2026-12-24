"""Show reference-sensitive ratio comparisons on all native Multiface and Pan Shot."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from score_frozen_shrinkage import UV_CONTROL
from score_multiface_low_resolution import APP
from score_panshot_benchmark import REGIONAL
from score_regional_shrinkage import GEOMETRY_ONLY, ROBUST
from score_view_subsets import read


def main():
    data = Path('research-data')
    pan = read(data / 'pan-shot-all-frozen-results.json')['vs_calibrated_uv']
    rig = read(data / 'native-multiface-all-frozen-results.json')['comparison_vs_calibrated_uv']
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), sharey=True, sharex=True, layout='constrained')
    options = ((APP, 'Face Studio fixed-distance replay'), (REGIONAL, 'Previous regional fit'),
               (ROBUST, 'Quarter correction with fitted scalar'),
               (GEOMETRY_ONLY, 'Quarter correction with original scalar'))
    for ax, (title, results) in zip(axes, (('Pan Shot phone photographs', pan), ('Native Multiface rig photographs', rig)), strict=True):
        ax.axvline(0, color='#30363e', linewidth=.9, linestyle='--')
        for i, (name, label) in enumerate(options):
            x = results[name]
            error = x['absolute_change']['mape']
            low, high = x['reference_perturbation_delta_pp']
            color = '#22758b' if name == ROBUST else '#576877'
            ax.plot([low, high], [i, i], color=color, alpha=.70, linewidth=2)
            ax.scatter(error, i, color=color, s=31, zorder=3)
            ax.annotate(f"{error:+.2f}, n={len(x['matched_subjects'])}", (error, i), xytext=(0, -13),
                        textcoords='offset points', ha='center', color=color, fontsize=8)
        ax.set(title=title, xlabel='Change in ratio MAPE (percentage points)',
               yticks=range(len(options)), yticklabels=[label for _, label in options], ylim=(3.55, -.35))
        ax.grid(axis='x', alpha=.20)
        ax.spines[['left', 'right', 'top']].set_visible(False)
    fig.suptitle('Against calibrated UVFaceFusion · ranges from reference-mark perturbations')
    fig.savefig(data / 'external-validation-summary.png', dpi=175)


if __name__ == '__main__':
    main()
