"""Plot comparable changes after separating the learned geometry and calibration."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from score_panshot_benchmark import REGIONAL
from score_regional_shrinkage import GEOMETRY_ONLY, LEARNED, ROBUST, SCALE_ONLY
from score_view_subsets import read


def main():
    data = Path('research-data')
    report = read(data / 'regional-shrinkage-results.json')['external']
    cohorts = (('native_multiface_v1', 'Native Multiface'), ('multiface-low-resolution', 'Same photos downsampled'),
               ('multiface-four-views', 'Same identities, four photos'), ('multiface-fresh-v2', 'Fresh Multiface v2'),
               ('pan-shot-fresh', 'Fresh Pan Shot'), ('stirling-public', 'Stirling pilot'),
               ('4dmaja-real', '4DMaja pilot'), ('pixelface-public', 'Pixel-Face pilot, three photos'),
               ('cafca-sample', 'CaFCA renders'))
    methods = ((REGIONAL, 'Previous regional fit'), (LEARNED, 'Blend fit to one reference'),
               (ROBUST, 'Blend fit to three references'), (GEOMETRY_ONLY, 'New fit, original calibration'),
               (SCALE_ONLY, 'New calibration only'))
    errors = np.array([[report[name]['metrics'][key]['absolute_change']['mape'] for key, _ in methods]
                       for name, _ in cohorts])
    fig, ax = plt.subplots(figsize=(10.5, 5.2), layout='constrained')
    plot = ax.imshow(errors, cmap='RdBu_r', norm=TwoSlopeNorm(vmin=-3, vcenter=0, vmax=4), aspect='auto')
    for (row, col), value in np.ndenumerate(errors):
        ax.text(col, row, f'{value:+.2f}', ha='center', va='center',
                color='white' if value < -2.0 or value > 3.2 else '#283441')
    ax.set(yticks=range(len(cohorts)), yticklabels=[label for _, label in cohorts],
           xticks=range(len(methods)), xticklabels=[label for _, label in methods],
           title='Facial ratio error relative to calibrated UVFaceFusion')
    ax.tick_params(axis='x', labelrotation=16)
    fig.colorbar(plot, ax=ax, label='Mean absolute percentage error change (pp)', extend='both')
    fig.savefig(data / 'regional-shrinkage-comparison.png', dpi=175)


if __name__ == '__main__':
    main()
