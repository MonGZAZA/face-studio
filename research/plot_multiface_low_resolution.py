"""Plot paired errors for the same Multiface identities at two input resolutions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from prepare_multiface_low_resolution import CONDITION
from score_cross_dataset_ratios import UV_BASE, VGG
from score_multiface_low_resolution import APP, CONTROL
from score_panshot_benchmark import REGIONAL


def main():
    directory = Path('research-data') / CONDITION
    report = json.loads((directory / 'ratio-results.json').read_text())
    labels = [(APP, 'Face Studio'), (UV_BASE, 'Raw UVFaceFusion'), (CONTROL, 'Calibrated UVFaceFusion'),
              (REGIONAL, 'Regional fit'), (VGG, 'VGGTFace')]
    fig, ax = plt.subplots(figsize=(8.8, 4.1), layout='constrained')
    for y, (method, label) in enumerate(labels):
        row = report['resolution_effect'][method]
        native, reduced = row['baseline']['mape'], row['method']['mape']
        ax.plot([native, reduced], [y, y], color='#b7c3cc', linewidth=2, zorder=1)
        ax.scatter(native, y, color='#187288', zorder=2, label='Native photos' if y == 0 else None)
        ax.scatter(reduced, y, color='#ab5535', marker='D', zorder=2, label='Downsampled photos' if y == 0 else None)
        ax.text(max(native, reduced) + .65, y, f"{len(row['matched_subjects'])} paired", va='center',
                fontsize=8, color='#3d4d5a')
    ax.set(yticks=range(len(labels)), yticklabels=[label for _, label in labels],
           xlim=(-.1, 29), xlabel='Mean absolute percentage error',
           title='The same five Multiface poses at two image resolutions')
    ax.invert_yaxis()
    ax.legend(loc='upper right', frameon=False)
    ax.spines[['left', 'right', 'top']].set_visible(False)
    ax.grid(axis='x', alpha=.2)
    fig.savefig(directory / 'paired-resolution-error.png', dpi=170)


if __name__ == '__main__':
    main()
