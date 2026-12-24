"""Plot the matched phone-photo estimates against uncertain Kinect references."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

from score_panshot_benchmark import REGIONAL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, default=Path('research-data/pan-shot'))
    capture = parser.parse_args().capture
    report = json.loads((capture / 'ratio-results.json').read_text())
    cases = [(i, row) for i, row in report['subjects'].items() if 'ratio' in row['reference']]
    if not cases:
        raise ValueError('The reference did not yield any usable subject measurements')
    targets = np.array([row['reference']['ratio'] for _, row in cases])
    low, high = np.array([row['reference']['ratio_interval'] for _, row in cases]).T
    y = np.arange(len(cases))
    fig, ax = plt.subplots(figsize=(9.5, 4.8), layout='constrained')
    ax.errorbar(targets, y, xerr=[targets - low, high - targets], fmt='o',
                color='#617586', alpha=.66, linewidth=2, capsize=3, label='Approximate Kinect reference and sensitivity')
    methods = (
        ('Original Face Studio', 'Original Face Studio', '#634a8e'),
        ('UVFaceFusion + AST-Face calibration', 'Calibrated UVFaceFusion', '#23798e'),
        (REGIONAL, 'Regional fit', '#aa522d'),
        ('VGGTFace', 'VGGTFace', '#3e794c'),
    )
    for offset, (key, label, color) in zip((-.22, -.10, .10, .22), methods, strict=True):
        positions = [(i, row['predictions'][key]) for i, (_, row) in enumerate(cases) if key in row['predictions']]
        if positions:
            indices, values = np.asarray(positions).T
            ax.scatter(values, indices + offset, color=color, s=28, label=label, zorder=3)
    ax.set(xscale='log', yticks=y, yticklabels=[f'Subject {int(i):02d}' for i, _ in cases],
           xlabel='Nose width / inner-eye distance', title='Pan Shot real phone photographs')
    ax.set_xticks([.5, .75, 1., 1.5, 2., 3., 4.], labels=['0.5', '0.75', '1', '1.5', '2', '3', '4'])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.2)
    ax.spines[['left', 'top', 'right']].set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.17), ncol=2, fontsize=8, frameon=False)
    fig.savefig(capture / 'ratio-reference-sensitivity.png', dpi=170)


if __name__ == '__main__':
    main()
