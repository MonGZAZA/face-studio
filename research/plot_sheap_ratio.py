"""Plot paired ratio-error differences against calibrated UVFaceFusion."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

from score_cross_dataset_ratios import CALIBRATED, VGG
from score_regional_shrinkage import GEOMETRY_ONLY
from score_sheap_ratio import FIRST, FIVE


def main():
    data = Path('research-data')
    report = json.loads((data / 'sheap-ratio-comparison.json').read_text())
    cohorts = {'ast': 'AST-Face renders', 'native_multiface': 'Native Multiface', 'pan_shot': 'Pan Shot phone photos'}
    labels = {FIVE + CALIBRATED: 'SHeaP, five views, calibrated',
              FIRST + CALIBRATED: 'SHeaP, first view, calibrated',
              GEOMETRY_ONLY: 'UV + two local corrections',
              VGG: 'VGGTFace, raw'}
    panels = [(key, label) for key, label in cohorts.items() if key in report]
    figure, axes = plt.subplots(len(panels), 1, figsize=(9.3, 2.65 * len(panels) + .75), squeeze=False,
                                layout='constrained')
    for axis, (key, title) in zip(axes[:, 0], panels, strict=True):
        table = report[key]['comparisons_vs_calibrated_uv' if key == 'ast' else 'vs_uv']
        axis.axvline(0, color='#5b6575', linewidth=1)
        axis.grid(axis='x', alpha=.25)
        axis.set_title(title, loc='left', fontsize=12, fontweight='bold')
        axis.set_xlabel('Change in ratio MAPE (percentage points)')
        ticks = []
        for position, (method, label) in enumerate(labels.items()):
            if method not in table:
                ticks.append(label)
                continue
            stats = table[method]
            value = stats['absolute_change']['mape']
            low, high = stats['mape_difference_ci95_pp']
            count = len(stats.get('matched_subjects', report[key].get('common_subjects', [])))
            axis.hlines(position, low, high, linewidth=2, color='#1b6578')
            axis.scatter(value, position, color='#1b6578', zorder=3)
            ticks.append(f'{label} ({count})')
        axis.set_yticks(range(len(labels)), ticks)
        axis.set_ylim(len(labels) - .4, -.6)
        axis.spines[['top', 'right', 'left']].set_visible(False)
    figure.suptitle('Paired ratio error versus calibrated UVFaceFusion\n'
                    'Dots show mean differences and lines show 95% subject-bootstrap intervals', x=.02, ha='left')
    figure.savefig(data / 'sheap-ratio-comparison.png', dpi=160)


if __name__ == '__main__':
    main()
