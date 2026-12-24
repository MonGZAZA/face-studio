"""Plot full-head versus scalar-intercept target adaptation."""
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    data = Path('research-data')
    payload = json.loads((data / 'realdenseface-av256-adaptation-models.json').read_text())
    xs = [row['adaptation_subjects'] for row in payload['results']]
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=180)
    for key, label, color in [('full_mixed', 'Full mixed ridge head', '#e76f51'),
                              ('intercept_only', 'AST slopes + target intercept', '#2a9d8f')]:
        means = [row[key]['mean_mape_percent'] for row in payload['results']]
        sds = [row[key]['sd_percent'] for row in payload['results']]
        ax.errorbar(xs, means, yerr=sds, marker='o', linewidth=2, capsize=4,
                    label=label, color=color)
    ax.axhline(payload['raw_external_mape_percent'], color='#6c7a89', linestyle='--',
               linewidth=1.5, label='Raw UVFaceFusion')
    ax.set_xlabel('Labeled RealDenseFace adaptation subjects')
    ax.set_ylabel('Held-out ratio MAPE (%)')
    ax.set_xticks(xs)
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', alpha=.25)
    ax.legend(frameon=False, loc='upper right')
    fig.tight_layout()
    fig.savefig(data / 'realdenseface-av256-adaptation-models.png', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
