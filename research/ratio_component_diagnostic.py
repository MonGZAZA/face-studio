"""Separate nasal-width and inner-eye-distance error using the frozen replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from ratio_experiment import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    args = parser.parse_args()
    data = args.data
    manifest = json.loads((data / 'ast-face-five-photo-ratio-baseline.json').read_text())
    analysis = json.loads((data / 'ratio-comparison/results.json').read_text())
    rows = manifest['rows']
    subjects = [row['subject'] for row in rows]
    indices = {subject: index for index, subject in enumerate(subjects)}
    components = ['noseWidthMm', 'innerEyeDistanceMm']
    predicted = np.array([[row['predicted'][name] for name in components] for row in rows])
    reference = np.array([[row['reference'][name] for name in components] for row in rows])
    estimated_log = np.log(predicted)
    reference_log = np.log(reference)

    def ratios(widths):
        return widths[:, 0] / widths[:, 1]

    truth = ratios(reference)
    result = {
        'original': metrics(ratios(predicted), truth),
        'replace_nose_with_reference_oracle': metrics(reference[:, 0] / predicted[:, 1], truth),
        'replace_eyes_with_reference_oracle': metrics(predicted[:, 0] / reference[:, 1], truth),
    }
    relative_error = 100 * (predicted / reference - 1)
    corrections = {name: np.empty(len(rows)) for name in ['nose_multiplier', 'eye_multiplier', 'both_multipliers', 'two_width_ridge']}
    for ids in analysis['folds']:
        test = [indices[subject] for subject in ids]
        train = sorted(set(range(len(rows))) - set(test))
        shift = np.median(reference_log[train] - estimated_log[train], axis=0)
        corrections['nose_multiplier'][test] = ratios(predicted[test] * np.exp([shift[0], 0]))
        corrections['eye_multiplier'][test] = ratios(predicted[test] * np.exp([0, shift[1]]))
        corrections['both_multipliers'][test] = ratios(predicted[test] * np.exp(shift))

        # Two components share a global scale. Learn the signed log-ratio residual
        # from log ratio and log geometric mean, with a fixed ridge penalty.
        coordinates = np.column_stack((estimated_log[:, 0] - estimated_log[:, 1], estimated_log.mean(axis=1)))
        center = coordinates[train].mean(axis=0)
        scale = coordinates[train].std(axis=0).clip(1e-5)
        design = np.column_stack((np.ones(len(rows)), (coordinates - center) / scale))
        error = np.log(truth) - coordinates[:, 0]
        x = design[train]
        coefficients = np.linalg.solve(x.T @ x + np.diag([0, 10, 10]), x.T @ error[train])
        corrections['two_width_ridge'][test] = np.exp(coordinates[test, 0] + design[test] @ coefficients)
    result.update({name: metrics(values, truth) for name, values in corrections.items()})
    report = {'cohort': len(rows), 'component_mean_signed_error_percent': dict(zip(components, relative_error.mean(axis=0).tolist(), strict=True)),
              'component_mape': dict(zip(components, np.abs(relative_error).mean(axis=0).tolist(), strict=True)),
              'metrics': result, 'oracle_warning': 'Reference substitution is a diagnostic and is not an inference method.'}
    output = data / 'ratio-comparison/component-diagnostic.json'
    output.write_text(json.dumps(report, indent=2) + '\n')
    labels = ['Current ratio', 'Nose-only calibration', 'Eye-only calibration', 'Both widths calibrated',
              'Reference nose width*', 'Reference eye distance*']
    keys = ['original', 'nose_multiplier', 'eye_multiplier', 'both_multipliers',
            'replace_nose_with_reference_oracle', 'replace_eyes_with_reference_oracle']
    values = [result[key]['mape'] for key in keys]
    fig, ax = plt.subplots(figsize=(8.3, 4.2), layout='constrained')
    bars = ax.barh(labels, values, color=['#525b61', '#38737c', '#247867', '#38737c', '#b17b43', '#b17b43'])
    ax.bar_label(bars, fmt='%.2f%%', padding=4)
    ax.set_xlim(0, max(values) + 2.3)
    ax.invert_yaxis()
    ax.set_title('Which facial distance drives the ratio error?')
    ax.set_xlabel('Mean absolute relative ratio error on 97 AST-Face subjects\n*Uses the reference value as a diagnostic')
    ax.spines[['right', 'top']].set_visible(False)
    fig.savefig(output.with_suffix('.png'), dpi=180)
    plt.close(fig)
    print(json.dumps({key: round(value['mape'], 3) for key, value in result.items()}, indent=2))


if __name__ == '__main__':
    main()
