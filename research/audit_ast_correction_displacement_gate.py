"""Audit a training-only correction-displacement abstention threshold.

The threshold is the 95th percentile of AST outer-fold prediction-to-input
RMS displacement. This script measures its AST cost and applies it unchanged
to the independent 3dMDLab transfer; scan labels are used only for reporting.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data'
OUTPUT = DATA / 'ast-correction-displacement-gate-audit.json'


def bootstrap_delta(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    delta = b - a
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, size=(20_000, len(delta)), replace=True).mean(axis=1)
    return {'meanDelta': float(delta.mean()),
            'ci95': [float(v) for v in np.quantile(draws, [.025, .975])]}


def mean_field(rows: list[dict], field: str, method: str) -> np.ndarray:
    return np.asarray([float(row[field][method]) for row in rows])


def main() -> None:
    ast = json.loads((DATA / 'five-view-mesh-benchmark.json').read_text())['rows']
    magnitude = np.asarray([row['shapeCorrectionRmsMm'] for row in ast])
    threshold = float(np.quantile(magnitude, .95))
    accept = magnitude <= threshold
    ast_fields = {
        'wholeMeshMm': ('baseline', 'vertexMm'),
        'noseRegionMm': ('baseline', 'noseRegionMm'),
        'ratioMapePercent': ('baseline', 'ratioAbsRelativeErrorPercent'),
    }
    ast_report = {'subjects': len(ast), 'acceptedCorrection': int(accept.sum()),
                  'abstainedToRaw': int((~accept).sum()), 'metrics': {}}
    for name, (source, metric) in ast_fields.items():
        raw = np.asarray([row['baseline'][metric] for row in ast])
        correction = np.asarray([row['corrected'][metric] for row in ast])
        gated = np.where(accept, correction, raw)
        ast_report['metrics'][name] = {
            'raw': float(raw.mean()), 'globalCorrection': float(correction.mean()), 'gated': float(gated.mean()),
            'gatedMinusGlobalCorrection': bootstrap_delta(correction, gated, 4461 + len(ast_report['metrics'])),
            'gatedMinusRaw': bootstrap_delta(raw, gated, 5561 + len(ast_report['metrics'])),
        }

    transfer = json.loads((DATA / '3dmdlab-face-studio-ast-shape-transfer.json').read_text())
    transfer_by_subject = {int(row['subject']): row for row in transfer['rows']}
    ext = json.loads((DATA / 'dense-benchmark' / '3dmdlab-face-studio-surface-comparison.json').read_text())
    ext_rows = ext['rows']
    ext_subjects = sorted({int(row['subject']) for row in ext_rows})
    ext_magnitudes = {}
    for subject, row in transfer_by_subject.items():
        raw = np.asarray(row['rawPositionsCm'], dtype=np.float64).reshape(-1, 3)
        corrected = np.asarray(row['correctedPositionsCm'], dtype=np.float64).reshape(-1, 3)
        ext_magnitudes[subject] = float(np.sqrt(np.mean(np.sum((corrected - raw) ** 2, axis=1))) * 10)
    ext_accept = {subject: ext_magnitudes[subject] <= threshold for subject in ext_subjects}
    raw_name = 'Face Studio'
    correction_name = 'Face Studio + AST-Face shape correction'
    ext_report = {'independentSubjects': len(ext_subjects),
                  'correctionRmsMmBySubject': {str(s): ext_magnitudes[s] for s in ext_subjects},
                  'acceptedCorrection': sum(ext_accept.values()), 'abstainedToRaw': sum(not v for v in ext_accept.values()),
                  'rawMinusGlobalCorrection': ext['pairedComparisons'][f'{correction_name} vs {raw_name}'],
                  'gatedMetrics': {}}
    for metric_name, getter in (
        ('noseSurfacePercentIwd', lambda row, method: row['surface'][method]['symmetricChamferMeanPercentIwd']),
        ('centralFaceSurfacePercentIwd', lambda row, method: row['faceSurface'][method]['symmetricChamferMeanPercentIwd']),
        ('ratioMapePercent', lambda row, method: row['ratioErrorsPercent'][method]),
    ):
        by_subject = {subject: [row for row in ext_rows if int(row['subject']) == subject] for subject in ext_subjects}
        raw_vals, corr_vals, gate_vals = [], [], []
        for subject in ext_subjects:
            rs, cs = by_subject[subject], by_subject[subject]
            raw_vals.append(float(np.mean([getter(r, raw_name) for r in rs])))
            corr_vals.append(float(np.mean([getter(r, correction_name) for r in cs])))
            gate_vals.append(raw_vals[-1] if not ext_accept[subject] else corr_vals[-1])
        ext_report['gatedMetrics'][metric_name] = {
            'raw': float(np.mean(raw_vals)), 'globalCorrection': float(np.mean(corr_vals)),
            'gated': float(np.mean(gate_vals)),
            'gatedMinusRaw': bootstrap_delta(np.asarray(raw_vals), np.asarray(gate_vals), 6671 + len(ext_report['gatedMetrics'])),
        }
    result = {'thresholdRule': 'AST outer-fold shape-correction RMS displacement p95; gate correction only at or below threshold',
              'thresholdMm': threshold, 'astHeldOut': ast_report, 'external3dMDLab': ext_report,
              'limitation': 'Exploratory support diagnostic based on four external people; the threshold is not independently calibrated for broader phone populations.'}
    OUTPUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
