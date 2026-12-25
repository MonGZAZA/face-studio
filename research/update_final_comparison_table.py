"""Append the latest verified graph-refiner results to the final comparison table."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data'

def row(method, source, dataset, subjects, mape, original):
    return {'method': method, 'source': source, 'dataset': dataset, 'subjects': subjects,
            'mape_percent': mape, 'median_percent': None, 'p90_percent': None,
            'absolute_difference_vs_original_pp': mape - original,
            'relative_difference_vs_original_percent': (mape / original - 1) * 100,
            'runtime_seconds_total': None, 'runtime_seconds_per_subject': None}

def main():
    path = DATA / 'final-comparison-table.json'; table = json.loads(path.read_text())
    rows = [r for r in table['rows'] if r['method'] not in {
        'Face Studio + AST-trained graph refiner (7-fold CV)',
        'RealDense-trained graph refiner transfer (4DMaja diagnostic)',
    }]
    ast = json.loads((DATA / 'ast-face-graph-refiner-cv.json').read_text())
    rows.append(row('Face Studio + AST-trained graph refiner (7-fold CV)',
                    'AST-trained graph residual; subject-disjoint folds', 'AST-Face',
                    ast['subjects'], ast['graphRefined']['ratioApePercent'], 14.214126872794543))
    maja = json.loads((DATA / '4dmaja-real' / 'graph-refiner-transfer.json').read_text())
    rows.append(row('RealDense-trained graph refiner transfer (4DMaja diagnostic)',
                    'Frozen RealDenseFace checkpoint; no 4DMaja fitting', '4DMaja real',
                    maja['subjects'], maja['graphApePercent'], maja['rawApePercent']))
    table['rows'] = rows
    table['last_updated'] = 'AST graph CV and 4DMaja transfer added after execution'
    path.write_text(json.dumps(table, indent=2) + '\n')
    print(path)

if __name__ == '__main__': main()
