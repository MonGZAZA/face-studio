"""Audit distinct original RGB sources behind W154's synthetic trajectory slots."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
RESULT = OUT / 'agent2_w154_geometry_linked_selector_evaluation_result.json'
AUDIT = OUT / 'agent2_w154_source_view_support_audit.json'
DATA = ROOT / 'agent2_wave5_rdf232_data'


def summarize(values):
    hist = Counter(values)
    return {
        'subjects': len(values),
        'meanDistinctOriginalSources': sum(values) / len(values),
        'subjectsWithFiveDistinctSources': sum(v == 5 for v in values),
        'fractionWithFiveDistinctSources': sum(v == 5 for v in values) / len(values),
        'histogramDistinctSources': {str(k): hist.get(k, 0) for k in range(1, 6)},
    }


def main():
    result = json.loads(RESULT.read_text())
    trajectories = json.loads((DATA / 'trajectory_paths.json').read_text())
    subject_rows = result['perSubjectMetrics']
    arms = {'uniform': [], 'facility': [], 'facilityNull': []}
    per_subject = []
    for row in subject_rows:
        sid = int(row['subject'])
        trajectory = trajectories[str(sid)]
        chosen = {
            'uniform': row['support']['selectedT'],
            'facility': row['support']['facilitySelectedT'],
            'facilityNull': row['support']['facilityNullSelectedT'],
        }
        counts = {}
        for arm, times in chosen.items():
            if len(times) != 5 or len(set(times)) != 5:
                raise RuntimeError(f'{sid} {arm}: expected five distinct selected trajectory slots')
            distinct = len({int(trajectory[int(t)]) for t in times})
            arms[arm].append(distinct)
            counts[arm] = distinct
        per_subject.append({'subject': sid, **counts})
    audit = {
        'experiment': 'agent2_w154_source_view_support_audit',
        'source': 'existing W5 trajectory_paths.json; no image or scan data opened',
        'subjects': len(subject_rows),
        'selectedSlotsPerArm': 5,
        'arms': {name: summarize(values) for name, values in arms.items()},
        'perSubjectDistinctOriginalSourceCounts': per_subject,
        'claimBoundary': 'Synthetic repeated-photo trajectories: five selected temporal slots do not necessarily mean five distinct original photographs or camera views.',
    }
    AUDIT.write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n')
    print(json.dumps(audit, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
