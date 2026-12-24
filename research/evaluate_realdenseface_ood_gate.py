"""Evaluate an OOD fail-safe before applying the RealDenseFace shape correction."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits

from evaluate_capture_gate_crossdataset import (DATA, DIMENSION_FEATURES,
                                                STUDIO_DATASETS,
                                                generic_appearance)
from score_capture_appearance_router import subject_appearance


def read_vectors(dataset: str):
    rows = json.loads((DATA / dataset / 'input-manifest.json').read_text()).get('rows', [])
    ids, vectors = [], []
    for row in rows:
        subject = str(row['subject'])
        views = len(row.get('photos', []))
        try:
            vector = (subject_appearance(DATA, dataset, subject) if views == 5
                      else generic_appearance(dataset, subject, views))
        except FileNotFoundError:
            continue
        ids.append(subject)
        vectors.append(vector)
    return ids, np.asarray(vectors)


def distances(train: np.ndarray, samples: np.ndarray) -> np.ndarray:
    covariance = LedoitWolf().fit(train)
    delta = samples - covariance.location_
    return np.einsum('ij,jk,ik->i', delta, covariance.precision_, delta)


def main():
    train_ids, train = read_vectors('realdenseface-av256-train')
    data = {'realdenseface-av256-validation': read_vectors('realdenseface-av256-validation')}
    for dataset in (*STUDIO_DATASETS, 'pan-shot-final', 'pan-shot-fresh'):
        data[dataset] = read_vectors(dataset)

    output = {'protocol': 'One-class RealDenseFace capture-domain check using Ledoit-Wolf Mahalanobis distance on the same 24 appearance features. The OOD threshold is the 95th percentile of leave-one-subject-out distances among 243 RealDenseFace train subjects. Captures outside this threshold should retain raw FaceStudio output. This is a research routing diagnostic, not a deployed gate.', 'thresholdPercentile': 95, 'features': {}, 'subjects': len(train_ids)}
    feature_sets = {'all': np.arange(train.shape[1]),
                    'without_dimensions': np.asarray([i for i in range(train.shape[1])
                                                       if i not in DIMENSION_FEATURES])}
    with threadpool_limits(limits=1):
        for name, columns in feature_sets.items():
            x = train[:, columns]
            loo = np.empty(len(x), dtype=float)
            for i in range(len(x)):
                keep = np.arange(len(x)) != i
                loo[i] = distances(x[keep], x[i:i + 1])[0]
            threshold = float(np.quantile(loo, .95))
            results = {'threshold': threshold, 'looTrainDistanceQuantiles': {
                str(q): float(np.quantile(loo, q)) for q in (.5, .9, .95, .99)}, 'datasets': {}}
            for dataset, (ids, matrix) in data.items():
                if not len(ids):
                    continue
                score = distances(x, matrix[:, columns])
                results['datasets'][dataset] = {
                    'subjects': len(ids), 'rejectedAsOutOfDomain': int(np.sum(score > threshold)),
                    'distanceMin': float(score.min()), 'distanceMax': float(score.max()),
                    'perSubject': [{'subject': subject, 'distance': float(value),
                                    'outOfDomain': bool(value > threshold)}
                                   for subject, value in zip(ids, score, strict=True)]}
            output['features'][name] = results
    path = DATA / 'realdenseface-shape-correction-ood-gate.json'
    path.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
