"""Stress-test the shape-correction capture gate on independent studio datasets."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from score_capture_appearance_router import subject_appearance

DATA = Path('research-data')
STUDIO_DATASETS = ('3dmdlab-real', '4dmaja-real', 'cafca-sample',
                   'multiface-holdout', 'multiface-expansion',
                   'multiface-fresh-v2', '3dwf-dense-capture')
DIMENSION_FEATURES = np.array([0, 1, 2, 12, 13, 14])


def generic_appearance(dataset: str, subject: str, view_count: int) -> np.ndarray:
    per_view = []
    for view in range(view_count):
        path = DATA / dataset / 'captures' / subject / f'{view}.png'
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        height, width = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        quantiles = np.percentile(gray, [5, 50, 95])
        laplacian_variance = cv2.Laplacian(gray, cv2.CV_64F).var()
        edge_fraction = float((cv2.Canny(gray, 70, 140) > 0).mean())
        per_view.append([np.log(width), np.log(height), width / height,
                         gray.mean(), gray.std(), *quantiles,
                         hsv[:, :, 1].mean(), hsv[:, :, 1].std(),
                         np.log1p(laplacian_variance), edge_fraction])
    values = np.asarray(per_view, dtype=float)
    return np.r_[values.mean(axis=0), values.std(axis=0)]


def main():
    scan_manifest = json.loads((DATA / 'realdenseface-av256-train/input-manifest.json').read_text())
    scan_ids = [str(row['subject']) for row in scan_manifest['rows']]
    scan_x = np.asarray([subject_appearance(DATA, 'realdenseface-av256-train', s) for s in scan_ids])
    output = {'protocol': 'Train balanced logistic appearance classifier on all 243 RealDenseFace train subjects plus one entire Pan Shot capture cohort; test the other Pan Shot cohort and independent studio capture datasets. Threshold 0.5 fixed. No target dataset images enter training.', 'threshold': 0.5, 'studios': {}, 'phone_folds': {}}

    studio_rows = {}
    for dataset in STUDIO_DATASETS:
        manifest_path = DATA / dataset / 'input-manifest.json'
        if not manifest_path.is_file():
            continue
        rows = json.loads(manifest_path.read_text()).get('rows', [])
        vectors, ids = [], []
        for row in rows:
            subject = str(row['subject'])
            count = len(row.get('photos', []))
            try:
                vector = (subject_appearance(DATA, dataset, subject) if count == 5
                          else generic_appearance(dataset, subject, count))
            except FileNotFoundError:
                continue
            vectors.append(vector)
            ids.append(subject)
        if vectors:
            studio_rows[dataset] = {'ids': ids, 'x': np.asarray(vectors)}

    for train_phone, test_phone in [('pan-shot-final', 'pan-shot-fresh'),
                                    ('pan-shot-fresh', 'pan-shot-final')]:
        train_manifest = json.loads((DATA / train_phone / 'input-manifest.json').read_text())
        test_manifest = json.loads((DATA / test_phone / 'input-manifest.json').read_text())
        train_ids = [str(row['subject']) for row in train_manifest['rows']]
        test_ids = [str(row['subject']) for row in test_manifest['rows']]
        train_x_phone = np.asarray([subject_appearance(DATA, train_phone, s) for s in train_ids])
        test_x_phone = np.asarray([subject_appearance(DATA, test_phone, s) for s in test_ids])
        train_x = np.concatenate((scan_x, train_x_phone))
        train_y = np.r_[np.zeros(len(scan_x), dtype=int), np.ones(len(train_x_phone), dtype=int)]
        output['phone_folds'][f'{train_phone}_to_{test_phone}'] = {}

        feature_sets = {'all': np.arange(scan_x.shape[1]),
                        'without_dimensions': np.asarray([i for i in range(scan_x.shape[1])
                                                           if i not in DIMENSION_FEATURES])}
        for feature_name, columns in feature_sets.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(
                C=0.1, class_weight='balanced', max_iter=2000, random_state=20261231))
            model.fit(train_x[:, columns], train_y)
            p_phone = model.predict_proba(test_x_phone[:, columns])[:, 1]
            output['phone_folds'][f'{train_phone}_to_{test_phone}'][feature_name] = {
                'testedSubjects': len(test_ids), 'phoneSensitivity': float(np.mean(p_phone >= 0.5)),
                'probabilityMin': float(p_phone.min()), 'probabilityMax': float(p_phone.max())}
            for dataset, values in studio_rows.items():
                p = model.predict_proba(values['x'][:, columns])[:, 1]
                output['studios'].setdefault(dataset, {}).setdefault(feature_name, []).append({
                    'trainedOnPhone': train_phone, 'subjects': len(values['ids']),
                    'phoneFalseRoutes': int(np.sum(p >= 0.5)),
                    'probabilityMin': float(p.min()), 'probabilityMax': float(p.max()),
                    'perSubject': [{'subject': s, 'probabilityPhone': float(q)}
                                   for s, q in zip(values['ids'], p, strict=True)]})

    path = DATA / 'realdenseface-shape-correction-crossdataset-gate.json'
    path.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
