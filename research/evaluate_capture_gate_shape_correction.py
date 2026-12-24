"""Leave-one-Pan-Shot-cohort-out evaluation of a label-free gate for the shape correction."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from score_capture_appearance_router import subject_appearance

DATA = Path('research-data')
THRESHOLD = 0.5
C = 0.1


def mape(prediction, truth):
    return float(np.mean(np.abs(np.asarray(prediction) / np.asarray(truth) - 1) * 100))


def paired_ci(delta, seed):
    rng = np.random.default_rng(seed)
    samples = rng.choice(delta, size=(50_000, len(delta)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(samples, [.025, .975])]


def capture_ids(dataset):
    manifest = json.loads((DATA / dataset / 'input-manifest.json').read_text())
    return [str(row['subject']) for row in manifest['rows']]


def main():
    train_ids = capture_ids('realdenseface-av256-train')
    val_ids = capture_ids('realdenseface-av256-validation')
    scan_x = np.asarray([subject_appearance(DATA, 'realdenseface-av256-train', subject) for subject in train_ids])
    val_x = np.asarray([subject_appearance(DATA, 'realdenseface-av256-validation', subject) for subject in val_ids])
    shape_score = json.loads((DATA / 'realdenseface-shape-correction-surface-score.json').read_text())
    surface_by_subject = {str(row['subject']): row for row in shape_score['rows']}
    phone_transfer = json.loads((DATA / 'realdenseface-shape-correction-panshot-transfer.json').read_text())['datasets']
    output = {'protocol': 'Binary appearance classifier, C=0.1 and threshold 0.5 fixed before the transfer test. Each direction trains on all RealDenseFace train captures plus one entire Pan Shot cohort; the other Pan Shot cohort and 13 RealDenseFace validation captures are held out. The gate selects raw FaceStudio when P(phone)>=0.5 and RealDenseFace-trained correction otherwise.', 'threshold': THRESHOLD, 'folds': {}}
    for train_phone, test_phone in [('pan-shot-final', 'pan-shot-fresh'), ('pan-shot-fresh', 'pan-shot-final')]:
        train_phone_ids = capture_ids(train_phone)
        phone_rows = {str(row['subject']): row for row in phone_transfer[test_phone]['rows']}
        test_phone_ids = [subject for subject in capture_ids(test_phone) if subject in phone_rows]
        phone_x = np.asarray([subject_appearance(DATA, train_phone, subject) for subject in train_phone_ids])
        test_phone_x = np.asarray([subject_appearance(DATA, test_phone, subject) for subject in test_phone_ids])
        train_x = np.concatenate((scan_x, phone_x))
        train_y = np.r_[np.zeros(len(scan_x), dtype=int), np.ones(len(phone_x), dtype=int)]
        classifier = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight='balanced', max_iter=2000, random_state=20261231))
        classifier.fit(train_x, train_y)
        p_phone_test = classifier.predict_proba(test_phone_x)[:, 1]
        p_phone_val = classifier.predict_proba(val_x)[:, 1]
        phone_labels = (p_phone_test >= THRESHOLD).astype(int)
        studio_labels = (p_phone_val >= THRESHOLD).astype(int)

        phone_raw = np.asarray([phone_rows[s]['rawRatio'] for s in test_phone_ids])
        phone_corrected = np.asarray([phone_rows[s]['correctedRatio'] for s in test_phone_ids])
        phone_truth = np.asarray([phone_rows[s]['reference'] for s in test_phone_ids])
        phone_routed = np.where(phone_labels == 1, phone_raw, phone_corrected)

        val_refs = json.loads((DATA / 'realdenseface-av256-validation/reference-ratios.json').read_text())['subjects']
        app_replay = json.loads((DATA / 'realdenseface-av256-validation/face-studio-replay.json').read_text())['rows']
        app_by_subject = {str(row['subject']): row['ratio'] for row in app_replay if row.get('ratio') is not None}
        common = [s for s in val_ids if s in surface_by_subject and s in val_refs and s in app_by_subject]
        val_raw_surface = np.asarray([surface_by_subject[s]['raw']['surface']['mean_mm'] for s in common])
        val_corrected_surface = np.asarray([surface_by_subject[s]['correction']['surface']['mean_mm'] for s in common])
        val_routed_surface = np.where(studio_labels[[val_ids.index(s) for s in common]] == 1, val_raw_surface, val_corrected_surface)
        val_truth = np.asarray([val_refs[s]['ratio'] for s in common])
        val_raw_ratio = np.asarray([surface_by_subject[s]['raw']['ratio'] for s in common])
        val_corrected_ratio = np.asarray([surface_by_subject[s]['correction']['ratio'] for s in common])
        val_routed_ratio = np.where(studio_labels[[val_ids.index(s) for s in common]] == 1, val_raw_ratio, val_corrected_ratio)
        output['folds'][f'{train_phone}_to_{test_phone}'] = {
            'classifierTrainingSubjects': {'studio': len(scan_x), 'phone': len(phone_x)},
            'heldOutPhone': {'subjects': len(test_phone_ids), 'phoneSensitivity': float(phone_labels.mean()),
                             'probabilityMin': float(p_phone_test.min()), 'probabilityMax': float(p_phone_test.max()),
                             'rawMapePercent': mape(phone_raw, phone_truth),
                             'ungatedCorrectionMapePercent': mape(phone_corrected, phone_truth),
                             'gatedMapePercent': mape(phone_routed, phone_truth),
                             'gatedMinusRawMapePp': float(mape(phone_routed, phone_truth) - mape(phone_raw, phone_truth)),
                             'gatedSubjectsUsingCorrection': int(np.sum(phone_labels == 0))},
            'heldOutStudioValidation': {'subjects': len(common), 'studioSpecificity': float(np.mean(studio_labels[[val_ids.index(s) for s in common]] == 0)),
                                        'probabilityMin': float(p_phone_val.min()), 'probabilityMax': float(p_phone_val.max()),
                                        'rawSurfaceErrorMm': float(val_raw_surface.mean()),
                                        'correctionSurfaceErrorMm': float(val_corrected_surface.mean()),
                                        'gatedSurfaceErrorMm': float(val_routed_surface.mean()),
                                        'gatedRatioMapePercent': mape(val_routed_ratio, val_truth),
                                        'correctionRatioMapePercent': mape(val_corrected_ratio, val_truth)},
        }
    output_path = DATA / 'realdenseface-shape-correction-domain-gate.json'
    output_path.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
