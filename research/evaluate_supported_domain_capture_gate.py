"""Evaluate a conservative correction gate trained on supported studio domains."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluate_capture_gate_crossdataset import (DATA, DIMENSION_FEATURES,
                                                generic_appearance)
from score_capture_appearance_router import subject_appearance

MULTIFACE = ('multiface-holdout', 'multiface-expansion', 'multiface-fresh-v2')
UNKNOWN_STUDIO = ('3dmdlab-real', '4dmaja-real', 'cafca-sample',
                  '3dwf-dense-capture')
PHONES = ('pan-shot-final', 'pan-shot-fresh')


def load_capture_vectors(dataset: str):
    manifest = json.loads((DATA / dataset / 'input-manifest.json').read_text(encoding='utf-8'))
    ids, vectors = [], []
    for row in manifest['rows']:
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


def mahalanobis(train: np.ndarray, samples: np.ndarray) -> np.ndarray:
    model = LedoitWolf().fit(train)
    delta = samples - model.location_
    return np.einsum('ij,jk,ik->i', delta, model.precision_, delta)


def ood_threshold(train: np.ndarray) -> float:
    loo = np.empty(len(train), dtype=float)
    for i in range(len(train)):
        keep = np.arange(len(train)) != i
        loo[i] = mahalanobis(train[keep], train[i:i + 1])[0]
    return float(np.quantile(loo, .95))


def main():
    _, real_train = load_capture_vectors('realdenseface-av256-train')
    real_val_ids, real_validation = load_capture_vectors('realdenseface-av256-validation')
    multiface = {name: load_capture_vectors(name) for name in MULTIFACE}
    phones = {name: load_capture_vectors(name) for name in PHONES}
    unknown = {name: load_capture_vectors(name) for name in UNKNOWN_STUDIO}
    output = {
        'protocol': 'Eligibility requires both P(phone)<0.5 from a balanced logistic classifier and Mahalanobis distance within the 95th percentile of leave-one-subject-out support-domain distances. Each fold holds out an entire Multiface cohort and one Pan Shot cohort. Train support includes all 243 RealDenseFace train identities plus the other two Multiface cohorts. No validation or held-out cohort images enter fitting.',
        'thresholds': {'phoneProbability': 0.5, 'supportDistancePercentile': 95},
        'folds': {},
    }

    with threadpool_limits(limits=1):
        for train_phone in PHONES:
            test_phone = next(name for name in PHONES if name != train_phone)
            phone_train_ids, phone_train = phones[train_phone]
            phone_test_ids, phone_test = phones[test_phone]
            for held_multiface in MULTIFACE:
                support_sets = [('realdenseface-av256-train', real_train)] + [
                    (name, vectors) for name, (_, vectors) in multiface.items() if name != held_multiface]
                support_x = np.concatenate([vectors for _, vectors in support_sets])
                support_subjects = len(real_train) + sum(len(ids) for name, (ids, _) in multiface.items()
                                                         if name != held_multiface)
                train_x = np.concatenate((support_x, phone_train))
                labels = np.r_[np.zeros(len(support_x), dtype=int), np.ones(len(phone_train), dtype=int)]
                support_domains = {'realdenseface': real_train}
                support_domains['multiface'] = np.concatenate([
                    vectors for name, (_, vectors) in multiface.items() if name != held_multiface])
                key = f'{train_phone}_support_except_{held_multiface}'
                output['folds'][key] = {
                    'trainingSubjects': {'supported': support_subjects, 'phone': len(phone_train_ids)},
                    'heldOut': {},
                }
                for feature_name, columns in {
                    'all': np.arange(support_x.shape[1]),
                    'without_dimensions': np.asarray([i for i in range(support_x.shape[1])
                                                       if i not in DIMENSION_FEATURES]),
                }.items():
                    support = support_x[:, columns]
                    thresholds = {name: ood_threshold(matrix[:, columns])
                                  for name, matrix in support_domains.items()}
                    classifier = make_pipeline(StandardScaler(), LogisticRegression(
                        C=0.1, class_weight='balanced', max_iter=2000, random_state=20261231))
                    classifier.fit(train_x[:, columns], labels)
                    eval_sets = {'heldout_phone': (test_phone, phone_test_ids, phone_test),
                                 'heldout_multiface': (held_multiface, *multiface[held_multiface]),
                                 'realdenseface_validation': ('realdenseface-av256-validation', real_val_ids,
                                                              real_validation)}
                    eval_sets.update({name: (name, *values) for name, values in unknown.items()})
                    for key_name, (source, ids, matrix) in eval_sets.items():
                        x = matrix[:, columns]
                        probability = classifier.predict_proba(x)[:, 1]
                        domain_distances = {name: mahalanobis(domain[:, columns], x)
                                            for name, domain in support_domains.items()}
                        domain_accepts = {name: domain_distances[name] <= thresholds[name]
                                          for name in support_domains}
                        distance_accept = np.any(np.column_stack(list(domain_accepts.values())), axis=1)
                        accept = (probability < 0.5) & distance_accept
                        output['folds'][f'{train_phone}_support_except_{held_multiface}'].setdefault(
                            feature_name, {})[key_name] = {
                                'sourceDataset': source, 'subjects': len(ids),
                                'classifierSaysPhone': int(np.sum(probability >= 0.5)),
                                'supportDistanceAccepts': int(np.sum(distance_accept)),
                                'combinedGateAcceptsCorrection': int(np.sum(accept)),
                                'probabilityPhoneMin': float(probability.min()),
                                'probabilityPhoneMax': float(probability.max()),
                                'oodDistanceThresholds': thresholds,
                                'oodDistanceMaxByDomain': {name: float(distance.max()) for name, distance in domain_distances.items()},
                                'perSubject': [{'subject': subject, 'probabilityPhone': float(p),
                                                'distanceByDomain': {name: float(domain_distances[name][index])
                                                                     for name in domain_distances},
                                                'acceptCorrection': bool(a)}
                                               for index, (subject, p, a) in enumerate(zip(ids, probability, accept, strict=True))],
                            }
    summary = {}
    for feature_name in ('all', 'without_dimensions'):
        routes = {}
        for fold in output['folds'].values():
            for capture_set in fold[feature_name].values():
                source = capture_set['sourceDataset']
                for row in capture_set['perSubject']:
                    routes.setdefault(source, {}).setdefault(row['subject'], []).append(row['acceptCorrection'])
        summary[feature_name] = {}
        for source, subjects in routes.items():
            repeated = list(subjects.values())
            summary[feature_name][source] = {
                'uniqueSubjects': len(subjects),
                'acceptedInAllApplicableFolds': int(sum(all(results) for results in repeated)),
                'acceptedInAnyApplicableFold': int(sum(any(results) for results in repeated)),
                'subjectsWithRouteChangesAcrossFolds': int(sum(len(set(results)) > 1 for results in repeated)),
            }
    output['summary'] = summary
    path = DATA / 'realdenseface-multiface-supported-domain-gate.json'
    path.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(path), 'summary': summary}, indent=2))


if __name__ == '__main__':
    main()
