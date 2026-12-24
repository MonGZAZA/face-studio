"""Score frozen fusion smoothing against existing independent 3dMDLab scans."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import trimesh

from score_3dmdlab_face_studio_surface import (
    ANCHOR_IDS, MP_ANCHORS, face_region_surface_error, nose_metric_errors,
    read_obj, surface_error, uniform_surface,
)
from score_3dmdlab_surface import transform_mesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data'
PREDICTIONS = DATA / '3dmdlab-smoothing-transfer-predictions.json'
BASELINE = DATA / '3dmdlab-face-studio-meshes.json'
COHORT = DATA / '3dmdlab-real'
N = 468
STABLE_FS_IDS = (33, 133, 362, 263, 61, 291, 152)
STABLE_SCAN_IDS = (36, 39, 42, 45, 48, 54, 8)


def anchors(points: np.ndarray, ids: tuple[int, ...]) -> np.ndarray:
    return points[np.asarray(ids, dtype=np.int64)]


def ratio(points: np.ndarray) -> float:
    alar = np.linalg.norm(points[129] - points[358])
    inner = np.linalg.norm(points[133] - points[362])
    return float(alar / inner)


def paired_ci(values: np.ndarray, seed: int = 20261223) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(20_000, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(draws, [.025, .975])]


def main() -> None:
    predictions = json.loads(PREDICTIONS.read_text())
    base = json.loads(BASELINE.read_text())
    manifest = json.loads((COHORT / 'input-manifest.json').read_text())
    with (ROOT / 'research' / 'external' / 'itwmm' / 'evaluation' / 'lsfm_lms_indexes.pkl').open('rb') as stream:
        lsfm_indices = np.asarray(pickle.load(stream), dtype=np.int64)
    base_by_subject = {int(row['subject']): row for row in base['rows']}
    prediction_by_subject = {int(row['subject']): row for row in predictions['rows']}
    if predictions['sourceDetectorInputsSha256'] != base['detectorInputManifestSha256']:
        raise ValueError('Prediction inputs do not match the frozen baseline detector manifest')
    if set(prediction_by_subject) != set(base_by_subject):
        raise ValueError('Prediction subject set differs from frozen baseline')
    reference_rows = []
    for subject_row in manifest['rows']:
        subject = int(subject_row['subject'])
        base_row = base_by_subject[subject]
        prediction_row = prediction_by_subject[subject]
        if prediction_row['inputSha256'] != base_row['inputSha256'] or prediction_row['maxDefaultDifferenceCm'] > 1e-6:
            raise ValueError(f'Exact input/default parity failed for subject {subject}')
        fs_faces = np.asarray(base_row['geometry']['triangles'], dtype=np.int64).reshape(-1, 3)
        outputs = {
            'default_0.5': np.asarray(prediction_row['outputs']['0.5'], dtype=np.float64).reshape(N, 3),
            'global_1.0': np.asarray(prediction_row['outputs']['1'], dtype=np.float64).reshape(N, 3),
            'candidate_ast_selected': np.asarray(prediction_row['selectedOutput'], dtype=np.float64).reshape(N, 3),
        }
        for scan_index, scan_row in enumerate(subject_row['reference_scans']):
            scan_path = COHORT / scan_row['scan']
            scan_vertices = read_obj(scan_path)
            scan_landmarks = scan_vertices[lsfm_indices]
            scan_stable = anchors(scan_landmarks, STABLE_SCAN_IDS)
            iwd = float(np.linalg.norm(scan_landmarks[ANCHOR_IDS[2]] - scan_landmarks[ANCHOR_IDS[3]]))
            nose = (scan_landmarks[ANCHOR_IDS[0]] + scan_landmarks[ANCHOR_IDS[1]]) / 2
            scan_mesh = trimesh.load(scan_path, force='mesh', process=False)
            scan_sample = uniform_surface(np.asarray(scan_mesh.vertices), np.asarray(scan_mesh.faces), seed=7182 + subject)
            methods = {}
            for name, vertices in outputs.items():
                aligned = transform_mesh(vertices, anchors(vertices, STABLE_FS_IDS), scan_stable)
                sample = uniform_surface(aligned, fs_faces, seed=20261222 + subject)
                methods[name] = {
                    'ratio': ratio(vertices),
                    'ratioErrorPercent': abs(ratio(vertices) / float(scan_row['ratio']) - 1) * 100,
                    'noseSurface': surface_error(sample, scan_sample, nose, iwd),
                    'faceSurface': face_region_surface_error(sample, scan_sample, scan_landmarks, iwd),
                    'noseMetricErrorsPercentIwd': nose_metric_errors(aligned[np.asarray((168, 4, 2))], scan_landmarks, iwd),
                }
            reference_rows.append({'subject': subject, 'captureKey': scan_row['capture_key'],
                                   'scanIndex': scan_index, 'methods': methods})

    subjects = sorted({row['subject'] for row in reference_rows})
    by_subject = {subject: [row for row in reference_rows if row['subject'] == subject] for subject in subjects}
    method_keys = ('default_0.5', 'global_1.0', 'candidate_ast_selected')
    summary = {}
    for key in method_keys:
        per_subject = {}
        for subject, rows in by_subject.items():
            per_subject[str(subject)] = {
                metric: float(np.mean([row['methods'][key][metric] if metric == 'ratioErrorPercent' else
                                       row['methods'][key][metric]['symmetricChamferMeanPercentIwd']
                                       for row in rows]))
                for metric in ('ratioErrorPercent', 'noseSurface', 'faceSurface')
            }
            per_subject[str(subject)]['noseMetrics'] = {
                metric: float(np.mean([row['methods'][key]['noseMetricErrorsPercentIwd'][metric] for row in rows]))
                for metric in ('noseLength', 'nasalHeight', 'tipProtrusion')
            }
        summary[key] = {metric: float(np.mean([per_subject[str(s)][metric] for s in subjects]))
                        for metric in ('ratioErrorPercent', 'noseSurface', 'faceSurface')}
        summary[key]['noseMetrics'] = {
            metric: float(np.mean([per_subject[str(s)]['noseMetrics'][metric] for s in subjects]))
            for metric in ('noseLength', 'nasalHeight', 'tipProtrusion')
        }
        summary[key]['perSubject'] = per_subject
    paired = {}
    for metric in ('ratioErrorPercent', 'noseSurface', 'faceSurface'):
        vals = np.asarray([summary['candidate_ast_selected']['perSubject'][str(s)][metric] -
                           summary['default_0.5']['perSubject'][str(s)][metric] for s in subjects])
        paired[metric] = {'candidateMinusDefaultMean': float(vals.mean()), 'bootstrapCI95': paired_ci(vals),
                          'subjectsImproved': int(np.sum(vals < 0)), 'subjectsWorse': int(np.sum(vals > 0))}
    for metric in ('noseLength', 'nasalHeight', 'tipProtrusion'):
        vals = np.asarray([summary['candidate_ast_selected']['perSubject'][str(s)]['noseMetrics'][metric] -
                           summary['default_0.5']['perSubject'][str(s)]['noseMetrics'][metric] for s in subjects])
        paired[metric] = {'candidateMinusDefaultMean': float(vals.mean()), 'bootstrapCI95': paired_ci(vals),
                          'subjectsImproved': int(np.sum(vals < 0)), 'subjectsWorse': int(np.sum(vals > 0))}
    result = {
        'dataset': 'iBUG 3dMDLab real',
        'protocol': 'Frozen smoothing 1.0 selected on AST-Face training folds, compared with current 0.5; exact two-view photo hashes; scan excluded from reconstruction and selection; seven-point similarity alignment excludes nasal anchors; 30k surface samples and same seed per paired mesh/scan; custom scan-mask surface metrics, not official ITWMM',
        'independentSubjects': len(subjects), 'scanReferences': len(reference_rows),
        'inputManifestSha256': predictions['sourceDetectorInputsSha256'],
        'frozenAstSelection': predictions['frozenAstSelection'],
        'summary': summary, 'pairedCandidateMinusDefault': paired, 'rows': reference_rows,
    }
    output = DATA / '3dmdlab-smoothing-transfer-score.json'
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('independentSubjects', 'scanReferences', 'summary', 'pairedCandidateMinusDefault')}, indent=2))


if __name__ == '__main__':
    main()
