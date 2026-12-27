"""Measure bilateral asymmetry preservation for OOF and locked DINO student meshes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
import sys
sys.path.insert(0, str(ROOT / 'research'))
from cgf_net import local_jacobian_topology_guard
GEOM = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)
OOF = np.load(OUT / 'agent2_wave2_dinov2_student_distill_cgf_oof_predictions.npz', allow_pickle=False)
LOCK = np.load(OUT / 'agent2_wave2_dinov2_student_locked_rdf11_predictions.npz', allow_pickle=False)


def mirror_pairs(template: np.ndarray) -> np.ndarray:
    reflected = template.copy()
    reflected[:, 0] *= -1
    dist2 = ((reflected[:, None, :] - template[None, :, :]) ** 2).sum(axis=2)
    m = dist2.argmin(axis=1)
    return np.asarray([(i, int(j)) for i, j in enumerate(m) if i < j and m[j] == i], dtype=np.int64)


def asymmetry_metrics(pred: np.ndarray, target: np.ndarray, pairs: np.ndarray) -> tuple[float, float]:
    p = pred[pairs[:, 0]].copy()
    q = pred[pairs[:, 1]].copy()
    q[:, 0] *= -1
    t = target[pairs[:, 0]].copy()
    u = target[pairs[:, 1]].copy()
    u[:, 0] *= -1
    signal = t - u
    error = (p - q) - signal
    return float(np.sqrt(np.mean(signal ** 2)) * 10), float(np.sqrt(np.mean(error ** 2)) * 10)


def bootstrap(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    delta = a - b
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(delta), size=(10000, len(delta)))
    ci = np.quantile(delta[samples].mean(axis=1), [.025, .975])
    return {'candidateMinusRawMeanMm': float(delta.mean()), 'ci95Mm': [float(x) for x in ci], 'subjects': int(len(delta)), 'bootstrapResamples': 10000}


def cohort(name: str, subjects: np.ndarray, raw: np.ndarray, student: np.ndarray, targets: np.ndarray, target_subjects: np.ndarray, pairs: np.ndarray, nose_mask: np.ndarray, baseline: np.ndarray, triangles: np.ndarray) -> dict:
    target_index = {int(s): i for i, s in enumerate(target_subjects)}
    use = pairs[:, 0]
    nose_pairs = pairs[nose_mask[use] & nose_mask[pairs[:, 1]]]
    rows = []
    flip_counts = {'raw': 0, 'student': 0}
    raw_relative_diagnostic = {'raw': 0, 'student': 0}
    for i, sid0 in enumerate(subjects):
        sid = int(sid0)
        target = targets[target_index[sid]]
        b0 = baseline[target_index[sid]]
        values = {}
        for key, mesh in (('raw', raw[i]), ('student', student[i])):
            whole_signal, whole_error = asymmetry_metrics(mesh, target, pairs)
            nose_signal, nose_error = asymmetry_metrics(mesh, target, nose_pairs)
            values[key] = (whole_error, nose_error)
            tri = triangles
            mesh_n = np.cross(mesh[tri[:, 1]] - mesh[tri[:, 0]], mesh[tri[:, 2]] - mesh[tri[:, 0]])
            ref_n = np.cross(b0[tri[:, 1]] - b0[tri[:, 0]], b0[tri[:, 2]] - b0[tri[:, 0]])
            flip_counts[key] += int(np.sum(np.einsum('ij,ij->i', ref_n, mesh_n) <= 0))
            raw_n = np.cross(raw[i, tri[:, 1]] - raw[i, tri[:, 0]], raw[i, tri[:, 2]] - raw[i, tri[:, 0]])
            raw_relative_diagnostic[key] += int(np.sum(np.einsum('ij,ij->i', raw_n, mesh_n) <= 0))
        sigw, _ = asymmetry_metrics(target, target, pairs)
        sign, _ = asymmetry_metrics(target, target, nose_pairs)
        rows.append({'subject': sid, 'targetAsymmetryWholeMm': sigw, 'targetAsymmetryNoseMm': sign,
                     'rawWholeAsymmetryErrorMm': values['raw'][0], 'studentWholeAsymmetryErrorMm': values['student'][0],
                     'rawNoseAsymmetryErrorMm': values['raw'][1], 'studentNoseAsymmetryErrorMm': values['student'][1]})
    whole_raw = np.asarray([r['rawWholeAsymmetryErrorMm'] for r in rows])
    whole_student = np.asarray([r['studentWholeAsymmetryErrorMm'] for r in rows])
    nose_raw = np.asarray([r['rawNoseAsymmetryErrorMm'] for r in rows])
    nose_student = np.asarray([r['studentNoseAsymmetryErrorMm'] for r in rows])
    return {'cohort': name, 'subjects': len(rows), 'uniqueReciprocalMirrorPairs': int(len(pairs)), 'noseMirrorPairs': int(len(nose_pairs)),
            'wholeAsymmetryErrorStudentMinusRaw': bootstrap(whole_student, whole_raw, 20261228),
            'noseAsymmetryErrorStudentMinusRaw': bootstrap(nose_student, nose_raw, 20261229),
            'retainedTriangleFlipCountsVsProductionB0': flip_counts,
            'studentRelativeToRawFlipDiagnostic': raw_relative_diagnostic, 'subjectResults': rows}


def production_guard(proposal: np.ndarray, baseline: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, int, int]:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base = torch.as_tensor(baseline, device=device, dtype=torch.float32)
    candidate = torch.as_tensor(proposal, device=device, dtype=torch.float32)
    faces = torch.as_tensor(triangles, device=device, dtype=torch.long)
    adj = torch.as_tensor(GEOM['adj_1ring'], device=device, dtype=torch.float32)
    n0 = torch.cross(base[:, faces[:, 1]] - base[:, faces[:, 0]], base[:, faces[:, 2]] - base[:, faces[:, 0]], dim=-1)
    n1 = torch.cross(candidate[:, faces[:, 1]] - candidate[:, faces[:, 0]], candidate[:, faces[:, 2]] - candidate[:, faces[:, 0]], dim=-1)
    pre = int(((n0 * n1).sum(dim=-1) <= 0).sum().item())
    safe, _, flips = local_jacobian_topology_guard(base, candidate - base, faces, adj, min_ratio=.10, steps=12)
    return safe.cpu().numpy(), pre, int(flips.sum().item())


def main() -> None:
    pairs = mirror_pairs(GEOM['template'])
    if len(pairs) < 100:
        raise RuntimeError(f'only {len(pairs)} reciprocal canonical mirror pairs')
    names = [x.decode() if isinstance(x, bytes) else str(x) for x in GEOM['region_names']]
    nose_idx = next(i for i, x in enumerate(names) if 'nose' in x.lower())
    nose_mask = GEOM['region_labels'] == nose_idx
    def production_b0(path: Path) -> tuple[dict[int, np.ndarray], np.ndarray]:
        z = np.load(path, allow_pickle=False)
        ids = [int(str(x).rsplit('_', 1)[1]) for x in z['identity']]
        return {sid: z['raw_b0'][i] for i, sid in enumerate(ids)}, z['triangles'].astype(np.int64)
    tr_b0, tri = production_b0(OUT / 'agent2_wave1_flip_tta_rdf232_fuseshape.npz')
    va_b0, va_tri = production_b0(OUT / 'agent2_wave1_flip_tta_rdf11_fuseshape.npz')
    if not np.array_equal(tri, va_tri):
        raise RuntimeError('RDF-232 and RDF-11 production triangle order differs')
    train_ids = GEOM['tr_b_subject'].astype(int)
    locked_ids = GEOM['va_b_subject'].astype(int)
    train_b0 = np.stack([tr_b0[int(s)] for s in train_ids])
    locked_b0 = np.stack([va_b0[int(s)] for s in locked_ids])
    train_student, train_pre, train_post = production_guard(OOF['student_guarded'], train_b0, tri)
    locked_student, locked_pre, locked_post = production_guard(LOCK['student_guarded'], locked_b0, tri)
    train = cohort('RDF-232 OOF', OOF['subject'], OOF['raw'], train_student, GEOM['tr_b_target'], GEOM['tr_b_subject'], pairs, nose_mask, train_b0, tri)
    locked = cohort('RDF-11 locked', LOCK['subject'], LOCK['raw'], locked_student, GEOM['va_b_target'], GEOM['va_b_subject'], pairs, nose_mask, locked_b0, tri)
    train['studentProductionGuardPreFlips'] = train_pre
    train['studentProductionGuardPostFlips'] = train_post
    locked['studentProductionGuardPreFlips'] = locked_pre
    locked['studentProductionGuardPostFlips'] = locked_post
    result = {'experiment': 'agent2_wave8_symmetry_broken_asymmetry_preservation',
              'protocol': 'reciprocal nearest-template sagittal vertex pairs; compare predicted bilateral asymmetry vector against registered scan target; fixed canonical mirror map; raw CGF-v9 versus RDF-232 OOF-trained guarded DINO student; no fitting on RDF-11; paired subject bootstrap',
              'units': 'mm', 'metricDirection': 'negative student-minus-raw is lower asymmetry error and better target asymmetry preservation',
              'triangleFlipGate': 'all OOF and locked student predictions are passed through the existing local Jacobian guard against exact frozen production B0 meshes and triangle ordering; this also repairs the legacy locked student comparison that had used raw CGF as its guard base',
              'train': train, 'locked': locked,
              'limitations': ['The metric measures geometry-level bilateral asymmetry, not a clinical diagnosis or perceived attractiveness.',
                              'The canonical mirror map is nearest-neighbor on the fixed 468-vertex template; the comparison is OOF/locked reconstruction output, not browser runtime.']}
    path = OUT / 'agent2_wave8_asymmetry_preservation_result.json'
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
