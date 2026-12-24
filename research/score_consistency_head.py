"""Test a residual head augmented with explicit cross-view consistency features."""
import json
from pathlib import Path
import cv2
import numpy as np
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_learned_multiview_correction import ast_cases, extract_case
from score_mixed_domain_correction import load_real, weighted_ridge, pred, fresh_v1_truth


def augment(rows):
    out = []
    for r in rows:
        f = np.asarray(r['feature']); residual = f[1:].reshape(5, 4, 2)
        mean = residual.mean(0); centered = residual - mean
        norms = np.linalg.norm(residual, axis=2); pair = residual - residual.mean(0)
        summary = np.r_[mean.ravel(), centered.ravel(), norms.mean(0), norms.std(0),
                        np.linalg.norm(centered, axis=2).mean(1), np.linalg.norm(centered, axis=2).std(1),
                        np.abs(centered).mean(), np.abs(centered).std(),
                        np.linalg.norm(pair.mean(0)), np.linalg.norm(pair.std(0))]
        q = dict(r); q['feature'] = np.r_[f, summary]; out.append(q)
    return out


def fit(ast, real, weight, lam=10.):
    x = np.asarray([r['feature'] for r in ast + real]); y = np.asarray([np.log(r['truth'] / r['raw']) for r in ast + real])
    return weighted_ridge(x, y, np.r_[np.ones(len(ast)), np.full(len(real), weight)], lam=lam)


def evaluate(model, rows):
    raw = np.asarray([r['raw'] for r in rows]); truth = np.asarray([r['truth'] for r in rows])
    return float(np.mean(abs(raw * np.exp(pred(model, np.asarray([r['feature'] for r in rows]))) / truth - 1)) * 100)


def load_external(data, dataset, detector, template, faces, uvs, anchors, refs):
    root = data / dataset; manifest = json.loads((root / 'input-manifest.json').read_text()); run = data / 'dense-benchmark/uvfacefusion' / f'{dataset}-all'; out = []
    for item in manifest['rows']:
        s = str(item['subject'])
        if s not in refs: continue
        frames = [cv2.imread(str(root / 'captures' / s / f'{i}.png')) for i in range(5)]
        raw, feat = extract_case(frames, run / 'subjects' / s, template, faces, uvs, anchors, detector)
        out.append({'subject': s, 'raw': raw, 'feature': feat, 'truth': refs[s]})
    return out


def main(root=Path('research-data')):
    data = Path(root); detector = FaceLandmarks(data / 'rtmpose-wflw.onnx'); assets = data / 'UVFaceFusion/assets'
    template, faces = read_ply(assets / 'canonical_mesh_flame.ply'); uvs = np.load(assets / 'canonical_mesh_flame_uvs.npy'); anchors = reference_anchors(template, faces, uvs)
    cross = json.loads((data / 'cross-dataset-ratios.json').read_text())
    held = {s: float(e['reference']['measurements'][2]) for s, e in cross['multiface_heldout_cameras'].items()}; exp = {s: float(e['reference']['measurements'][2]) for s, e in cross['multiface_expansion_cameras'].items()}; fresh = {str(r['subject']): float(r['reference']['ratio']) for r in json.loads((data / 'multiface-fresh-v2/contour-holdout-results-canny.json').read_text())['results']}
    ast = augment(ast_cases(data, detector, template, faces, uvs, anchors))
    groups = {'heldout': load_real(data, 'multiface-holdout', held, detector, template, faces, uvs, anchors), 'expansion': load_real(data, 'multiface-expansion', exp, detector, template, faces, uvs, anchors), 'fresh-v1': load_real(data, 'multiface-fresh-v1', fresh_v1_truth(data), detector, template, faces, uvs, anchors), 'fresh-v2': load_real(data, 'multiface-fresh-v2', fresh, detector, template, faces, uvs, anchors)}
    groups = {k: augment(v) for k, v in groups.items() if v}; real = [r for v in groups.values() for r in v]
    cv = {}
    for weight in (0., .0625, .125, .25, .5, 1., 2., 4.):
      for lam in (0.1, 1., 10., 100., 1000.):
        cohort = []
        for name, target in groups.items():
            train = [r for other, rows in groups.items() if other != name for r in rows]
            cohort.append(evaluate(fit(ast, train, weight, lam), target))
        cv[f'{weight}|{lam}'] = {'real_weight': weight, 'lambda': lam, 'mean_mape': float(np.mean(cohort)), 'cohort_mape': cohort}
    key = min(cv, key=lambda k: cv[k]['mean_mape']); chosen = cv[key]['real_weight']; chosen_lam = cv[key]['lambda']; model = fit(ast, real, chosen, chosen_lam)
    panroot = data / 'pan-shot-final'; refs = {str(r['subject']): float(r['truth_ratio']) for r in json.loads((panroot / 'contour-results.json').read_text())['rows']}; pan = augment(load_external(data, 'pan-shot-final', detector, template, faces, uvs, anchors, refs))
    stirling_refs = {str(k): float(v['reference']['measurements'][2]) for k, v in cross['stirling_public'].items()}; stirling = augment(load_external(data, 'stirling-public', detector, template, faces, uvs, anchors, stirling_refs))
    out = {'chosen_real_weight': chosen, 'chosen_lambda': chosen_lam, 'cv': cv, 'training_real_subjects': len(real), 'pan_mape_percent': evaluate(model, pan), 'stirling_mape_percent': evaluate(model, stirling)}
    (data / 'consistency-head.json').write_text(json.dumps(out, indent=2) + '\n'); print(json.dumps(out, indent=2))


if __name__ == '__main__': main()
