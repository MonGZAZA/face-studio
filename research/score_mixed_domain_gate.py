"""Evaluate a leakage-safe magnitude gate for the mixed-domain correction."""
import json
from pathlib import Path
import cv2
import numpy as np
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_learned_multiview_correction import ast_cases, extract_case
from score_mixed_domain_correction import load_real, weighted_ridge, pred, fresh_v1_truth


def fit(ast, rows, weight):
    x = np.asarray([r['feature'] for r in ast + rows])
    y = np.asarray([np.log(r['truth'] / r['raw']) for r in ast + rows])
    return weighted_ridge(x, y, np.r_[np.ones(len(ast)), np.full(len(rows), weight)])


def score(model, rows, threshold):
    delta = pred(model, np.asarray([r['feature'] for r in rows]))
    raw = np.asarray([r['raw'] for r in rows]); truth = np.asarray([r['truth'] for r in rows])
    corrected = raw * np.exp(delta)
    gated = np.where(np.abs(delta) <= threshold, corrected, raw)
    return float(np.mean(abs(gated / truth - 1)) * 100)


def load_pan(data, detector, template, faces, uvs, anchors):
    root = data / 'pan-shot-final'; manifest = json.loads((root / 'input-manifest.json').read_text())
    refs = {str(r['subject']): float(r['truth_ratio']) for r in json.loads((root / 'contour-results.json').read_text())['rows']}
    run = data / 'dense-benchmark/uvfacefusion/pan-shot-final-all'; out = []
    for item in manifest['rows']:
        s = str(item['subject'])
        if s not in refs: continue
        frames = [cv2.imread(str(root / 'captures' / s / f'{i}.png')) for i in range(5)]
        raw, feat = extract_case(frames, run / 'subjects' / s, template, faces, uvs, anchors, detector)
        out.append({'raw': raw, 'feature': feat, 'truth': refs[s]})
    return out


def load_stirling(data, cross, detector, template, faces, uvs, anchors):
    root = data / 'stirling-public'; manifest = json.loads((root / 'input-manifest.json').read_text())
    truth = {str(k): float(v['reference']['measurements'][2]) for k, v in cross['stirling_public'].items()}
    run = data / 'dense-benchmark/uvfacefusion/stirling-public-all'; out = []
    for item in manifest['rows']:
        s = str(item['subject']); frames = [cv2.imread(str(root / 'captures' / s / f'{i}.png')) for i in range(5)]
        raw, feat = extract_case(frames, run / 'subjects' / s, template, faces, uvs, anchors, detector)
        out.append({'raw': raw, 'feature': feat, 'truth': truth[s]})
    return out


def main(root=Path('research-data')):
    data = Path(root); detector = FaceLandmarks(data / 'rtmpose-wflw.onnx')
    assets = data / 'UVFaceFusion/assets'; template, faces = read_ply(assets / 'canonical_mesh_flame.ply')
    uvs = np.load(assets / 'canonical_mesh_flame_uvs.npy'); anchors = reference_anchors(template, faces, uvs)
    cross = json.loads((data / 'cross-dataset-ratios.json').read_text())
    held = {s: float(e['reference']['measurements'][2]) for s, e in cross['multiface_heldout_cameras'].items()}
    exp = {s: float(e['reference']['measurements'][2]) for s, e in cross['multiface_expansion_cameras'].items()}
    fresh = {str(r['subject']): float(r['reference']['ratio']) for r in json.loads((data / 'multiface-fresh-v2/contour-holdout-results-canny.json').read_text())['results']}
    groups = {
        'heldout': load_real(data, 'multiface-holdout', held, detector, template, faces, uvs, anchors),
        'expansion': load_real(data, 'multiface-expansion', exp, detector, template, faces, uvs, anchors),
        'fresh-v1': load_real(data, 'multiface-fresh-v1', fresh_v1_truth(data), detector, template, faces, uvs, anchors),
        'fresh-v2': load_real(data, 'multiface-fresh-v2', fresh, detector, template, faces, uvs, anchors),
    }
    groups = {k: v for k, v in groups.items() if v}; real = [r for rows in groups.values() for r in rows]
    ast = ast_cases(data, detector, template, faces, uvs, anchors); weight = float(json.loads((data / 'mixed-domain-correction.json').read_text())['chosen_real_weight'])
    thresholds = (0.0, 0.02, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5)
    cv = {}
    for threshold in thresholds:
        cohort_scores = []
        for name, target in groups.items():
            train = [r for other, rows in groups.items() if other != name for r in rows]
            cohort_scores.append(score(fit(ast, train, weight), target, threshold))
        cv[str(threshold)] = {'mean_mape': float(np.mean(cohort_scores)), 'cohort_mape': cohort_scores}
    chosen = min(thresholds, key=lambda t: cv[str(t)]['mean_mape'])
    model = fit(ast, real, weight); pan = load_pan(data, detector, template, faces, uvs, anchors); stirling = load_stirling(data, cross, detector, template, faces, uvs, anchors)
    out = {'real_subjects': len(real), 'real_weight': weight, 'chosen_threshold_log_ratio': chosen, 'cv': cv,
           'pan_gated_mape_percent': score(model, pan, chosen), 'pan_ungated_mape_percent': score(model, pan, 999),
           'stirling_gated_mape_percent': score(model, stirling, chosen), 'stirling_ungated_mape_percent': score(model, stirling, 999)}
    (data / 'mixed-domain-gate.json').write_text(json.dumps(out, indent=2) + '\n'); print(json.dumps(out, indent=2))


if __name__ == '__main__': main()
