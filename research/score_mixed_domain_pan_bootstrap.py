"""Paired subject bootstrap for the expanded mixed-domain Pan Shot result."""
import json
from pathlib import Path
import cv2
import numpy as np
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_learned_multiview_correction import ast_cases, extract_case
from score_mixed_domain_correction import load_real, weighted_ridge, pred, fresh_v1_truth


def main(root=Path('research-data'), draws=50000):
    data = Path(root); detector = FaceLandmarks(data / 'rtmpose-wflw.onnx')
    assets = data / 'UVFaceFusion/assets'; template, faces = read_ply(assets / 'canonical_mesh_flame.ply')
    uvs = np.load(assets / 'canonical_mesh_flame_uvs.npy'); anchors = reference_anchors(template, faces, uvs)
    cross = json.loads((data / 'cross-dataset-ratios.json').read_text())
    held = {s: float(e['reference']['measurements'][2]) for s, e in cross['multiface_heldout_cameras'].items()}
    exp = {s: float(e['reference']['measurements'][2]) for s, e in cross['multiface_expansion_cameras'].items()}
    fresh = {str(r['subject']): float(r['reference']['ratio']) for r in json.loads((data / 'multiface-fresh-v2/contour-holdout-results-canny.json').read_text())['results']}
    real = (load_real(data, 'multiface-holdout', held, detector, template, faces, uvs, anchors)
            + load_real(data, 'multiface-expansion', exp, detector, template, faces, uvs, anchors)
            + load_real(data, 'multiface-fresh-v1', fresh_v1_truth(data), detector, template, faces, uvs, anchors)
            + load_real(data, 'multiface-fresh-v2', fresh, detector, template, faces, uvs, anchors))
    ast = ast_cases(data, detector, template, faces, uvs, anchors)
    chosen = float(json.loads((data / 'mixed-domain-correction.json').read_text())['chosen_real_weight'])
    x = np.asarray([r['feature'] for r in ast + real]); y = np.asarray([np.log(r['truth'] / r['raw']) for r in ast + real])
    model = weighted_ridge(x, y, np.r_[np.ones(len(ast)), np.full(len(real), chosen)])
    panroot = data / 'pan-shot-final'; manifest = json.loads((panroot / 'input-manifest.json').read_text())
    refs = {str(r['subject']): float(r['truth_ratio']) for r in json.loads((panroot / 'contour-results.json').read_text())['rows']}
    published = json.loads((panroot / 'ratio-results.json').read_text())['subjects']
    run = data / 'dense-benchmark/uvfacefusion/pan-shot-final-all'; raw = []; mixed = []; baseline = []; truth = []
    for item in manifest['rows']:
        subject = str(item['subject'])
        if subject not in refs: continue
        frames = [cv2.imread(str(panroot / 'captures' / subject / f'{i}.png')) for i in range(5)]
        r, feat = extract_case(frames, run / 'subjects' / subject, template, faces, uvs, anchors, detector)
        raw.append(r); mixed.append(r * np.exp(pred(model, np.asarray([feat]))[0])); baseline.append(published[subject]['predictions']['UVFaceFusion + AST-Face calibration']); truth.append(refs[subject])
    raw = np.asarray(raw); mixed = np.asarray(mixed); baseline = np.asarray(baseline); truth = np.asarray(truth)
    raw_err = abs(raw / truth - 1) * 100; mixed_err = abs(mixed / truth - 1) * 100; baseline_err = abs(baseline / truth - 1) * 100
    rng = np.random.default_rng(2719); n = len(truth); diffs = np.empty(draws)
    for i in range(draws):
        idx = rng.integers(0, n, n); diffs[i] = np.mean(mixed_err[idx] - baseline_err[idx])
    out = {'n': n, 'mixed_mape_percent': float(mixed_err.mean()), 'calibrated_uv_mape_percent': float(baseline_err.mean()), 'raw_uv_mape_percent': float(raw_err.mean()),
           'paired_difference_vs_calibrated_uv_pp': float((mixed_err - baseline_err).mean()), 'paired_bootstrap_ci95_pp': np.quantile(diffs, [0.025, 0.975]).tolist(),
           'draws': draws}
    (data / 'mixed-domain-pan-bootstrap.json').write_text(json.dumps(out, indent=2) + '\n'); print(json.dumps(out, indent=2))


if __name__ == '__main__': main()
