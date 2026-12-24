"""Evaluate only low-dimensional cross-view consistency summaries."""
import json
from pathlib import Path
import numpy as np
from score_consistency_head import augment, fit, evaluate, load_external
from score_mixed_domain_correction import load_real, fresh_v1_truth
from ratio_rtmpose import FaceLandmarks
from dense_ply_io import read_ply
from score_dense_benchmark import reference_anchors


def summary(rows):
    out = []
    for r in augment(rows):
        q = dict(r); q['feature'] = np.r_[r['feature'][0], r['feature'][41:]]; out.append(q)
    return out


def main(root=Path('research-data')):
    data = Path(root); detector = FaceLandmarks(data / 'rtmpose-wflw.onnx'); assets = data / 'UVFaceFusion/assets'; template, faces = read_ply(assets / 'canonical_mesh_flame.ply'); uvs = np.load(assets / 'canonical_mesh_flame_uvs.npy'); anchors = reference_anchors(template, faces, uvs)
    cross = json.loads((data / 'cross-dataset-ratios.json').read_text()); held = {s: float(e['reference']['measurements'][2]) for s, e in cross['multiface_heldout_cameras'].items()}; exp = {s: float(e['reference']['measurements'][2]) for s, e in cross['multiface_expansion_cameras'].items()}; fresh = {str(r['subject']): float(r['reference']['ratio']) for r in json.loads((data / 'multiface-fresh-v2/contour-holdout-results-canny.json').read_text())['results']}
    from score_learned_multiview_correction import ast_cases
    ast = summary(ast_cases(data, detector, template, faces, uvs, anchors)); groups = {'heldout': load_real(data, 'multiface-holdout', held, detector, template, faces, uvs, anchors), 'expansion': load_real(data, 'multiface-expansion', exp, detector, template, faces, uvs, anchors), 'fresh-v1': load_real(data, 'multiface-fresh-v1', fresh_v1_truth(data), detector, template, faces, uvs, anchors), 'fresh-v2': load_real(data, 'multiface-fresh-v2', fresh, detector, template, faces, uvs, anchors)}; groups = {k: summary(v) for k, v in groups.items() if v}; real = [r for v in groups.values() for r in v]
    cv = {}
    for weight in (0., .0625, .125, .25, .5, 1., 2., 4.):
        scores = []
        for name, target in groups.items():
            train = [r for other, rows in groups.items() if other != name for r in rows]; scores.append(evaluate(fit(ast, train, weight, 10.), target))
        cv[str(weight)] = {'mean_mape': float(np.mean(scores)), 'cohort_mape': scores}
    chosen = min((float(k) for k in cv), key=lambda w: cv[str(w)]['mean_mape']); model = fit(ast, real, chosen, 10.)
    panroot = data / 'pan-shot-final'; refs = {str(r['subject']): float(r['truth_ratio']) for r in json.loads((panroot / 'contour-results.json').read_text())['rows']}; pan = summary(load_external(data, 'pan-shot-final', detector, template, faces, uvs, anchors, refs)); stirling_refs = {str(k): float(v['reference']['measurements'][2]) for k, v in cross['stirling_public'].items()}; stirling = summary(load_external(data, 'stirling-public', detector, template, faces, uvs, anchors, stirling_refs))
    out = {'chosen_real_weight': chosen, 'cv': cv, 'training_real_subjects': len(real), 'pan_mape_percent': evaluate(model, pan), 'stirling_mape_percent': evaluate(model, stirling)}; (data / 'consistency-summary.json').write_text(json.dumps(out, indent=2) + '\n'); print(json.dumps(out, indent=2))


if __name__ == '__main__': main()
