"""Transfer the currently selected expanded mixed-domain head to Stirling."""
import json
from pathlib import Path
import cv2
import numpy as np
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_learned_multiview_correction import ast_cases, extract_case
from score_mixed_domain_correction import load_real, weighted_ridge, pred, fresh_v1_truth


def main(root=Path('research-data')):
    data = Path(root)
    detector = FaceLandmarks(data / 'rtmpose-wflw.onnx')
    assets = data / 'UVFaceFusion/assets'
    template, faces = read_ply(assets / 'canonical_mesh_flame.ply')
    uvs = np.load(assets / 'canonical_mesh_flame_uvs.npy')
    anchors = reference_anchors(template, faces, uvs)
    cross = json.loads((data / 'cross-dataset-ratios.json').read_text())
    held = {s: float(e['reference']['measurements'][2]) for s, e in cross['multiface_heldout_cameras'].items()}
    exp = {s: float(e['reference']['measurements'][2]) for s, e in cross['multiface_expansion_cameras'].items()}
    fresh = {str(r['subject']): float(r['reference']['ratio']) for r in json.loads((data / 'multiface-fresh-v2/contour-holdout-results-canny.json').read_text())['results']}
    fresh1 = fresh_v1_truth(data)
    real = (load_real(data, 'multiface-holdout', held, detector, template, faces, uvs, anchors)
            + load_real(data, 'multiface-expansion', exp, detector, template, faces, uvs, anchors)
            + load_real(data, 'multiface-fresh-v1', fresh1, detector, template, faces, uvs, anchors)
            + load_real(data, 'multiface-fresh-v2', fresh, detector, template, faces, uvs, anchors))
    ast = ast_cases(data, detector, template, faces, uvs, anchors)
    selected = json.loads((data / 'mixed-domain-correction.json').read_text())
    real_weight = float(selected['chosen_real_weight'])
    x = np.asarray([r['feature'] for r in ast + real])
    y = np.asarray([np.log(r['truth'] / r['raw']) for r in ast + real])
    model = weighted_ridge(x, y, np.r_[np.ones(len(ast)), np.full(len(real), real_weight)])

    manifest = json.loads((data / 'stirling-public/input-manifest.json').read_text())
    truth = {str(k): float(v['reference']['measurements'][2]) for k, v in cross['stirling_public'].items()}
    run = data / 'dense-benchmark/uvfacefusion/stirling-public-all'
    rows = []
    for item in manifest['rows']:
        subject = str(item['subject'])
        frames = [cv2.imread(str(data / 'stirling-public/captures' / subject / f'{i}.png')) for i in range(5)]
        raw, feat = extract_case(frames, run / 'subjects' / subject, template, faces, uvs, anchors, detector)
        adapted = float(raw * np.exp(pred(model, np.asarray([feat]))[0]))
        rows.append({'subject': subject, 'truth': truth[subject], 'raw': raw, 'adapted': adapted,
                     'raw_error_percent': abs(raw / truth[subject] - 1) * 100,
                     'adapted_error_percent': abs(adapted / truth[subject] - 1) * 100})
    uv_mape = float(np.mean([cross['stirling_public'][r['subject']]['ratio_results']['UVFaceFusion + AST-Face calibration']['absolute_relative_error_percent'] for r in rows]))
    out = {'n': len(rows), 'training_real_subjects': len(real), 'real_weight': real_weight,
           'raw_mape_percent': float(np.mean([r['raw_error_percent'] for r in rows])),
           'adapted_mape_percent': float(np.mean([r['adapted_error_percent'] for r in rows])),
           'calibrated_uvfacefusion_mape_percent': uv_mape, 'rows': rows}
    (data / 'mixed-domain-stirling-expanded.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
