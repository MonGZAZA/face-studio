"""Score the independent three-camera Pixel-Face example against scan landmarks."""
import argparse
from itertools import product
import json
from pathlib import Path
import sys

# The official SPIGA package is vendored with the research assets. Add it
# before importing score_eye_width so this scorer works without a shell-level
# PYTHONPATH override.
_VENDORED_SPIGA = Path(__file__).resolve().parents[1] / 'research-data' / 'spiga-package'
if _VENDORED_SPIGA.exists():
    sys.path.insert(0, str(_VENDORED_SPIGA))

import numpy as np
from PIL import Image
from scipy.io import loadmat

from dense_ply_io import read_ply
from prepare_pixelface_sample import reference_landmarks, source
from ratio_rtmpose import FaceLandmarks
from ratio_surface_readout import SurfaceReadout
from score_cross_dataset_ratios import uv_assets, uv_predictions
from score_dense_benchmark import barycentric, measure, vgg_reference
from score_eye_width import CropEnsembleEyeDetector, SpigaEyeDetector, estimate_case, frozen_hashes
from score_multiview_refinement import measurements
from score_regional_ratio import methods as regional_methods


def references(root):
    points = reference_landmarks(root)
    # The authors provide indices without anatomical names. Confirm these
    # points visually on the textured scan before using their 3D distances.
    annotated = points[[82, 83, 55, 58]]
    scan = loadmat(source(root, 'sample/mesh/fusion/gt.mat'))['new_kpt_gt_obj'][0, 0]
    vertices, faces = scan['v'], scan['f'].astype(int) - 1
    def lift(mark):
        hits, blend = barycentric(np.asarray(mark), vertices[faces, :2])
        samples = np.einsum('ij,ijk->ik', blend, vertices[faces[hits]])
        return samples[np.argmax(samples[:, 2])]

    marks = np.array([[-.224, -.17], [.232, -.18]])
    lifted = [lift(mark) for mark in marks]
    reference = {'released near-alar and inner-eye points (indices 82,83,55,58)': measurements(annotated).tolist(),
                 'visually marked lateral ala and released eye points': measurements(
                     np.vstack((lifted, annotated[2:]))).tolist()}
    offsets = np.array(list(product((-.005, 0., .005), repeat=2)))
    choices = [[lift(mark + offset) for offset in offsets] for mark in marks]
    ratios = [measurements(np.vstack((pair, annotated[2:])))[2] for pair in product(*choices)]
    return reference, [float(min(ratios)), float(max(ratios))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    args = parser.parse_args()
    data = args.data
    capture = data / 'pixelface-public'
    truth, sensitivity = references(capture)
    expected = [photo['sha256'] for photo in json.loads(
        (capture / 'input-manifest.json').read_text())['rows'][0]['photos']]
    uv = data / 'dense-benchmark/uvfacefusion/pixelface-public-all'
    vgg = data / 'dense-benchmark/vggtface/pixelface-public-all'
    if len(expected) != 3 or any(frozen_hashes(run)[0] != expected for run in (uv, vgg)):
        raise ValueError('The dense models must use the same three original photos')
    assets = uv_assets(data)
    template, faces, _, anchors, _, readout = assets
    mesh, topology = read_ply(uv / 'subjects/0/result.ply')
    if not np.array_equal(topology, faces):
        raise ValueError('Unexpected UVFaceFusion topology')
    raw = measure(mesh, anchors)[0]
    ast = json.loads((data / 'cross-dataset-ratios.json').read_text())['ast_face']
    calibration = ast['frozen_calibration_for_external']
    surface = SurfaceReadout(template, faces)
    _, vgg_faces, vgg_anchors = vgg_reference(data, anchors)
    vgg_mesh, vgg_topology = read_ply(vgg / 'subjects/0/result.ply')
    if not np.array_equal(vgg_topology, vgg_faces):
        raise ValueError('Unexpected VGGTFace topology')
    predictions = {
        'UVFaceFusion': raw,
        'UVFaceFusion + frozen AST calibration': raw * calibration['UVFaceFusion'],
        'UVFaceFusion + anatomical surface readout': surface.ratio(
            surface.widths(mesh), ast['surface_readout']['indices_from_all_ast']),
        'UVFaceFusion + matched curvature profiles': readout.ratios(mesh)[0][-1],
        'VGGTFace': measure(vgg_mesh, vgg_anchors)[0],
    }
    for model, detector, key in (
        ('RTMPose', FaceLandmarks(data / 'rtmpose-wflw.onnx'), 'eye-width'),
        ('SPIGA', SpigaEyeDetector(data / 'spiga_wflw.pt'), 'eye-width-spiga'),
    ):
        candidate = 'Paired width, visible views'
        prediction = estimate_case(capture / 'captures', uv, 0, expected, assets, detector)
        raw = prediction['estimates'][candidate][2]
        scalar = json.loads((data / f'{key}-ast.json').read_text())['external_scalars'][candidate]
        predictions[model + ' paired width'] = raw
        predictions[model + ' paired width + frozen AST calibration'] = raw * scalar
    ensemble = CropEnsembleEyeDetector(FaceLandmarks(data / 'rtmpose-wflw.onnx'))
    photo_sizes = []
    for view in range(len(expected)):
        with Image.open(capture / 'captures/0' / f'{view}.png') as image:
            photo_sizes.append(image.size)
    _, diagnostics = uv_predictions(uv, 0, photo_sizes, *assets[1:])
    for label, solver in (('RTMPose crop ensemble', None), ('RTMPose crop ensemble + spread anchors', 'spread')):
        prediction = estimate_case(capture / 'captures', uv, 0, expected, assets, ensemble, texture_cameras=solver)
        predictions[label] = prediction['estimates']['Paired width, visible views'][2]
        if solver == 'spread':
            for name, values in regional_methods(prediction, diagnostics).items():
                if name != 'Frozen nose and spread-camera eyes':
                    predictions[name] = values[2]
    comparisons = {name: {method: float(100 * abs(value / target[2] - 1))
                          for method, value in predictions.items()} for name, target in truth.items()}
    report = {'photo_sha256': expected, 'references_native_units': truth,
              'ratio_range_under_0p005_unit_lateral_ala_mark_perturbations': sensitivity,
              'ratio_predictions': {method: float(value) for method, value in predictions.items()},
              'absolute_relative_error_percent': comparisons}
    (capture / 'ratio-results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
