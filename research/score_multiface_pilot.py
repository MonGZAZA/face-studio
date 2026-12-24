"""Score one real-photo Multiface pilot against a marked tracked mesh."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

import numpy as np

from dense_ply_io import read_ply
from ratio_experiment import predict
from score_dense_benchmark import barycentric, measure, reference_anchors, vgg_reference


def camera_blocks(metadata):
    with tarfile.open(metadata) as archive:
        krt = next(file for file in archive if Path(file.name).name == 'KRT')
        text = archive.extractfile(krt).read().decode()
    return {lines[0]: (np.loadtxt(lines[1:4]), np.loadtxt(lines[5:8]))
            for lines in (block.splitlines() for block in text.strip().split('\n\n'))}


def reference_points(mesh, camera, pixels):
    intrinsics, extrinsics = camera
    points = mesh.vertices @ extrinsics[:, :3].T + extrinsics[:, 3]
    xyz = points @ intrinsics.T
    triangles = mesh.faces
    xy = (xyz[:, :2] / xyz[:, 2, None])[triangles]
    depths = points[triangles, 2]
    results = []
    for pixel in pixels:
        hits, weights = barycentric(pixel, xy)
        if not len(hits):
            raise ValueError(f'Marked pixel {pixel} misses the reference surface')
        # Barycentric weights in the image divide by depth before lifting.
        corrected = weights / depths[hits]
        corrected /= corrected.sum(axis=1, keepdims=True)
        candidates = np.einsum('ni,nij->nj', corrected, points[triangles[hits]])
        best = np.argmin(np.where(candidates[:, 2] > 0, candidates[:, 2], np.inf))
        results.append(corrected[best] @ mesh.vertices[triangles[hits[best]]])
    return np.array(results)


def ratio(points):
    return float(np.linalg.norm(points[0] - points[1]) / np.linalg.norm(points[2] - points[3]))


def main():
    import trimesh

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    args = parser.parse_args()
    data = args.data
    pilot = data / 'multiface-pilot'
    provenance = json.loads((pilot / 'capture-provenance.json').read_text())
    photo_hashes = [row['sha256'] for row in provenance['photos']]
    annotation = json.loads((pilot / 'reference-annotation.json').read_text())
    cameras = camera_blocks(pilot / 'metadata.tar')
    camera = cameras[annotation['camera']]
    pose = np.loadtxt(pilot / '001614-transform.txt')
    for photo in provenance['photos']:
        _, extrinsic = cameras[photo['camera']]
        center = -extrinsic[:, :3].T @ extrinsic[:, 3]
        sightline = pose[:, :3].T @ (center - pose[:, 3])
        photo['yaw_degrees'] = float(np.rad2deg(np.arctan2(sightline[0], sightline[2])))

    mesh = trimesh.load(pilot / '001614-reference.obj', process=False, force='mesh')
    pixels = np.array(annotation['pixels'])
    landmarks = reference_points(mesh, camera, pixels)
    target = ratio(landmarks)
    # Fixed +/- 5 pixel perturbations show annotation sensitivity for this case.
    region_points = [reference_points(mesh, camera, point + np.array([(x, y) for x in (-5, 0, 5) for y in (-5, 0, 5)]))
                     for point in pixels]
    nose = np.linalg.norm(region_points[0][:, None] - region_points[1], axis=2)
    eyes = np.linalg.norm(region_points[2][:, None] - region_points[3], axis=2)
    bounds = [float(nose.min() / eyes.max()), float(nose.max() / eyes.min())]

    face = json.loads((pilot / 'face-studio-replay.json').read_text())['rows'][0]
    if face['sha256'] != photo_hashes or 'ratio' not in face:
        raise ValueError('Face Studio used different images or failed to measure a ratio')
    ratios = {'Original Face Studio': face['ratio']}
    assets = data / 'UVFaceFusion/assets'
    vertices, faces = read_ply(assets / 'canonical_mesh_flame.ply')
    anchors = reference_anchors(vertices, faces, np.load(assets / 'canonical_mesh_flame_uvs.npy', allow_pickle=False))
    _, vgg_faces, vgg_anchors = vgg_reference(data, anchors)
    dense = {'uvfacefusion': (faces, anchors, 'UVFaceFusion'), 'vggtface': (vgg_faces, vgg_anchors, 'VGGTFace')}
    for name, (expected_faces, mapping, label) in dense.items():
        folder = data / 'dense-benchmark' / name / 'multiface-pilot-all'
        manifest = json.loads((folder / 'inputs.json').read_text())
        if [row[2] for row in manifest['input_images']] != photo_hashes:
            raise ValueError(f'{label} did not use the same five images')
        points, triangles = read_ply(folder / 'subjects/0/result.ply')
        if not np.array_equal(triangles, expected_faces):
            raise ValueError(f'{label} returned unexpected topology')
        ratios[label] = measure(points, mapping)[0]

    with (data / 'ratio-comparison-exact/predictions.csv').open(newline='') as file:
        ast = {int(row['subject']): row for row in csv.DictReader(file)}
    ast_dense = json.loads((data / 'dense-benchmark/all/results.json').read_text())
    for name, label in [('face', 'Original Face Studio'), *( (name, row[2]) for name, row in dense.items() )]:
        training = (dict(zip(ast_dense[name]['subjects'], ast_dense[name]['predictions'], strict=True)) if name in dense
                    else {key: float(row[label]) for key, row in ast.items()})
        k = np.exp(np.median([np.log(float(row['reference_ratio']) / training[key]) for key, row in ast.items()]))
        ratios[f'{label} + AST-Face calibration'] = float(k * ratios[label])
    crop_models = json.loads((data / 'ratio-comparison-exact/fold-models.json').read_text())['Crops without edits']
    example = {'base': {'features': face['features']}, 'frozen': face['ratio']}
    crop_estimates = [predict(example, tuple(np.asarray(fold[key]) for key in ('mean', 'scale', 'coefficients')), True)
                      for fold in crop_models]
    ratios['Face Studio + AST-Face crop models'] = float(np.exp(np.mean(np.log(crop_estimates))))

    report = {'provenance': provenance, 'mesh_sha256': sha256((pilot / '001614-reference.obj').read_bytes()).hexdigest(),
              'reference': {'method': annotation['method'], 'landmarks_mm': landmarks.tolist(), 'ratio': target,
                            'nasal_width_mm': float(np.linalg.norm(landmarks[0] - landmarks[1])),
                            'inner_eye_distance_mm': float(np.linalg.norm(landmarks[2] - landmarks[3])),
                            'reference_ratio_range_for_5_pixel_perturbations': bounds},
              'results': {name: {'ratio': value, 'single_case_absolute_relative_error_percent': abs(value / target - 1) * 100}
                          for name, value in ratios.items()}}
    (pilot / 'pilot-results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Tracked-reference ratio {target:.4f} (marking sensitivity {bounds[0]:.4f} to {bounds[1]:.4f})')
    for name, item in report['results'].items():
        print(f'{name:42} {item["ratio"]:.4f}  {item["single_case_absolute_relative_error_percent"]:.2f}%')


if __name__ == '__main__':
    main()
