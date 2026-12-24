"""Apply Berends et al.'s released refined landmark head to UVFaceFusion meshes."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from dense_ply_io import read_ply
from score_multiview_refinement import measurements


REVISIONS = {'3dlandmarkdetection': '8e427a90e91bda98962f6e1ac1b17cba67c7ede9',
             'diffusion-net-cpu': 'b1019b049597711d10259ce28250f7dfc4335a2b'}
LABELS = [6, 7, 2, 3]


def landmark_point(vertices, scores):
    positive = scores > 0
    if positive.sum() < 2:
        return vertices[scores.argmax()]
    points, logits = vertices[positive], scores[positive]
    if len(points) > 20:
        mean_distance = cKDTree(points).query(points, k=16)[0][:, 1:].mean(axis=1)
        inliers = mean_distance <= mean_distance.mean() + 2 * mean_distance.std(ddof=1)
        if inliers.any():
            points, logits = points[inliers], logits[inliers]
    return np.average(points, axis=0, weights=10 ** (logits - logits.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    parser.add_argument('--runs', nargs='+', default=['multiface-pilot-all', 'stirling-public-all', 'all'])
    parser.add_argument('--subjects', nargs='+', type=int)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    data = args.data.resolve()
    for name, revision in REVISIONS.items():
        actual = subprocess.check_output(['git', '-C', str(data / name), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != revision:
            raise ValueError(f'Unexpected revision of {name}: {actual}')
    sys.path.insert(0, str(data / 'diffusion-net-cpu/src'))
    from diffusion_net import geometry, layers

    weights = data / '3dlandmarkdetection/models/Weights_final_DiffusionNet.pth'
    with weights.open('rb') as stream:
        weight_hash = file_digest(stream, 'sha256').hexdigest()
    torch.manual_seed(2718)
    torch.set_num_threads(2)
    device = args.device
    model = layers.DiffusionNet(C_in=3, C_out=10, C_width=384, N_block=12,
                               mlp_hidden_dims=[768, 768], outputs_at='vertices').to(device)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    model.eval()
    root = data / 'dense-benchmark/uvfacefusion'
    for name in args.runs:
        run = root / name
        source = json.loads((run / 'inputs.json').read_text())['input_images']
        inputs = sorted({row[0] for row in source})
        if args.subjects is not None:
            inputs = [subject for subject in inputs if subject in args.subjects]
        for subject in inputs:
            folder = run / 'subjects' / str(subject)
            path = folder / 'result.ply'
            if not path.exists():
                continue
            with path.open('rb') as stream:
                mesh_hash = file_digest(stream, 'sha256').hexdigest()
            result = folder / 'diffusion-landmarks.json'
            if result.exists():
                saved = json.loads(result.read_text())
                if saved['mesh_sha256'] == mesh_hash and saved['checkpoint_sha256'] == weight_hash:
                    continue
            started = time.perf_counter()
            vertices, faces = read_ply(path)
            # UVFaceFusion already provides canonical face-only meshes. Berends et al.
            # use x towards the subject's left and z towards the forehead.
            oriented = vertices[:, [0, 2, 1]] * np.array([1., -1., 1.])
            vertices_t = geometry.normalize_positions(torch.from_numpy(oriented).float())
            faces_t = torch.from_numpy(faces).long()
            _, mass, laplacian, values, vectors, dx, dy = geometry.get_operators(vertices_t, faces_t, k_eig=128)
            verts_t, mass, laplacian, values, vectors, dx, dy, faces_t = (
                x.to(device) for x in (vertices_t, mass, laplacian, values, vectors, dx, dy, faces_t))
            with torch.no_grad():
                scores = model(verts_t, mass, L=laplacian, evals=values, evecs=vectors,
                               gradX=dx, gradY=dy, faces=faces_t).cpu().numpy()
            if scores.shape != (len(vertices), 10) or not np.isfinite(scores).all():
                raise ValueError('Invalid scores from the surface landmark model')
            points = np.stack([landmark_point(vertices, scores[:, label]) for label in LABELS])
            ratio = float(measurements(points)[2])
            output = {'ratio': ratio, 'points': points.tolist(), 'elapsed_seconds': time.perf_counter() - started,
                      'mesh_sha256': mesh_hash, 'checkpoint_sha256': weight_hash, 'revisions': REVISIONS,
                      'photo_sha256': [row[2] for row in source if row[0] == subject],
                      'positive_vertices': (scores[:, LABELS] > 0).sum(axis=0).tolist()}
            result.write_text(json.dumps(output, indent=2) + '\n')
            print(f'{name} {subject}: {ratio:.4f} in {output["elapsed_seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
