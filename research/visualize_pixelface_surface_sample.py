from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.spatial import cKDTree
from dense_ply_io import read_ply
from score_cross_dataset_ratios import uv_assets
from score_dense_benchmark import vgg_reference
from score_realdenseface_shape_correction_surface import similarity_transform
from score_pixelface_surface_sample import anchor_points

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data'
CAPTURE = DATA / 'pixelface-public'
OUT = ROOT / 'outputs' / 'pixelface-public-nose-surface-error.png'

def main():
    _, uv_faces, _, uv_anchors, _, _ = uv_assets(DATA)
    _, vgg_faces, vgg_anchors = vgg_reference(DATA, uv_anchors)
    raw = loadmat(CAPTURE / 'sample/mesh/fusion/gt.mat')['new_kpt_gt_obj'][0, 0]
    scan, faces = np.asarray(raw['v'], float), np.asarray(raw['f'], int) - 1
    keypoints = scan[np.asarray(raw['kpt_ind'], int).ravel() - 1]
    target = keypoints[[82, 83, 55, 58]]
    center = target[2:4].mean(axis=0)
    iwd = np.linalg.norm(target[2] - target[3])
    # Deterministic area-weighted scan samples for drawing and distance colors.
    rng = np.random.default_rng(91)
    tri = scan[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    ids = rng.choice(len(faces), 22000, p=area / area.sum())
    uv = rng.random((22000, 2))
    flip = uv.sum(axis=1) > 1
    uv[flip] = 1 - uv[flip]
    truth = tri[ids, 0] + uv[:, :1] * (tri[ids, 1] - tri[ids, 0]) + uv[:, 1:] * (tri[ids, 2] - tri[ids, 0])
    truth = truth[np.linalg.norm(truth - center, axis=1) < .75 * iwd]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    views = [((0, 1), 'X / IWD', 'Y / IWD', 'Frontal projection'),
             ((2, 1), 'Depth / IWD', 'Y / IWD', 'Profile projection')]
    for row, (axes_pair, xlabel, ylabel, title) in enumerate(views):
        ax = axes[row, 0]
        ax.scatter((truth[:, axes_pair[0]] - center[axes_pair[0]]) / iwd,
                   (truth[:, axes_pair[1]] - center[axes_pair[1]]) / iwd,
                   s=3, c='#697586', alpha=.8)
        ax.set(title=f'Pixel-Face scan · {title}', xlabel=xlabel, ylabel=ylabel, aspect='equal')
        ax.grid(alpha=.15)
    models = [('UVFaceFusion', 'uvfacefusion', uv_anchors, uv_faces),
              ('VGGTFace', 'vggtface', vgg_anchors, vgg_faces)]
    scatter = None
    for col, (name, run, anchors, expected_faces) in enumerate(models, start=1):
        mesh, topology = read_ply(DATA / 'dense-benchmark' / run / 'pixelface-public-all/subjects/0/result.ply')
        if not np.array_equal(topology, expected_faces):
            raise ValueError(f'{name}: unexpected mesh topology')
        source = anchor_points(mesh, anchors)
        rotation, scale, translation = similarity_transform(source, target)
        mesh = scale * mesh @ rotation + translation
        error = cKDTree(truth).query(mesh, workers=-1)[0] / iwd
        keep = np.linalg.norm(mesh - center, axis=1) < .75 * iwd
        for row, (axes_pair, xlabel, ylabel, title) in enumerate(views):
            ax = axes[row, col]
            ax.scatter((truth[:, axes_pair[0]] - center[axes_pair[0]]) / iwd,
                       (truth[:, axes_pair[1]] - center[axes_pair[1]]) / iwd,
                       s=2, c='#b8c1cc', alpha=.45)
            scatter = ax.scatter((mesh[keep, axes_pair[0]] - center[axes_pair[0]]) / iwd,
                                (mesh[keep, axes_pair[1]] - center[axes_pair[1]]) / iwd,
                                s=5, c=error[keep], cmap='magma', vmin=0, vmax=.1)
            ax.set(title=f'{name} · {title}', xlabel=xlabel, ylabel=ylabel, aspect='equal')
            ax.grid(alpha=.15)
    fig.colorbar(scatter, ax=axes.ravel().tolist(), label='Prediction-to-scan distance / IWD', shrink=.75)
    fig.suptitle('Pixel-Face public scan · one subject · nose crop · four-landmark similarity alignment', fontsize=13)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=170)
    print(OUT)

if __name__ == '__main__':
    main()
