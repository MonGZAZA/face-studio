"""Sample four annotated anatomical anchors from the released RealDenseFace prior."""
from hashlib import file_digest
import runpy
import subprocess
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from run_mica_multiface import mica_readout
from score_dense_benchmark import barycentric


REVISION = '7d855a29931c95cc9016f75d49cead60adbcf0a3'
WEIGHTS_SHA256 = '9644fb9c7b7b8b5b6ca0d06fdebae418c154f1f4224a1ef5298777cc399ea15c'
ASSETS_SHA256 = '922cb76f3afef0c2e9801a63991de269a98e6b67b1728232493f851589151dd3'


def verified(path, expected):
    with path.open('rb') as stream:
        actual = file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'Unexpected RealDenseFace asset hash for {path}')


class DenseLandmarkPrior:
    def __init__(self, data):
        checkout = data / 'RealDenseFace'
        revision = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
        if revision != REVISION:
            raise ValueError(f'Unexpected RealDenseFace checkout revision {revision}')
        weights = checkout / 'weights/realdenseface/vits.pth'
        uv_path = data / 'dense-weights/realdenseface-flame-assets.npz'
        verified(weights, WEIGHTS_SHA256)
        verified(uv_path, ASSETS_SHA256)

        sys.path.insert(0, str(checkout.resolve()))
        from common.config import RealDenseFaceInferenceConfig, load_model_config
        from models.realdenseface import RealDenseFace

        model_config = load_model_config(checkout / 'configs/model/vits.yaml')
        self.bbox_scale = RealDenseFaceInferenceConfig().enlarge_bbox_ratio
        self.coord_scale = model_config['scale_coord']
        self.depth_scale = model_config['scale_depth']
        self.size = model_config['target_size']
        self.model = RealDenseFace(**model_config).cuda().eval()
        self.model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        self.model.build_inference_cache()
        self.crop = runpy.run_path(str(checkout / 'tracker/inference/preprocess.py'))
        with np.load(uv_path) as assets:
            triangles = mica_readout(data, assets['faces'])
            ids = np.concatenate([v for v, _ in triangles])
            grid = assets['vertex_uvs'][ids] * 2 - 1
            self.vertex_uv = assets['vertex_uvs'].copy()
        lines = (data / 'pixel3dmm/assets/head_template.obj').read_text().splitlines()
        self.source_uv = np.array([line.split()[1:3] for line in lines if line.startswith('vt ')], dtype=float)
        self.source_uv[:, 1] = 1 - self.source_uv[:, 1]
        self.source_corners = np.array([[pair.split('/')[:2] for pair in line.split()[1:]]
                                        for line in lines if line.startswith('f ')], dtype=int) - 1
        self.grid = torch.as_tensor(grid[None, :, None], device='cuda', dtype=torch.float32)
        self.weights = torch.as_tensor(np.stack([w for _, w in triangles]), device='cuda', dtype=torch.float32)
        self.mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]

    def transfer_reference_uv(self, source_points):
        """Map Pixel3DMM UV points to the RealDenseFace FLAME atlas."""
        output = []
        corners = self.source_corners
        for point in np.asarray(source_points):
            hits, weights = barycentric(point, self.source_uv[corners[:, :, 1]])
            if not len(hits):
                output.append([np.nan, np.nan])
                continue
            mapped = np.einsum('ij,ijk->ik', weights, self.vertex_uv[corners[hits, :, 0]])
            if np.max(np.linalg.norm(mapped - mapped[0], axis=1)) > 1e-4:
                output.append([np.nan, np.nan])
                continue
            output.append(mapped[0])
        return np.asarray(output)

    @torch.inference_mode()
    def observe(self, frames, bounds, include_depth=False, reference_uv=None):
        images, boxes = [], []
        for frame, extent in zip(frames, bounds, strict=True):
            bounds_px = self.crop['enlarge_bbox'](extent.ravel(), self.bbox_scale)
            bounds_px = self.crop['make_bbox_square'](bounds_px)
            sampled, box = self.crop['crop_and_resize_image'](frame, bounds_px, self.size)
            images.append(cv2.cvtColor(sampled, cv2.COLOR_BGR2RGB))
            boxes.append(box)
        # The fixed-size checkpoint is evaluated one image at a time to bound VRAM.
        points, spread, depths, depth_spread, reference_depth, reference_sigma = [], [], [], [], [], []
        reference_grid = None
        if reference_uv is not None:
            if not include_depth:
                raise ValueError('Reference UV sampling requires depth output')
            uv = np.asarray(reference_uv, dtype=np.float32)
            if uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all():
                raise ValueError('Expected finite UV coordinates')
            reference_grid = torch.as_tensor((uv * 2 - 1)[None, :, None], device='cuda')
        for image, box in zip(images, boxes, strict=True):
            tensor = torch.as_tensor(image, device='cuda').permute(2, 0, 1).float()[None] / 255
            tensor = (tensor - self.mean) / self.std
            with torch.autocast('cuda', dtype=torch.bfloat16):
                coordinates, log_variance, depth, depth_variance = self.model(tensor)
            location = F.grid_sample(coordinates.float(), self.grid, align_corners=False)
            scale = F.grid_sample(log_variance.float().clamp(-8, 3), self.grid, align_corners=False)
            location = (location[0, :, :, 0].T.reshape(4, 3, 2) * self.weights[..., None]).sum(dim=1)
            # Neighboring UV outputs are correlated. Average standard deviations
            # rather than claiming independent certainty at the interpolated anchor.
            sigma = (scale[0, 0, :, 0].reshape(4, 3).mul(.5).exp() * self.weights).sum(dim=1)
            extent = box[2:] - box[:2]
            points.append((.5 + .5 * location.cpu().numpy() / self.coord_scale) * extent + box[:2])
            spread.append(.5 * sigma.cpu().numpy()[:, None] * extent / self.coord_scale)
            if include_depth:
                sampled = F.grid_sample(depth.float(), self.grid, align_corners=False)
                uncertainty = F.grid_sample(depth_variance.float().clamp(-8, 3), self.grid, align_corners=False)
                depths.append(((sampled[0, 0, :, 0].reshape(4, 3) * self.weights).sum(dim=1)
                               / self.depth_scale).cpu().numpy())
                depth_spread.append(((uncertainty[0, 0, :, 0].reshape(4, 3).mul(.5).exp()
                                      * self.weights).sum(dim=1) / self.depth_scale).cpu().numpy())
                if reference_grid is not None:
                    ref = F.grid_sample(depth.float(), reference_grid, align_corners=False)
                    ref_var = F.grid_sample(depth_variance.float().clamp(-8, 3), reference_grid,
                                            align_corners=False)
                    reference_depth.append((ref[0, 0, :, 0] / self.depth_scale).cpu().numpy())
                    reference_sigma.append((ref_var[0, 0, :, 0].mul(.5).exp() / self.depth_scale).cpu().numpy())
        points, spread = np.asarray(points), np.asarray(spread)
        if not np.isfinite(points).all() or not np.isfinite(spread).all() or np.any(spread <= 0):
            raise ValueError('Invalid landmarks or uncertainties from RealDenseFace')
        if include_depth:
            depths, depth_spread = np.asarray(depths), np.asarray(depth_spread)
            if not np.isfinite(depths).all() or not np.isfinite(depth_spread).all() or np.any(depth_spread <= 0):
                raise ValueError('Invalid relative depth or uncertainty from RealDenseFace')
            if reference_grid is not None:
                reference_depth, reference_sigma = np.asarray(reference_depth), np.asarray(reference_sigma)
                if not np.isfinite(reference_depth).all() or not np.isfinite(reference_sigma).all():
                    raise ValueError('Invalid non-target depth samples')
                return points, spread, depths, depth_spread, reference_depth, reference_sigma
            return points, spread, depths, depth_spread
        return points, spread
