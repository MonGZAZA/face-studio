"""Research-only Pixel3DMM UV-consensus 2D landmark correction on 3DWF."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'research-data' / 'pixel3dmm'
os.environ['PIXEL3DMM_CODE_BASE'] = str(REPO)
os.environ['PIXEL3DMM_PREPROCESSED_DATA'] = str(ROOT / 'research-data' / 'pixel3dmm-preprocessed')
os.environ['PIXEL3DMM_TRACKING_OUTPUT'] = str(ROOT / 'research-data' / 'pixel3dmm-tracking')
sys.path.insert(0, str(REPO / 'src'))
from pixel3dmm.lightning.p3dmm_system import system as P3DMM  # noqa: E402

SOURCE = ROOT / 'research-data' / '3dwf-mark1-mediapipe-landmarks.json'
OUTPUT = ROOT / 'research-data' / 'pixel3dmm-3dwf-uv-consensus.json'
IMAGE_ROOT = ROOT / 'research-data' / '3dwf-dense-capture' / 'captures'
CHECKPOINT = REPO / 'pretrained_weights' / 'uv.ckpt'
RADII = (4, 8, 12, 20, 32)


def crop_view(image: Image.Image, landmarks: np.ndarray) -> tuple[Image.Image, tuple[float, float, float]]:
    width, height = image.size
    x, y = landmarks[:, 0] * width, landmarks[:, 1] * height
    x0, x1, y0, y1 = x.min(), x.max(), y.min(), y.max()
    side = float(max(x1 - x0, y1 - y0) * 1.42)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = cx - side / 2, cy - side / 2
    box = tuple(int(round(v)) for v in (left, top, left + side, top + side))
    crop = image.crop(box)
    # PIL extends the crop beyond the image with black. Match the mean border fill
    # used by the released preprocessing pipeline for out-of-frame square crops.
    pad = max(crop.size)
    px, py = (pad - crop.width) // 2, (pad - crop.height) // 2
    crop = ImageOps.expand(crop, border=(px, py, pad-crop.width-px, pad-crop.height-py), fill=(127, 127, 127))
    return crop.resize((512, 512), Image.Resampling.BICUBIC), (left, top, side)


def infer_uv(net, crop: Image.Image) -> np.ndarray:
    rgb = torch.from_numpy(np.asarray(crop, dtype=np.float32) / 255)[None, None].cuda()
    mask = torch.ones((1, 1, 1, 512, 512), dtype=torch.long, device='cuda')
    batch = {'tar_rgb': rgb, 'tar_msk': mask}
    mirrored = {'tar_rgb': torch.flip(rgb, dims=[3]), 'tar_msk': torch.flip(mask, dims=[4])}
    with torch.inference_mode():
        output, _ = net(batch)
        output_mirror, _ = net(mirrored)
    uv = output['uv_map'][0, 0].permute(1, 2, 0).float().cpu().numpy()
    uv_flip = torch.flip(output_mirror['uv_map'][0, 0], dims=[2]).permute(1, 2, 0).float().cpu().numpy()
    uv_flip[..., 0] *= -1
    uv_flip[..., 0] += 2 * 0.0075
    return (uv + uv_flip) * 0.5


def local_uv(uv: np.ndarray, xy: np.ndarray, radius: int, target: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    h, w = uv.shape[:2]
    centers = np.rint(xy).astype(int)
    offsets = np.arange(-radius, radius + 1)
    xx = np.clip(centers[:, 0, None, None] + offsets[None, None, :], 0, w - 1)
    yy = np.clip(centers[:, 1, None, None] + offsets[None, :, None], 0, h - 1)
    values = uv[yy, xx]  # n x window-y x window-x x 2
    values = values.reshape(len(xy), -1, 2)
    if target is None:
        # Local median is less sensitive to one-pixel detector/decoder noise.
        return np.median(values, axis=1), np.zeros(len(xy), dtype=float)
    distances = np.linalg.norm(values - target[:, None, :], axis=2)
    distances[~np.isfinite(values).all(axis=2)] = np.inf
    best = distances.argmin(axis=1)
    delta = np.take_along_axis(distances, best[:, None], axis=1)[:, 0]
    yy_off, xx_off = np.divmod(best, 2 * radius + 1)
    found = np.stack([centers[:, 0] + xx_off - radius, centers[:, 1] + yy_off - radius], axis=1)
    found[:, 0] = np.clip(found[:, 0], 0, w - 1)
    found[:, 1] = np.clip(found[:, 1], 0, h - 1)
    return found.astype(float), delta


def main() -> None:
    source_bytes = SOURCE.read_bytes()
    payload = json.loads(source_bytes)
    manifest = json.loads((ROOT / 'research-data' / '3dwf-dense-capture' / 'input-manifest.json').read_text())
    image_hashes = {int(r['subject']): {
        'sourceJpegSha256': [p['sha256'] for p in r['photos']],
        'inputPngSha256': [p['png_sha256'] for p in r['photos']],
    } for r in manifest['rows']}
    model = P3DMM.load_from_checkpoint(str(CHECKPOINT), strict=False, map_location='cpu', weights_only=False)
    model.net.eval().cuda()
    results = []
    with torch.inference_mode():
        complete_rows = [row for row in payload['rows']
                         if sum(bool(v.get('detected')) and len(v.get('landmarks', [])) == 478
                                for v in row['views']) == 3]
        for row in complete_rows:
            view_data = []
            for view in row['views']:
                if not view.get('detected') or len(view.get('landmarks', [])) != 478:
                    continue
                raw = np.asarray(view['landmarks'], dtype=np.float64)
                image_path = IMAGE_ROOT / str(row['subject']) / f"{view['camera']-1}.png"
                image = Image.open(image_path).convert('RGB')
                crop, transform = crop_view(image, raw)
                uv = infer_uv(model.net, crop)
                left, top, side = transform
                xy = np.stack([(raw[:, 0] * view['width'] - left) * 512 / side,
                               (raw[:, 1] * view['height'] - top) * 512 / side], axis=1)
                uv_at_raw, _ = local_uv(uv, xy, 2)
                view_data.append({'camera': view['camera'], 'raw': raw, 'xyCrop': xy,
                                  'uv': uv, 'uvAtRaw': uv_at_raw, 'transform': transform,
                                  'width': view['width'], 'height': view['height']})
            if len(view_data) < 2:
                continue
            common_uv = np.median(np.stack([v['uvAtRaw'] for v in view_data]), axis=0)
            out_views = []
            for v in view_data:
                left, top, side = v['transform']
                corrected_by_radius, match_error = {}, {}
                for radius in RADII:
                    found_xy, uv_match_error = local_uv(v['uv'], v['xyCrop'], radius, common_uv)
                    corrected = v['raw'].copy()
                    corrected[:, 0] = (left + found_xy[:, 0] * side / 512) / v['width']
                    corrected[:, 1] = (top + found_xy[:, 1] * side / 512) / v['height']
                    corrected_by_radius[str(radius)] = corrected.tolist()
                    match_error[str(radius)] = {'median': float(np.median(uv_match_error)),
                                                'p90': float(np.quantile(uv_match_error, .9))}
                out_views.append({'camera': v['camera'], 'width': v['width'], 'height': v['height'],
                                  'rawLandmarks': v['raw'].tolist(), 'uvLandmarksByRadius': corrected_by_radius,
                                  'uvMatchError': match_error})
            results.append({'subject': row['subject'], **image_hashes[int(row['subject'])],
                            'ground_truth_landmarks_3d': row['ground_truth_landmarks_3d'], 'views': out_views})
            if len(results) % 10 == 0:
                print('processed subjects', len(results), flush=True)
    report = {'dataset': '3DWF Marker1, exact synchronized three-camera RGB; complete three-view intersection',
              'method': 'Pixel3DMM per-pixel UV prediction with original/mirror TTA; local search moves MediaPipe 2D landmarks toward the per-landmark median UV across available views; MediaPipe z is retained.',
              'checkpointSha256': 'dff9d73feec47914b704759f57ebffb8c58d2aef550b426013fe31eae21707b8',
              'checkpointBytes': CHECKPOINT.stat().st_size, 'trainingDataSourceSha256': hashlib.sha256(source_bytes).hexdigest(),
              'splitProtocol': 'Complete 3-view subject intersection; matches the 90-subject production fusion benchmark before its existing 25% deterministic hash split.',
              'preprocessing': 'Face Studio 478-point bounds, square expansion 1.42, 512x512 bicubic; this is a compatible crop, not Pixel3DMM FaceBoxes/FACER preprocessing.',
              'fitSelection': f'UV search radius {list(RADII)} pixels and mixture alpha [0, 0.25, 0.5, 0.75, 1] selected in the 75% training identities, then evaluated on the existing 25% hash-held-out identities.',
              'limitations': ['2D cross-view landmark-consistency proxy, not dense 3D scan supervision',
                              'single-view UV predictor is applied independently to each camera',
                              '3DWF 2K semantic landmarks are Kinect-derived and noisy',
                              'no FLAME fitting or FLAME assets are used in this experiment'],
              'rows': results}
    OUTPUT.write_text(json.dumps(report, separators=(',', ':')) + '\n')
    print(json.dumps({'output': str(OUTPUT), 'subjects': len(results), 'views': sum(len(r['views']) for r in results)}, indent=2))
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
