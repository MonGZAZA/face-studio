"""Recompute Face Studio's crop sharpness weights from frozen Multiface inputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


DATA = Path('research-data')
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
DATASETS = ['multiface-holdout', 'multiface-expansion', 'multiface-fresh-v2']


def face_sharpness(rgb: np.ndarray, landmarks: np.ndarray) -> float:
    height, width = rgb.shape[:2]
    points = landmarks.reshape(-1, 3)[FACE_OVAL, :2]
    x0 = max(0, int(np.floor(points[:, 0].min() * width)))
    y0 = max(0, int(np.floor(points[:, 1].min() * height)))
    x1 = min(width, int(np.ceil(points[:, 0].max() * width)))
    y1 = min(height, int(np.ceil(points[:, 1].max() * height)))
    crop = rgb[y0:y1, x0:x1]
    scale = min(1.0, 160 / max(1, crop.shape[1], crop.shape[0]))
    out_w = max(1, int(np.floor(crop.shape[1] * scale + 0.5)))
    out_h = max(1, int(np.floor(crop.shape[0] * scale + 0.5)))
    # Pillow BOX matches the area-averaged browser crop used by cropResize.
    crop = np.asarray(Image.fromarray(crop).resize((out_w, out_h), Image.Resampling.BOX), dtype=np.float64)
    gray = 0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]
    yy, xx = np.mgrid[:out_h, :out_w]
    dx = (xx - (out_w - 1) / 2) / ((out_w / 2) * 0.9)
    dy = (yy - (out_h - 1) / 2) / ((out_h / 2) * 0.9)
    mask = (dx * dx + dy * dy <= 1)[1:-1, 1:-1]
    lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1]
    values = lap[mask]
    return float(np.var(values)) if len(values) >= 2 else 0.0


def main() -> None:
    rows = []
    for dataset in DATASETS:
        root = DATA / dataset
        replay = json.loads((root / 'face-studio-replay.json').read_text(encoding='utf-8'))
        for item in replay['rows']:
            if len(item.get('landmarks', [])) != 5:
                continue
            sharpness = []
            for view in range(5):
                path = root / 'captures' / str(item['subject']) / f'{view}.png'
                with Image.open(path) as image:
                    rgb = np.asarray(image.convert('RGB'))
                sharpness.append(face_sharpness(rgb, np.asarray(item['landmarks'][view], dtype=float)))
            maximum = max(sharpness)
            quality = [max(0.15, min(1.0, (value / maximum) ** 0.5)) if maximum > 0 else 1.0
                       for value in sharpness]
            rows.append({'dataset': dataset, 'subject': str(item['subject']),
                         'sharpness': sharpness, 'quality': quality})
    output = DATA / 'multiface-production-view-weights.json'
    output.write_text(json.dumps({'method': 'Face Studio viewQualities; Pillow BOX implementation of cropResize; face oval, 160px, masked Laplacian variance', 'rows': rows}, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(output), 'subjects': len(rows)}, indent=2))


if __name__ == '__main__':
    main()
