"""Stage a paired face-centered framing ablation of the frozen Pan Shot photos."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, default=Path('research-data/pan-shot'))
    args = parser.parse_args()
    source = args.capture
    destination = source.with_name(source.name + '-face-crops')
    manifest_path = source / 'input-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    replay = {r['subject']: r for r in json.loads((source / 'face-studio-replay.json').read_text())['rows']}
    rows = []
    for row in manifest['rows']:
        subject = row['subject']
        box_source = replay[subject]
        expected = [photo['sha256'] for photo in row['photos']]
        if box_source['sha256'] != expected or 'landmarks' not in box_source:
            raise ValueError(f'No matching face crop landmarks for subject {subject}')
        folder = destination / 'captures' / str(subject)
        folder.mkdir(parents=True, exist_ok=True)
        photos = []
        for i, (digest, detection) in enumerate(zip(expected, box_source['landmarks'], strict=True)):
            original = source / 'captures' / str(subject) / f'{i}.png'
            if sha256(original.read_bytes()).hexdigest() != digest:
                raise ValueError('The parent photo changed')
            photo = cv2.imread(str(original))
            points = np.asarray(detection).reshape(-1, 3)[:, :2] * np.array(photo.shape[1::-1])
            low, high = np.percentile(points, [1, 99], axis=0)
            margin = max(high - low) * 1.5
            origin = (low + high - margin) / 2
            scale = 512 / margin
            affine = np.array([[scale, 0, -scale * origin[0]], [0, scale, -scale * origin[1]]])
            cropped = cv2.warpAffine(photo, affine, (512, 512), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
            path = folder / f'{i}.png'
            if not cv2.imwrite(str(path), cropped):
                raise OSError(f'Cannot save {path}')
            photos.append({'source_sha256': digest, 'sha256': sha256(path.read_bytes()).hexdigest(),
                           'crop_from_source': affine.tolist()})
        rows.append({'subject': subject, 'photos': photos})
    output = dict(manifest, parent_capture=source.name,
                  parent_manifest_sha256=sha256(manifest_path.read_bytes()).hexdigest(), rows=rows)
    (destination / 'input-manifest.json').write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()
