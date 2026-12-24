"""Downsample the five frozen Multiface inputs to the Pan Shot facial pixel scale."""
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from score_eye_width import face_bounds


CAPTURES = ('multiface-holdout', 'multiface-expansion')
TARGET_FACE_HEIGHT = 116
CONDITION = 'multiface-low-resolution'


def main():
    data = Path('research-data')
    destination = data / CONDITION
    output = {'dataset': 'Multiface paired resolution stress test', 'rows': [],
              'target_face_height_px': TARGET_FACE_HEIGHT, 'parent_manifests': {}}
    for capture in CAPTURES:
        source = data / capture
        manifest = (source / 'input-manifest.json').read_bytes()
        output['parent_manifests'][capture] = sha256(manifest).hexdigest()
        uv = data / 'dense-benchmark/uvfacefusion' / f'{capture}-all/subjects'
        for row in json.loads(manifest)['rows']:
            subject = row['subject']
            source_folder = source / 'captures' / str(subject)
            target_folder = destination / 'captures' / str(subject)
            target_folder.mkdir(parents=True, exist_ok=True)
            verified = []
            frames = []
            for index, photo in enumerate(row['photos']):
                original = (source_folder / f'{index}.png').read_bytes()
                if sha256(original).hexdigest() != photo['sha256']:
                    raise ValueError(f'Source photo changed for subject {subject}, view {index}')
                verified.append(photo['sha256'])
                frames.append(cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR))
            sizes = [frame.shape[1::-1] for frame in frames]
            bounds = face_bounds(uv / str(subject), sizes)
            photos = []
            for index, (frame, size, box) in enumerate(zip(frames, sizes, bounds, strict=True)):
                source_height = float(box[1, 1] - box[0, 1])
                scale = min(TARGET_FACE_HEIGHT / source_height, 1)
                target_size = tuple(round(dim * scale) for dim in size)
                resized = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
                path = target_folder / f'{index}.png'
                if not cv2.imwrite(str(path), resized):
                    raise OSError(f'Could not write {path}')
                photos.append({'sha256': sha256(path.read_bytes()).hexdigest(), 'source_sha256': verified[index],
                               'camera': row['photos'][index]['camera'], 'source_size': size,
                               'size': target_size, 'source_face_height_px': source_height})
            output['rows'].append({'subject': subject, 'identity': row['identity'],
                                   'source_capture': capture, 'photos': photos})
    (destination / 'input-manifest.json').write_text(json.dumps(output, indent=2) + '\n')
    print(f"Prepared {sum(len(row['photos']) for row in output['rows'])} photos at {destination}")


if __name__ == '__main__':
    main()
