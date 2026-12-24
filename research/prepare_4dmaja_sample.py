"""Freeze a five-view real-video set and the separately acquired neutral scan."""
from hashlib import sha256
import json
from pathlib import Path
import shutil


DATASET = '4dmaja-real'
# Chosen from the frame contact sheet before any method predictions. The clip
# favors right-facing poses, with only a modest opposing angle near frame 349.
FRAMES = (169, 193, 97, 1, 349)


def main():
    root = Path('research-data') / DATASET
    manifest = json.loads((root / 'download-manifest.json').read_text())
    digests = {member['archive_member']: member['sha256'] for member in manifest['members']}

    def source(folder, filename):
        path = root / 'source' / folder / filename
        archive_name = f'4DMaja_real/{folder}/{filename}'
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != digests[archive_name]:
            raise ValueError(f'Original release member changed: {archive_name}')
        return path, {'archive_member': archive_name, 'sha256': digest}

    target = root / 'captures/0'
    target.mkdir(parents=True, exist_ok=True)
    photos = []
    for view, frame in enumerate(FRAMES):
        path, entry = source('Frames_and_Landmarks', f'{frame:06d}.png')
        shutil.copyfile(path, target / f'{view}.png')
        photos.append(dict(entry, frame=frame))
    _, scan = source('Ground_Truth', 'neutral.obj')
    report = {'dataset': '4DMaja real', 'source': manifest['source'], 'scan': scan, 'view_count': len(FRAMES),
              'rows': [{'subject': 0, 'photos': photos}]}
    (root / 'input-manifest.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
