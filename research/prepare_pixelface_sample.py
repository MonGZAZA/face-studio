"""Stage the official three-photo Pixel-Face example without duplicating views."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image
import requests
from scipy.io import loadmat


RELEASE = 'https://raw.githubusercontent.com/zyg11/Pixel-Face/0a800cdc48d8864522fab91db87b2232ce5084e6/'
FILES = {
    'sample/mesh/0/t.bmp': '0dcf0fff11d3c5215b202eb293e7659c28f3a39cc2f40599ff4f583bffed967f',
    'sample/mesh/1/t.bmp': '5006ba0f190a6450bd21050f263d500cc9d540a59535899dc84da5fd6d626a51',
    'sample/mesh/2/t.bmp': '7175c540c79d7de2f7d613b7a1c9b93d3d2948bcc70058102c1db9f2a8c22f65',
    'sample/mesh/fusion/gt.mat': '9d7d9a429e1da617783cce0295493f9579d0a6ad33d75ada7d1bcb9123c5d8ba',
}


def source(root, name):
    path = root / name
    if not path.exists():
        response = requests.get(RELEASE + name, timeout=60)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        if sha256(response.content).hexdigest() != FILES[name]:
            raise ValueError(f'Unexpected Pixel-Face download for {name}')
        path.write_bytes(response.content)
    if sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(f'Unexpected Pixel-Face file for {name}')
    return path


def reference_landmarks(root):
    raw = source(root, 'sample/mesh/fusion/gt.mat')
    scan = loadmat(raw)['new_kpt_gt_obj'][0, 0]
    return scan['v'][scan['kpt_ind'].ravel() - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('research-data/pixelface-public'))
    root = parser.parse_args().output
    captures = root / 'captures/0'
    captures.mkdir(parents=True, exist_ok=True)
    photos = []
    for i in range(3):
        name = f'sample/mesh/{i}/t.bmp'
        with Image.open(source(root, name)) as im:
            output = captures / f'{i}.png'
            im.convert('RGB').transpose(Image.Transpose.ROTATE_270).save(output)
        photos.append({'source': RELEASE + name, 'source_sha256': FILES[name],
                       'sha256': sha256(output.read_bytes()).hexdigest()})
    reference_landmarks(root)
    manifest = {'dataset': 'Pixel-Face public example, three synchronized RGB cameras',
                'view_count': 3, 'rows': [{'subject': 0, 'photos': photos}]}
    (root / 'input-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
