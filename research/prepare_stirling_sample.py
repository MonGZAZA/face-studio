"""Stage the real photos in Stirling's official one-person example."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from PIL import Image, ImageOps


SOURCE = 'https://pics.stir.ac.uk/ESRC/samples.zip'
COMMON = ('M1000_04_L0_V0S_N.JPG', 'M1000_21_L0_V4R_N.JPG',
          'M1000_21_L9_V4L_N.JPG', 'M1000_O1_135.JPG')
SELECTIONS = (COMMON + ('M1000_04_L9_V9L_N.JPG',), COMMON + ('M1000_B_N.jpg',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    args = parser.parse_args()
    directory = args.data / 'stirling-public'
    sample = directory / 'samples.zip'
    rows = []
    with zipfile.ZipFile(sample) as archive:
        for name in ('M1000_N.obj', 'M1000_N.jpg'):
            (directory / name).write_bytes(archive.read(name))
        for case, photos in enumerate(SELECTIONS):
            outputs = directory / 'captures' / str(case)
            outputs.mkdir(parents=True, exist_ok=True)
            views = []
            for view, name in enumerate(photos):
                destination = outputs / f'{view}.png'
                with archive.open(name) as stream, Image.open(stream) as image:
                    ImageOps.exif_transpose(image).convert('RGB').save(destination)
                views.append({'file': name, 'sha256': sha256(destination.read_bytes()).hexdigest()})
            rows.append({'subject': case, 'person': 'M1000', 'photos': views})
    manifest = {'dataset': 'Stirling ESRC public sample', 'source': SOURCE,
                'archive_sha256': sha256(sample.read_bytes()).hexdigest(), 'rows': rows}
    (directory / 'input-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
