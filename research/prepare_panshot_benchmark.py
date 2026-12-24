"""Freeze real mobile photos and separate Kinect references for the Pan Shot test."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image, ImageOps


VIEWS = ('0.0', '22.5', '-22.5', '45.0', '-45.0')
SEGMENTED = 'kinect-segmentedfaces-noinitialbackgroundremoved-nosnakes'


def file_entry(root, relative):
    source = root / relative
    return {'path': relative.as_posix(), 'sha256': sha256(source.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('research-data/pan-shot'))
    parser.add_argument('--subjects', nargs='+', type=int, default=list(range(8)))
    parser.add_argument('--photos-only', action='store_true')
    args = parser.parse_args()
    root = args.output
    rows = []
    references = {}
    for subject in sorted(set(args.subjects)):
        folder = root / 'captures' / str(subject)
        folder.mkdir(parents=True, exist_ok=True)
        photos = []
        for i, angle in enumerate(VIEWS):
            source = Path('source/lg') / f'{angle}_{subject:02d}_00_left.jpg'
            destination = folder / f'{i}.png'
            with Image.open(root / source) as im:
                ImageOps.exif_transpose(im).convert('RGB').save(destination)
            photos.append({'angle_degrees': float(angle), 'source': file_entry(root, source),
                           'sha256': sha256(destination.read_bytes()).hexdigest()})
        prefix = f'0.0_{subject:02d}_00'
        rows.append({'subject': subject, 'photos': photos})
        if args.photos_only:
            continue
        color = Path('source') / SEGMENTED / (prefix + '_segmented_face_color.png')
        depth_crop = Path('source') / SEGMENTED / (prefix + '_segmented_face_depth.tif')
        depth_raw = Path('source/kinect-depth-tif') / (prefix + '_depth.tif')
        references[subject] = {
            'kinect_color': file_entry(root, color),
            'kinect_cropped_depth': file_entry(root, depth_crop),
            'kinect_raw_depth': file_entry(root, depth_raw),
        }
    record = {'dataset': 'Pan Shot Face Database, LG Optimus left camera sweep, Kinect frontal reference',
              'capture_number': 0, 'view_count': len(VIEWS), 'rows': rows}
    (root / 'input-manifest.json').write_text(json.dumps(record, indent=2) + '\n')
    if references:
        (root / 'reference-input-manifest.json').write_text(json.dumps(references, indent=2) + '\n')


if __name__ == '__main__':
    main()
