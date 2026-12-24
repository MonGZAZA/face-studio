"""Fetch selected official 4DMaja real-video frames and the separate neutral scan."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from remotezip import RemoteZip


URL = 'https://ibug.doc.ic.ac.uk/media/uploads/4dmaja_real.zip'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames', nargs='*', type=int, default=list(range(1, 388, 12)))
    args = parser.parse_args()
    destination = Path('research-data/4dmaja-real/source')
    with RemoteZip(URL) as archive:
        files = {(Path(info.filename).parent.name, Path(info.filename).name): info.filename
                 for info in archive.infolist() if not info.is_dir() and '__MACOSX/' not in info.filename}
    keys = sorted(key for key in files if key[0] == 'Ground_Truth')
    keys += [('Frames_and_Landmarks', f'{frame:06d}.{ext}') for frame in sorted(set(args.frames))
             for ext in ('png', 'pts') if ('Frames_and_Landmarks', f'{frame:06d}.{ext}') in files]

    def fetch(key):
        path = destination.joinpath(*key)
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            with RemoteZip(URL) as archive:
                content = archive.read(files[key])
            path.write_bytes(content)
        return {'archive_member': files[key], 'sha256': sha256(path.read_bytes()).hexdigest()}

    with ThreadPoolExecutor(max_workers=8) as pool:
        members = list(pool.map(fetch, keys))
    (destination.parent / 'download-manifest.json').write_text(json.dumps({'source': URL, 'members': members},
                                                                          indent=2) + '\n')
    print(f'Verified {len(members)} members at {destination}')


if __name__ == '__main__':
    main()
