"""Freeze a Multiface sensitivity condition that drops input view index 4."""
from hashlib import sha256
import json
from pathlib import Path
import shutil

from prepare_multiface_low_resolution import CAPTURES


CONDITION = 'multiface-four-views'
VIEW = 4


def main():
    data = Path('research-data')
    target = data / CONDITION
    manifest = {'dataset': 'Multiface four-view sensitivity', 'view_count': 4,
                'omitted_view': VIEW, 'parents': {}, 'rows': []}
    for name in CAPTURES:
        source = data / name
        raw = (source / 'input-manifest.json').read_bytes()
        manifest['parents'][name] = sha256(raw).hexdigest()
        for row in json.loads(raw)['rows']:
            subject = row['subject']
            folder = target / 'captures' / str(subject)
            folder.mkdir(parents=True, exist_ok=True)
            photos = []
            for index, photo in enumerate(row['photos']):
                if index == VIEW:
                    continue
                path = source / 'captures' / str(subject) / f'{index}.png'
                if sha256(path.read_bytes()).hexdigest() != photo['sha256']:
                    raise ValueError(f'Multiface input photo changed for subject {subject}, view {index}')
                shutil.copyfile(path, folder / f'{len(photos)}.png')
                photos.append(dict(photo, original_view=index))
            manifest['rows'].append({'subject': subject, 'source_capture': name,
                                     'identity': row['identity'], 'photos': photos})
    (target / 'input-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
