"""Compare four and five photos on the same held-out-camera Multiface references."""
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image

from prepare_multiface_four_views import CONDITION, VIEW
from score_cross_dataset_ratios import HELDOUT_CAPTURES, UV_BASE
from score_dense_benchmark import execution_seconds
from score_multiface_low_resolution import APP, CONTROL, METHODS, FrozenMethods
from score_panshot_benchmark import REGIONAL, compare_methods
from score_view_subsets import paired, read


def main():
    data = Path('research-data')
    root = data / CONDITION
    manifest = read(root / 'input-manifest.json')
    cross = read(data / 'cross-dataset-ratios.json')
    regional = read(data / 'regional-ratio-benchmark.json')['external']
    cohorts = {name: cohort for cohort, name in HELDOUT_CAPTURES.items()}
    parent_studies = {}
    for name, digest in manifest['parents'].items():
        path = data / name
        subset = read(path / 'face-studio-subsets.json')
        if sha256((path / 'input-manifest.json').read_bytes()).hexdigest() != digest or subset['manifestSha256'] != digest:
            raise ValueError(f'Parent capture changed for {name}')
        parent_studies[name] = {row['subject']: row for row in subset['rows']}
    replay = []
    for row in manifest['rows']:
        i, name = row['subject'], row['source_capture']
        photos = [p['sha256'] for p in row['photos']]
        kept = [p['original_view'] for p in row['photos']]
        original = parent_studies[name][i]
        if kept != [j for j in range(5) if j != VIEW] or [original['sha256'][j] for j in kept] != photos:
            raise ValueError(f'Photos changed for subject {i}')
        entry = {'subject': i, 'sha256': photos}
        missing = [j for j in kept if j in original['missing']]
        if missing:
            entry['missing'] = missing
        elif original['missing']:
            entry['ratio'] = original['study']['ratio']
        else:
            matching, = [s for s in original['study']['subsets'] if s['views'] == kept]
            entry['ratio'] = matching['ratio']
        replay.append(entry)
    (root / 'face-studio-replay.json').write_text(json.dumps({'rows': replay}, indent=2) + '\n')
    factor = cross['ast_face']['frozen_calibration_for_external'][UV_BASE]
    benchmark = FrozenMethods(data, root, factor)
    cases = {}
    for row in manifest['rows']:
        i = row['subject']
        cohort = cohorts[row['source_capture']]
        native = cross[cohort][str(i)]
        reference = native['reference']
        orig = {method: native['ratio_results'][method]['ratio']
                for method in METHODS if method in native['ratio_results']}
        orig[REGIONAL] = regional[cohort][str(i)]['methods'][REGIONAL]['ratio']
        sizes = []
        for view in range(manifest['view_count']):
            with Image.open(root / 'captures' / str(i) / f'{view}.png') as photo:
                sizes.append(photo.size)
        values, failures = benchmark.predict(i, [p['sha256'] for p in row['photos']], sizes)
        cases[i] = {'reference': {'ratio': reference['measurements'][2],
                                  'ratio_interval': reference['leave_one_camera_out_ratio_range']},
                    'predictions': values, 'native': orig, 'failures': failures}
    truth = {i: row['reference']['ratio'] for i, row in cases.items()}
    views = {}
    for method in METHODS:
        old = {i: row['native'][method] for i, row in cases.items() if method in row['native']}
        new = {i: row['predictions'][method] for i, row in cases.items() if method in row['predictions']}
        views[method] = {'coverage_five': len(old), 'coverage_four': len(new),
                         'comparison': paired(new, old, truth) if new.keys() & old.keys() else None}
    report = {'subjects': cases, 'effect_of_view_omission': views,
              'four_views_vs_app': compare_methods(cases, METHODS, APP),
              'four_views_vs_calibrated_uv': compare_methods(cases, METHODS, CONTROL),
              'dense_stage_wall_seconds': {'uvfacefusion': execution_seconds(benchmark.uv),
                                           'vggtface': execution_seconds(benchmark.vgg)}}
    (root / 'ratio-results.json').write_text(json.dumps(report, indent=2) + '\n')
    for method, row in views.items():
        score = row['comparison']
        if score is not None:
            print(method, round(score['baseline']['mape'], 3), round(score['method']['mape'], 3),
                  'coverage', row['coverage_five'], 'to', row['coverage_four'])


if __name__ == '__main__':
    main()
