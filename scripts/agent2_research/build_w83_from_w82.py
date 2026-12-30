from pathlib import Path

src = Path(__file__).with_name('agent2_w82_distinct_source_epipolar_denoising.py').read_text()
src = src.replace('W82', 'W83')
src = src.replace('agent2_w82_distinct_source_epipolar_denoising', 'agent2_w83_distinct_source_selector_ablation')

random_selector = '''
def random_source_diverse_indices(frames, seed):
    groups = {}
    for idx, frame in enumerate(frames):
        t = int(frame['t'])
        scale = 0.90 + 0.20 * (0.5 + 0.5 * math.sin(2 * math.pi * (t / 29.0) + 0.4))
        penalty = 3.0 * int(t in (5, 6, 17, 18, 26)) + 2.0 * int(t in (10, 11, 24))
        groups.setdefault(int(frame['sourceView']), []).append((abs(scale - 1.0) + penalty, idx))
    ids = sorted(groups)
    if len(ids) < 5:
        raise RuntimeError(f'W83 random arm has only {len(ids)} detected source photos.')
    reps = {source: min(groups[source])[1] for source in ids}
    rng = np.random.default_rng(seed)
    chosen_ids = rng.choice(np.asarray(ids, dtype=np.int64), size=5, replace=False)
    chosen = sorted(int(reps[int(source)]) for source in chosen_ids)
    if len({int(frames[k]['sourceView']) for k in chosen}) != 5:
        raise RuntimeError('W83 random selector did not produce five distinct sources.')
    return chosen


'''
src = src.replace('def sampson_distance(F, p1, p2):\n', random_selector + 'def sampson_distance(F, p1, p2):\n')
src = src.replace("selected = source_diverse_indices(frames)", "selected = source_diverse_indices(frames)\n        random_selected = random_source_diverse_indices(frames, SEED + sid * 211)")
src = src.replace("raw_rows = [frames[i]['landmarks'].copy() for i in selected]", "raw_rows = [frames[i]['landmarks'].copy() for i in selected]\n        random_raw_rows = [frames[i]['landmarks'].copy() for i in random_selected]")
src = src.replace("        views = lambda rows: [{'landmarks': lm.tolist(),\n                               'width': frames[selected[j]]['width'],\n                               'height': frames[selected[j]]['height'], 'weight': 1.0}\n                              for j, lm in enumerate(rows)]", "        views = lambda rows: [{'landmarks': lm.tolist(),\n                               'width': frames[selected[j]]['width'],\n                               'height': frames[selected[j]]['height'], 'weight': 1.0}\n                              for j, lm in enumerate(rows)]\n        random_views = lambda rows: [{'landmarks': lm.tolist(),\n                                      'width': frames[random_selected[j]]['width'],\n                                      'height': frames[random_selected[j]]['height'], 'weight': 1.0}\n                                     for j, lm in enumerate(rows)]")
src = src.replace("'epipolar': views(epipolar_rows)})", "'epipolar': views(epipolar_rows), 'randomDistinct': random_views(random_raw_rows)})")
src = src.replace("'selectedDistinctSourceCount': len(set(frames[i]['sourceView'] for i in selected)),", "'selectedDistinctSourceCount': len(set(frames[i]['sourceView'] for i in selected)),\n                         'randomSelectedSourceViewIdsForAuditOnly': [frames[i]['sourceView'] for i in random_selected],\n                         'randomSelectedYaw': [round(frames[i]['yaw'], 3) for i in random_selected],\n                         'randomArmFiveDistinctPhotos': len(set(frames[i]['sourceView'] for i in random_selected)) == 5,")
src = src.replace("'sourceFrameDuplicatesAudited': True, 'fiveDistinctSourcePhotosPerFusion': True", "'sourceFrameDuplicatesAudited': True, 'fiveDistinctSourcePhotosPerFusion': True, 'randomArmFiveDistinctPhotosForAllSubjects': all(x['randomArmFiveDistinctPhotos'] for x in support)")

src = src.replace("'epipolar','shuffled']", "'epipolar','shuffled','randomDistinct']")
src = src.replace("'epipolar', 'shuffled')", "'epipolar', 'shuffled', 'randomDistinct')")
src = src.replace("(232, 10, 468, 3)", "(232, 11, 468, 3)")
src = src.replace("(232, 10)", "(232, 11)")
src = src.replace("repeat(base[:, None], 10, axis=1)", "repeat(base[:, None], 11, axis=1)")
src = src.replace("for m in ('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'nonlocal', 'epipolar', 'shuffled')", "for m in ('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'nonlocal', 'epipolar', 'shuffled', 'randomDistinct')")
src = src.replace("for j, method in enumerate(('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'nonlocal', 'epipolar', 'shuffled'))", "for j, method in enumerate(('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'nonlocal', 'epipolar', 'shuffled', 'randomDistinct'))")
src = src.replace("('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'nonlocal', 'epipolar', 'shuffled')", "('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'nonlocal', 'epipolar', 'shuffled', 'randomDistinct')")
src = src.replace("'all2320MeshesChecked': True", "'all2552MeshesChecked': True")
src = src.replace("'selectedRgbViewCountPerFusion': 5,", "'selectedRgbViewCountPerFusion': 5,\n        'randomDistinctSelectorSeedRule': 'SEED + subject * 211, source IDs sampled without replacement',")
src = src.replace("'method': 'single-scale baseline, W77 local/nonlocal controls, and robust cross-view fundamental-matrix correction", "'method': 'yaw-quantile raw and epipolar arms versus random distinct-source raw selector, plus W77 local/nonlocal controls; robust cross-view fundamental-matrix correction")

start = src.index('    gates = {')
end = src.index("    result_status =", start)
gates = '''    gates = {
        'fiveDistinctSourcePhotosForAllSubjects': all(x['selectedDistinctSourceCount'] == 5 and x['randomArmFiveDistinctPhotos'] for x in support),
        'yawSelectorScanGainOverRandomDistinct': comparisons['rawMinusRandomDistinct']['scanRmsMm']['ci95'][1] < 0,
        'wholeFaceNoninferiorWithin0p05mm': comparisons['rawMinusRandomDistinct']['wholeMm']['ci95'][1] <= 0.05,
        'noseNoninferiorWithin0p05mm': comparisons['rawMinusRandomDistinct']['noseMm']['ci95'][1] <= 0.05,
        'refRatioNoClearRegression': comparisons['rawMinusRandomDistinct']['refRatioApePct']['ci95'][1] <= 0,
        'baryRefNoClearRegression': comparisons['rawMinusRandomDistinct']['baryRefApePct']['ci95'][1] <= 0,
        'zeroRetainedTriangleFlips': retained_flip_count == 0,
    }
'''
src = src[:start] + gates + src[end:]
src = src.replace("comparisons = {}\n", "comparisons = {}\n    comparisons['rawMinusRandomDistinct'] = {\n        key: boot_delta(metrics['raw'][key], metrics['randomDistinct'][key], SEED + 820 + j)\n        for j, key in enumerate(metrics['raw'])}\n")

out = Path(__file__).with_name('agent2_w83_distinct_source_selector_ablation.py')
out.write_text(src)
