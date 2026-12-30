from pathlib import Path

src = Path(__file__).with_name('agent2_w83_distinct_source_selector_ablation.py').read_text()
src = src.replace('W83', 'W84').replace('w83', 'w84')
src = src.replace('agent2_w84_distinct_source_selector_ablation_result.json', 'agent2_w84_random_distinct_selector_seed_sensitivity_result.json')
src = src.replace('agent2_w84_distinct_source_selector_ablation_progress.json', 'agent2_w84_random_distinct_selector_seed_sensitivity_progress.json')
src = src.replace(
    "random_selected = random_source_diverse_indices(frames, SEED + sid * 211)",
    "random_selected = [random_source_diverse_indices(frames, SEED + sid * 211 + draw * 7919) for draw in range(5)]")
src = src.replace(
    "random_raw_rows = [frames[i]['landmarks'].copy() for i in random_selected]",
    "random_raw_rows = [[frames[i]['landmarks'].copy() for i in selection] for selection in random_selected]")
src = src.replace(
    "random_views = lambda rows: [{'landmarks': lm.tolist(),\n                                      'width': frames[random_selected[j]]['width'],\n                                      'height': frames[random_selected[j]]['height'], 'weight': 1.0}\n                                     for j, lm in enumerate(rows)]",
    "random_views = lambda rows, selection: [{'landmarks': lm.tolist(),\n                                      'width': frames[selection[j]]['width'],\n                                      'height': frames[selection[j]]['height'], 'weight': 1.0}\n                                     for j, lm in enumerate(rows)]")
src = src.replace(
    "'randomDistinct': random_views(random_raw_rows)",
    ", ".join(f"'randomSeed{draw}': random_views(random_raw_rows[{draw}], random_selected[{draw}])" for draw in range(5)))
src = src.replace(
    "'randomSelectedSourceViewIdsForAuditOnly': [frames[i]['sourceView'] for i in random_selected],\n                         'randomSelectedYaw': [round(frames[i]['yaw'], 3) for i in random_selected],\n                         'randomArmFiveDistinctPhotos': len(set(frames[i]['sourceView'] for i in random_selected)) == 5,",
    "'randomSelectedSourceViewIdsForAuditOnly': [[frames[i]['sourceView'] for i in selection] for selection in random_selected],\n                         'randomSelectedYaw': [[round(frames[i]['yaw'], 3) for i in selection] for selection in random_selected],\n                         'randomArmFiveDistinctPhotos': all(len(set(frames[i]['sourceView'] for i in selection)) == 5 for selection in random_selected),")
old_methods = "('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'nonlocal', 'epipolar', 'shuffled', 'randomDistinct')"
new_methods = "('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'nonlocal', 'epipolar', 'shuffled', 'randomSeed0', 'randomSeed1', 'randomSeed2', 'randomSeed3', 'randomSeed4')"
src = src.replace(old_methods, new_methods)
src = src.replace("['raw','w70','w71','w72','w73','w74','local','nonlocal','epipolar','shuffled','randomDistinct']",
                  "['raw','w70','w71','w72','w73','w74','local','nonlocal','epipolar','shuffled','randomSeed0','randomSeed1','randomSeed2','randomSeed3','randomSeed4']")
src = src.replace('(232, 11, 468, 3)', '(232, 15, 468, 3)')
src = src.replace('(232, 11)', '(232, 15)')
src = src.replace('repeat(base[:, None], 11, axis=1)', 'repeat(base[:, None], 15, axis=1)')
src = src.replace("'all2552MeshesChecked': True", "'all3480MeshesChecked': True")
start = src.index('    comparisons = {}')
end = src.index('    result = {', start)
block = '''    random_methods = [f'randomSeed{k}' for k in range(5)]
    comparisons = {}
    for k, candidate in enumerate(random_methods):
        comparisons[f'yawMinus{candidate}'] = {
            key: boot_delta(metrics['raw'][key], metrics[candidate][key], SEED + 840 + 10 * k + j)
            for j, key in enumerate(metrics['raw'])}
    random_mean = {key: np.mean(np.stack([metrics[m][key] for m in random_methods], axis=0), axis=0)
                   for key in metrics['raw']}
    comparisons['yawMinusRandomSeedMean'] = {
        key: boot_delta(metrics['raw'][key], random_mean[key], SEED + 900 + j)
        for j, key in enumerate(metrics['raw'])}
    seed_variability = {key: {
        'meanWithinSubjectSeedSd': float(np.mean(np.std(np.stack([metrics[m][key] for m in random_methods], axis=0), axis=0, ddof=1))),
        'meanAcrossSubjectsPerSeed': {m: float(metrics[m][key].mean()) for m in random_methods}}
        for key in metrics['raw']}
    gates = {
        'fiveDistinctSourcePhotosForAllSubjectsAndSeeds': all(
            x['selectedDistinctSourceCount'] == 5 and x['randomArmFiveDistinctPhotos'] for x in support),
        'zeroRetainedTriangleFlips': retained_flip_count == 0,
    }
    result_status = 'characterization_complete' if all(gates.values()) else 'characterization_invalid'
'''
src = src[:start] + block + src[end:]
src = src.replace("'randomDistinctSelectorSeedRule': 'SEED + subject * 211, source IDs sampled without replacement',",
                  "'randomDistinctSelectorSeedRule': 'five draws; SEED + subject * 211 + draw * 7919; five source IDs sampled without replacement per draw',")
src = src.replace("'selectionRule': 'one cleanest detected trajectory instance per source photo, then five evenly spaced yaw quantiles; five distinct source IDs required',",
                  "'selectionRule': 'same five-view yaw-quantile arm as W83 plus five random distinct-source draws; each draw samples five IDs without replacement after per-source clean-frame selection',")
src = src.replace("'decisionGates': gates,", "'decisionGates': gates,\n        'randomSeedVariability': seed_variability,\n        'randomSeedMeanPerSubject': {key: [float(v) for v in values] for key, values in random_mean.items()},")
src = src.replace("'method': 'yaw-quantile raw and epipolar arms versus random distinct-source raw selector, plus W77 local/nonlocal controls;",
                  "'method': 'yaw-quantile raw versus five independently seeded random distinct-source raw selectors, with inherited W77 and W82 context arms;")
src = src.replace("'support': {'localSlotsWithNeighbors': local_support, 'nonlocalSlotsWithNeighbors': nonlocal_support, 'usableEpipolarPairs': epipolar_pairs_usable, 'totalEpipolarPairs': epipolar_pairs_total,",
                  "'support': {'localSlotsWithNeighbors': local_support, 'nonlocalSlotsWithNeighbors': nonlocal_support, 'usableEpipolarPairs': epipolar_pairs_usable, 'totalEpipolarPairs': epipolar_pairs_total,")
# W84 only needs the yaw arm and five random arms. Dropping inherited context
# arms from the Node payload keeps JSON below V8's single-string limit while
# preserving all W84 comparisons and topology checks.
all_method_tuple = "('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'nonlocal', 'epipolar', 'shuffled', 'randomSeed0', 'randomSeed1', 'randomSeed2', 'randomSeed3', 'randomSeed4')"
six_method_tuple = "('raw', 'randomSeed0', 'randomSeed1', 'randomSeed2', 'randomSeed3', 'randomSeed4')"
src = src.replace(all_method_tuple, six_method_tuple)
src = src.replace("['raw','w70','w71','w72','w73','w74','local','nonlocal','epipolar','shuffled','randomSeed0','randomSeed1','randomSeed2','randomSeed3','randomSeed4']",
                  "['raw','randomSeed0','randomSeed1','randomSeed2','randomSeed3','randomSeed4']")
src = src.replace("payload.append({'subject': sid, 'raw': views(raw_rows), 'w70': views(w70_local),\n                        'w71': views(w71_local), 'w72': views(w72_local), 'w73': views(w73_local), 'w74': views(w74_local),\n                        'local': views(local), 'nonlocal': views(nonlocal_rows), 'epipolar': views(epipolar_rows), 'randomSeed0': random_views(random_raw_rows[0], random_selected[0]), 'randomSeed1': random_views(random_raw_rows[1], random_selected[1]), 'randomSeed2': random_views(random_raw_rows[2], random_selected[2]), 'randomSeed3': random_views(random_raw_rows[3], random_selected[3]), 'randomSeed4': random_views(random_raw_rows[4], random_selected[4])})",
                  "payload.append({'subject': sid, 'raw': views(raw_rows),\n                        'randomSeed0': random_views(random_raw_rows[0], random_selected[0]), 'randomSeed1': random_views(random_raw_rows[1], random_selected[1]), 'randomSeed2': random_views(random_raw_rows[2], random_selected[2]), 'randomSeed3': random_views(random_raw_rows[3], random_selected[3]), 'randomSeed4': random_views(random_raw_rows[4], random_selected[4])})")
src = src.replace('(232, 15, 468, 3)', '(232, 6, 468, 3)').replace('(232, 15)', '(232, 6)')
src = src.replace('repeat(base[:, None], 15, axis=1)', 'repeat(base[:, None], 6, axis=1)')
src = src.replace("'all3480MeshesChecked': True", "'all1392MeshesChecked': True")
# Remove inherited local/epipolar/shuffled-control work: W84 is a selector-seed
# characterization and only its yaw plus five random arms belong in the result.
src = src.replace('"""W84: test robust five-view epipolar landmark denoising.',
                  '"""W84: quantify random distinct-source selector seed sensitivity.')
src = src.replace('    epipolar_pair_records = []\n', '')
start = src.index('        w70_local, _, w70_coverage =', src.index('def main'))
end = src.index('        raw_rows =', start)
src = src[:start] + '        coverage = {}\n' + src[end:]
start = src.index('        xyz = np.stack(raw_rows', src.index('def main'))
end = src.index('        views = lambda rows:', start)
src = src[:start] + src[end:]
start = src.index("        coverage['w70SlotsWithNeighbors']", src.index('def main'))
end = src.index("        coverage.update({'subject': sid", start)
src = src[:start] + src[end:]
src = src.replace("                         'randomArmFiveDistinctPhotos': all(len(set(frames[i]['sourceView'] for i in selection)) == 5 for selection in random_selected),\n                         'usableEpipolarPairs': good_pairs, 'totalEpipolarPairs': pair_total})",
                  "                         'randomArmFiveDistinctPhotos': all(len(set(frames[i]['sourceView'] for i in selection)) == 5 for selection in random_selected)})")
src = src.replace("                                            'localSlotsWithNeighbors': sum(x['localSlotsWithNeighbors'] for x in support),\n                                            'nonlocalSlotsWithNeighbors': sum(x['nonlocalSlotsWithNeighbors'] for x in support)}, indent=2) + '\\n')",
                  "                                            'randomArmsPerSubject': 5}, indent=2) + '\\n')")
src = src.replace("            print(f'W84 detected/processed {subject_index + 1}/232 subjects; '\n                  f'usable epipolar pairs={sum(x[\"usableEpipolarPairs\"] for x in support)}', flush=True)",
                  "            print(f'W84 detected/processed {subject_index + 1}/232 subjects', flush=True)")
start = src.index('    # Subject-level shuffled residual null:', src.index('def main'))
end = src.index('    detector.close()', start)
src = src[:start] + src[end:]
src = src.replace("                                            'localSlotsWithNeighbors': sum(x['localSlotsWithNeighbors'] for x in support),\n                                            'nonlocalSlotsWithNeighbors': sum(x['nonlocalSlotsWithNeighbors'] for x in support)}, indent=2) + '\\n')",
                  "                                            'randomArmsPerSubject': 5}, indent=2) + '\\n')")
src = src.replace("        'epipolarPairFitCoverage': {'usablePairs': epipolar_pairs_usable, 'totalPairs': epipolar_pairs_total, 'fraction': epipolar_pairs_usable / epipolar_pairs_total},\n        'epipolarDiagnostics': epipolar_pair_records,\n        'shuffledResidualPermutationSeed': SEED + 7901,\n", '')
src = src.replace("'method': 'yaw-quantile raw versus five independently seeded random distinct-source raw selectors, with inherited W77 and W82 context arms; robust cross-view fundamental-matrix correction of corresponding MediaPipe 468x2 landmarks with lambda=0.25 and 3px per-pair displacement cap; subject-deranged TTA-minus-raw residual null',\n        'localNeighborRule': 'W77 control: trajectory |dt|<=8 and estimated yaw gap<=40 degrees; at most two distinct-source neighbors per keyframe',\n        'controlRule': 'same-subject, distinct-source neighbors with estimated yaw gap<=40 degrees and |dt|>=10; deterministic seed per subject/keyframe; count matched to local support',",
                  "'method': 'one yaw-quantile raw arm versus five independently seeded random distinct-source raw arms; common per-source clean-frame rule and identical fusion/scoring',")
start = src.index("        'support': {'localSlotsWithNeighbors'", src.index('def main'))
end = src.index("        'absoluteMetrics':", start)
src = src[:start] + "        'support': {'randomDrawCount': 5, 'allFiveSourcePhotosDistinctPerDraw': all(x['randomArmFiveDistinctPhotos'] for x in support)},\n" + src[end:]
Path(__file__).with_name('agent2_w84_random_distinct_selector_seed_sensitivity.py').write_text(src)
