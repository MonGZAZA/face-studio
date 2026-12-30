from pathlib import Path

src = Path(__file__).with_name('agent2_w84_random_distinct_selector_seed_sensitivity.py').read_text()
src = src.replace('W84', 'W85').replace('w84', 'w85')
src = src.replace('agent2_w85_distinct_source_selector_ablation', 'agent2_w85_image_only_within_source_quality_selection')
src = src.replace('agent2_w85_random_distinct_selector_seed_sensitivity_result.json', 'agent2_w85_image_only_within_source_quality_selection_result.json')
src = src.replace('agent2_w85_random_distinct_selector_seed_sensitivity_progress.json', 'agent2_w85_image_only_within_source_quality_selection_progress.json')
src = src.replace('"""W85: quantify random distinct-source selector seed sensitivity.', '"""W85: evaluate image-only representative selection within fixed source photos.')

quality_helper = r'''
def image_quality_representatives(frames, source_ids):
    """Choose one frame per fixed source ID using only RGB and face landmarks."""
    sharp = []
    eye_open = []
    for frame in frames:
        rgb = frame['rgb']
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        lm = frame['landmarks']
        h, w = gray.shape
        x0, y0 = np.min(lm[:, :2], axis=0)
        x1, y1 = np.max(lm[:, :2], axis=0)
        pad_x = 0.10 * max(float(x1 - x0), 1.0)
        pad_y = 0.10 * max(float(y1 - y0), 1.0)
        xa = max(0, int(math.floor(x0 - pad_x)))
        xb = min(w, int(math.ceil(x1 + pad_x)))
        ya = max(0, int(math.floor(y0 - pad_y)))
        yb = min(h, int(math.ceil(y1 + pad_y)))
        crop = gray[ya:yb, xa:xb]
        if crop.size < 64 or min(crop.shape) < 8:
            crop = gray
        sharp.append(float(np.log(max(float(cv2.Laplacian(crop, cv2.CV_64F).var()), 1e-3))))
        left_w = max(float(np.linalg.norm(lm[33, :2] - lm[133, :2])), 1e-3)
        right_w = max(float(np.linalg.norm(lm[362, :2] - lm[263, :2])), 1e-3)
        left_open = float(np.linalg.norm(lm[159, :2] - lm[145, :2]) / left_w)
        right_open = float(np.linalg.norm(lm[386, :2] - lm[374, :2]) / right_w)
        eye_open.append(0.5 * (left_open + right_open))

    def robust_z(values):
        values = np.asarray(values, dtype=np.float64)
        med = float(np.median(values))
        mad = float(np.median(np.abs(values - med)))
        scale = 1.4826 * mad
        if scale < 1e-6:
            scale = max(float(np.std(values)), 1e-6)
        return (values - med) / scale

    sharp_z = robust_z(sharp)
    eye_z = robust_z(eye_open)
    score = sharp_z + 0.5 * eye_z
    chosen = []
    audit = []
    for source_id in source_ids:
        candidates = [i for i, f in enumerate(frames) if int(f['sourceView']) == int(source_id)]
        if not candidates:
            raise RuntimeError(f'W85 has no detected instance for fixed source photo {source_id}.')
        best = max(candidates, key=lambda i: (float(score[i]), hashlib.sha256(frames[i]['rgb'].tobytes()).digest()))
        chosen.append(best)
        audit.append({'sourceViewIdForAuditOnly': int(source_id),
                      'selectedTForAuditOnly': int(frames[best]['t']),
                      'selectedYaw': round(float(frames[best]['yaw']), 4),
                      'logFaceCropLaplacianVariance': round(float(sharp[best]), 6),
                      'eyeOpenness': round(float(eye_open[best]), 6),
                      'sharpnessRobustZ': round(float(sharp_z[best]), 6),
                      'eyeOpennessRobustZ': round(float(eye_z[best]), 6),
                      'fixedWeightedScore': round(float(score[best]), 6)})
    if len(chosen) != 5 or len({int(frames[i]['sourceView']) for i in chosen}) != 5:
        raise RuntimeError('W85 image-only selector did not preserve five distinct source photos.')
    return chosen, audit


'''
src = src.replace('def sampson_distance(F, p1, p2):\n', quality_helper + 'def sampson_distance(F, p1, p2):\n')

start = src.index('        selected = source_diverse_indices(frames)', src.index('def main'))
end = src.index('        support.append(coverage)', start) + len('        support.append(coverage)')
replacement = '''        selected = source_diverse_indices(frames)
        selected_source_ids = [int(frames[i]['sourceView']) for i in selected]
        image_selected, quality_audit = image_quality_representatives(frames, selected_source_ids)
        raw_rows = [frames[i]['landmarks'].copy() for i in selected]
        image_rows = [frames[i]['landmarks'].copy() for i in image_selected]
        def views(rows, indices):
            return [{'landmarks': lm.tolist(), 'width': frames[indices[j]]['width'],
                     'height': frames[indices[j]]['height'], 'weight': 1.0}
                    for j, lm in enumerate(rows)]
        payload.append({'subject': sid, 'raw': views(raw_rows, selected),
                        'imageQuality': views(image_rows, image_selected)})
        coverage = {'subject': sid, 'detectedFrames': len(frames),
                    'sequenceSelectorTForAuditOnly': [int(frames[i]['t']) for i in selected],
                    'sequenceSelectorYaw': [round(float(frames[i]['yaw']), 4) for i in selected],
                    'sequenceSelectorSourceIdsForAuditOnly': selected_source_ids,
                    'sequenceSelectorDistinctSourceCount': len(set(selected_source_ids)),
                    'imageQualitySourceIdsForAuditOnly': [int(frames[i]['sourceView']) for i in image_selected],
                    'imageQualitySelectionAudit': quality_audit,
                    'sameFiveSourceIds': selected_source_ids == [int(frames[i]['sourceView']) for i in image_selected]}
        support.append(coverage)'''
src = src[:start] + replacement + src[end:]

src = src.replace("'randomArmsPerSubject': 5", "'methodsPerSubject': 2")
src = src.replace("print(f'W85 detected/processed {subject_index + 1}/232 subjects', flush=True)", "print(f'W85 detected/processed {subject_index + 1}/232 subjects', flush=True)")
method_tuple = "('raw', 'randomSeed0', 'randomSeed1', 'randomSeed2', 'randomSeed3', 'randomSeed4')"
src = src.replace(method_tuple, "('raw', 'imageQuality')")
src = src.replace("['raw','randomSeed0','randomSeed1','randomSeed2','randomSeed3','randomSeed4']", "['raw','imageQuality']")
src = src.replace('(232, 6, 468, 3)', '(232, 2, 468, 3)').replace('(232, 6)', '(232, 2)')
src = src.replace('repeat(base[:, None], 6, axis=1)', 'repeat(base[:, None], 2, axis=1)')
src = src.replace("'all1392MeshesChecked': True", "'all464MeshesChecked': True")

start = src.index('    random_methods =', src.index('def main'))
end = src.index('    result = {', start)
block = '''    comparisons = {'imageQualityMinusSequenceAware': {
        key: boot_delta(metrics['imageQuality'][key], metrics['raw'][key], SEED + 850 + j)
        for j, key in enumerate(metrics['raw'])}}
    gates = {
        'sameFiveDistinctSourceIdsForAllSubjects': all(
            x['sequenceSelectorDistinctSourceCount'] == 5 and x['sameFiveSourceIds'] for x in support),
        'zeroRetainedTriangleFlips': retained_flip_count == 0,
    }
    result_status = 'characterization_complete' if all(gates.values()) else 'characterization_invalid'
'''
src = src[:start] + block + src[end:]
src = src.replace("'experiment': 'agent2_w85_distinct_source_selector_ablation',", "'experiment': 'agent2_w85_image_only_within_source_quality_selection',")
src = src.replace("'randomDistinctSelectorSeedRule': 'five draws; SEED + subject * 211 + draw * 7919; five source IDs sampled without replacement per draw',\n        'selectionRule': 'same five-view yaw-quantile arm as W83 plus five random distinct-source draws; each draw samples five IDs without replacement after per-source clean-frame selection',",
                  "'selectionRule': 'fixed five source IDs from W82 yaw-quantile selector; compare sequence-aware clean frame with image-only representative within each same source photo',\n        'imageOnlyScore': 'robust z(log(face-crop Laplacian variance)) + 0.5 * robust z(mean left/right eye openness); robust normalization over detected trajectory instances within subject; no time index, stress label, target, calibration, or identity input',")
src = src.replace("'method': 'one yaw-quantile raw arm versus five independently seeded random distinct-source raw arms; common per-source clean-frame rule and identical fusion/scoring',\n        'support': {'randomDrawCount': 5, 'allFiveSourcePhotosDistinctPerDraw': all(x['randomArmFiveDistinctPhotos'] for x in support)},",
                  "'method': 'image-only representative minus sequence-aware representative over the same five source-photo IDs per subject',\n        'support': {'sameFiveSourceIdsForAllSubjects': all(x['sameFiveSourceIds'] for x in support)},")
src = src.replace("        'randomSeedVariability': seed_variability,\n        'randomSeedMeanPerSubject': {key: [float(v) for v in values] for key, values in random_mean.items()},\n", '')
src = src.replace("'W85 requires exactly 232 unique RDF training subjects.'", "'W85 requires exactly 232 unique RDF training subjects.'")
Path(__file__).with_name('agent2_w85_image_only_within_source_quality_selection.py').write_text(src)
