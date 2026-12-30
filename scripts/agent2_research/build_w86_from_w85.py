from pathlib import Path
src = Path(__file__).with_name('agent2_w85_image_only_within_source_quality_selection.py').read_text()
src = src.replace('W85', 'W86').replace('w85', 'w86')
src = src.replace('agent2_w86_image_only_within_source_quality_selection', 'agent2_w86_image_only_score_component_ablation')
src = src.replace('"""W86: evaluate image-only representative selection within fixed source photos.', '"""W86: ablate image-only frame quality score components on fixed source photos.')

start=src.index('def image_quality_representatives(')
end=src.index('def sampson_distance(',start)
helper=r'''def image_quality_representatives(frames, source_ids):
    """Return sharpness-only, eye-only, and combined picks within fixed IDs."""
    sharp, eye_open = [], []
    for frame in frames:
        rgb = frame['rgb']
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        lm = frame['landmarks']
        h, w = gray.shape
        x0, y0 = np.min(lm[:, :2], axis=0)
        x1, y1 = np.max(lm[:, :2], axis=0)
        pad_x = 0.10 * max(float(x1 - x0), 1.0)
        pad_y = 0.10 * max(float(y1 - y0), 1.0)
        xa, xb = max(0, int(math.floor(x0-pad_x))), min(w, int(math.ceil(x1+pad_x)))
        ya, yb = max(0, int(math.floor(y0-pad_y))), min(h, int(math.ceil(y1+pad_y)))
        crop = gray[ya:yb, xa:xb]
        if crop.size < 64 or min(crop.shape) < 8:
            crop = gray
        sharp.append(float(np.log(max(float(cv2.Laplacian(crop, cv2.CV_64F).var()), 1e-3))))
        lw=max(float(np.linalg.norm(lm[33,:2]-lm[133,:2])),1e-3)
        rw=max(float(np.linalg.norm(lm[362,:2]-lm[263,:2])),1e-3)
        eye_open.append(0.5*(float(np.linalg.norm(lm[159,:2]-lm[145,:2])/lw)+
                             float(np.linalg.norm(lm[386,:2]-lm[374,:2])/rw)))
    def robust_z(values):
        values=np.asarray(values,dtype=np.float64)
        med=float(np.median(values)); scale=1.4826*float(np.median(np.abs(values-med)))
        if scale<1e-6: scale=max(float(np.std(values)),1e-6)
        return (values-med)/scale
    sharp_z, eye_z = robust_z(sharp), robust_z(eye_open)
    scores={'sharpnessOnly':sharp_z,'eyeOpennessOnly':eye_z,'combined':sharp_z+0.5*eye_z}
    picks={name:[] for name in scores}; audits=[]
    for source_id in source_ids:
        candidates=[i for i,f in enumerate(frames) if int(f['sourceView'])==int(source_id)]
        if not candidates: raise RuntimeError(f'W86 missing fixed source photo {source_id}.')
        row={'sourceViewIdForAuditOnly':int(source_id),'arms':{}}
        for name, score in scores.items():
            best=max(candidates,key=lambda i:(float(score[i]),hashlib.sha256(frames[i]['rgb'].tobytes()).digest()))
            picks[name].append(best)
            row['arms'][name]={'selectedTForAuditOnly':int(frames[best]['t']),
                'selectedYaw':round(float(frames[best]['yaw']),4),
                'logFaceCropLaplacianVariance':round(float(sharp[best]),6),
                'eyeOpenness':round(float(eye_open[best]),6),
                'sharpnessRobustZ':round(float(sharp_z[best]),6),
                'eyeOpennessRobustZ':round(float(eye_z[best]),6),
                'fixedWeightedScore':round(float(score[best]),6)}
        audits.append(row)
    for name, indices in picks.items():
        if len(indices)!=5 or len({int(frames[i]['sourceView']) for i in indices})!=5:
            raise RuntimeError(f'W86 {name} selector failed to preserve five unique photos.')
    return picks, audits


'''
src=src[:start]+helper+src[end:]
# Rename the list before calculating source offsets so edits cannot shift them.
src=src.replace('payload, support = [], []','payload_list, support = [], []')
start=src.index('        selected = source_diverse_indices(frames)',src.index('def main'))
end=src.index('        support.append(coverage)',start)+len('        support.append(coverage)')
replacement='''        selected = source_diverse_indices(frames)
        selected_source_ids = [int(frames[i]['sourceView']) for i in selected]
        quality_picks, quality_audit = image_quality_representatives(frames, selected_source_ids)
        raw_rows = [frames[i]['landmarks'].copy() for i in selected]
        rows_by_arm = {name:[frames[i]['landmarks'].copy() for i in indices]
                       for name,indices in quality_picks.items()}
        def views(rows, indices):
            return [{'landmarks':lm.tolist(),'width':frames[indices[j]]['width'],
                     'height':frames[indices[j]]['height'],'weight':1.0}
                    for j,lm in enumerate(rows)]
        payload={'subject':sid,'raw':views(raw_rows,selected)}
        payload.update({name:views(rows,quality_picks[name]) for name,rows in rows_by_arm.items()})
        payload_rows = payload
        payload = payload_rows
        ids_match = all(selected_source_ids == [int(frames[i]['sourceView']) for i in quality_picks[name]]
                        for name in quality_picks)
        coverage={'subject':sid,'detectedFrames':len(frames),
                  'sequenceSelectorTForAuditOnly':[int(frames[i]['t']) for i in selected],
                  'sequenceSelectorYaw':[round(float(frames[i]['yaw']),4) for i in selected],
                  'sequenceSelectorSourceIdsForAuditOnly':selected_source_ids,
                  'sequenceSelectorDistinctSourceCount':len(set(selected_source_ids)),
                  'qualitySelectionAudit':quality_audit,'sameFiveSourceIds':ids_match}
        payload_list.append(payload)
        support.append(coverage)'''
src=src[:start]+replacement+src[end:]
src=src.replace('fused = run_fuse_shape(payload)', 'fused = run_fuse_shape(payload_list)')
src=src.replace("'imageQuality': views(image_rows, image_selected)", "'imageQuality': views(image_rows, image_selected)")
# The old two-arm W85 payload construction is fully replaced above; method names now four arms.
src=src.replace("('raw', 'imageQuality')", "('raw', 'sharpnessOnly', 'eyeOpennessOnly', 'combined')")
src=src.replace("['raw','imageQuality']", "['raw','sharpnessOnly','eyeOpennessOnly','combined']")
src=src.replace('(232, 2, 468, 3)', '(232, 4, 468, 3)').replace('(232, 2)', '(232, 4)')
src=src.replace('repeat(base[:, None], 2, axis=1)', 'repeat(base[:, None], 4, axis=1)')
src=src.replace("'all464MeshesChecked': True", "'all928MeshesChecked': True")
src=src.replace("'methodsPerSubject': 2", "'methodsPerSubject': 4")
start=src.index('    comparisons = {',src.index('def main'))
end=src.index('    result = {',start)
block='''    image_methods=('sharpnessOnly','eyeOpennessOnly','combined')
    comparisons={f'{method}MinusSequenceAware':{
        key:boot_delta(metrics[method][key],metrics['raw'][key],SEED+860+arm*10+j)
        for j,key in enumerate(metrics['raw'])}
        for arm,method in enumerate(image_methods)}
    gates={'sameFiveDistinctSourceIdsForAllSubjects':all(
        x['sequenceSelectorDistinctSourceCount']==5 and x['sameFiveSourceIds'] for x in support),
        'zeroRetainedTriangleFlips':retained_flip_count==0}
    result_status='characterization_complete' if all(gates.values()) else 'characterization_invalid'
'''
src=src[:start]+block+src[end:]
src=src.replace("'experiment': 'agent2_w86_image_only_within_source_quality_selection',", "'experiment': 'agent2_w86_image_only_score_component_ablation',")
src=src.replace("'selectionRule': 'fixed five source IDs from W82 yaw-quantile selector; compare sequence-aware clean frame with image-only representative within each same source photo',\n        'imageOnlyScore': 'robust z(log(face-crop Laplacian variance)) + 0.5 * robust z(mean left/right eye openness); robust normalization over detected trajectory instances within subject; no time index, stress label, target, calibration, or identity input',",
"'selectionRule':'same five source IDs from W82 yaw-quantile selector across sequence-aware baseline and all three image-only component arms',\n        'imageOnlyScores':{'sharpnessOnly':'robust z(log face-crop Laplacian variance)','eyeOpennessOnly':'robust z(mean left/right lid-gap-to-eye-width ratio)','combined':'sharpness z + 0.5 * eye-openness z','normalization':'per-subject median and 1.4826*MAD over detected trajectory instances; standard deviation fallback when MAD is degenerate','forbiddenInputs':'time index, injected stress labels, identity, target scan, camera calibration'},")
src=src.replace("'method': 'image-only representative minus sequence-aware representative over the same five source-photo IDs per subject',",
"'method':'sharpness-only, eye-openness-only and W85 combined image-only representatives versus sequence-aware baseline on the same five source IDs',")
Path(__file__).with_name('agent2_w86_image_only_score_component_ablation.py').write_text(src)
