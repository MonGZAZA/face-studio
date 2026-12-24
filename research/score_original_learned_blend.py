"""Select a blend of the original Face Studio readout and learned UV correction."""
import json
from pathlib import Path
import cv2
import numpy as np
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_learned_multiview_correction import ast_cases, extract_case
from score_mixed_domain_correction import load_real, weighted_ridge, pred, fresh_v1_truth


def fit(ast, rows, weight=.25):
    x = np.asarray([r['feature'] for r in ast + rows]); y = np.asarray([np.log(r['truth'] / r['raw']) for r in ast + rows])
    return weighted_ridge(x, y, np.r_[np.ones(len(ast)), np.full(len(rows), weight)])


def learned(model, rows):
    return np.asarray([r['raw'] for r in rows]) * np.exp(pred(model, np.asarray([r['feature'] for r in rows])))


def mape(p, rows): return float(np.mean(abs(p / np.asarray([r['truth'] for r in rows]) - 1)) * 100)


def load_pan(data, detector, template, faces, uvs, anchors):
    root = data / 'pan-shot-final'; manifest = json.loads((root / 'input-manifest.json').read_text()); refs = {str(r['subject']): float(r['truth_ratio']) for r in json.loads((root / 'contour-results.json').read_text())['rows']}; published = json.loads((root / 'ratio-results.json').read_text())['subjects']; run = data / 'dense-benchmark/uvfacefusion/pan-shot-final-all'; out=[]; original=[]
    for item in manifest['rows']:
        s=str(item['subject'])
        if s not in refs: continue
        frames=[cv2.imread(str(root/'captures'/s/f'{i}.png')) for i in range(5)]; raw,feat=extract_case(frames,run/'subjects'/s,template,faces,uvs,anchors,detector); out.append({'raw':raw,'feature':feat,'truth':refs[s]}); original.append(float(published[s]['predictions']['Original Face Studio']))
    return out, np.asarray(original)


def main(root=Path('research-data')):
    data=Path(root); detector=FaceLandmarks(data/'rtmpose-wflw.onnx'); assets=data/'UVFaceFusion/assets'; template,faces=read_ply(assets/'canonical_mesh_flame.ply'); uvs=np.load(assets/'canonical_mesh_flame_uvs.npy'); anchors=reference_anchors(template,faces,uvs); cross=json.loads((data/'cross-dataset-ratios.json').read_text()); held={s:float(e['reference']['measurements'][2]) for s,e in cross['multiface_heldout_cameras'].items()}; exp={s:float(e['reference']['measurements'][2]) for s,e in cross['multiface_expansion_cameras'].items()}; fresh={str(r['subject']):float(r['reference']['ratio']) for r in json.loads((data/'multiface-fresh-v2/contour-holdout-results-canny.json').read_text())['results']}; ast=ast_cases(data,detector,template,faces,uvs,anchors)
    groups={'heldout':load_real(data,'multiface-holdout',held,detector,template,faces,uvs,anchors),'expansion':load_real(data,'multiface-expansion',exp,detector,template,faces,uvs,anchors),'fresh-v1':load_real(data,'multiface-fresh-v1',fresh_v1_truth(data),detector,template,faces,uvs,anchors),'fresh-v2':load_real(data,'multiface-fresh-v2',fresh,detector,template,faces,uvs,anchors)}; groups={k:v for k,v in groups.items() if v}; real=[r for v in groups.values() for r in v]
    original={}
    original['heldout']={s:float(e['ratio_results']['Original Face Studio']['ratio']) for s,e in cross['multiface_heldout_cameras'].items() if 'Original Face Studio' in e['ratio_results']}; original['expansion']={s:float(e['ratio_results']['Original Face Studio']['ratio']) for s,e in cross['multiface_expansion_cameras'].items() if 'Original Face Studio' in e['ratio_results']}; prod={str(r['subject']):float(r['estimates']['Five views, photo settings']['ratio']) for r in json.loads((data/'multiface-fresh-v2/face-studio-production.json').read_text())['rows']}; original['fresh-v2']=prod
    alphas=np.linspace(0,1,21); cv={}
    for a in alphas:
        scores=[]
        for name in ('heldout','expansion','fresh-v2'):
            target=[r for r in groups[name] if r['subject'] in original[name]]; train=[r for other,rows in groups.items() if other!=name for r in rows]; model=fit(ast,train); lp=learned(model,target); op=np.asarray([original[name][r['subject']] for r in target]); scores.append(mape((1-a)*op+a*lp,target))
        cv[str(round(float(a),3))]={'mean_mape':float(np.mean(scores)),'cohort_mape':scores}
    chosen=min(alphas,key=lambda a:cv[str(round(float(a),3))]['mean_mape']); model=fit(ast,real); pan,pan_orig=load_pan(data,detector,template,faces,uvs,anchors); pan_learn=learned(model,pan); out={'chosen_alpha_learned':float(chosen),'cv':cv,'pan_original_mape_percent':mape(pan_orig,pan),'pan_learned_mape_percent':mape(pan_learn,pan),'pan_blend_mape_percent':mape((1-chosen)*pan_orig+chosen*pan_learn,pan)}; (data/'original-learned-blend.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))


if __name__=='__main__': main()
