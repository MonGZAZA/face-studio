"""Measure how real-photo training-set size affects the learned correction head."""
import json
from pathlib import Path
import cv2,numpy as np
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_learned_multiview_correction import extract_case,ridge_fit,ridge_predict

def load_cases(data,dataset,truth,detector,template,faces,uvs,anchors):
    root=data/dataset; manifest=json.loads((root/'input-manifest.json').read_text()); run=data/'dense-benchmark/uvfacefusion'/f'{dataset}-all'; rows=[]
    for item in manifest['rows']:
        s=str(item['subject']);
        if s not in truth: continue
        frames=[cv2.imread(str(root/'captures'/s/f'{i}.png')) for i in range(5)]; raw,feat=extract_case(frames,run/'subjects'/s,template,faces,uvs,anchors,detector); rows.append({'subject':s,'raw':raw,'feature':feat,'truth':truth[s],'dataset':dataset})
    return rows

def main(root=Path('research-data')):
    data=Path(root); detector=FaceLandmarks(data/'rtmpose-wflw.onnx'); assets=data/'UVFaceFusion/assets'; template,faces=read_ply(assets/'canonical_mesh_flame.ply'); uvs=np.load(assets/'canonical_mesh_flame_uvs.npy'); anchors=reference_anchors(template,faces,uvs); cross=json.loads((data/'cross-dataset-ratios.json').read_text())
    held={s:str(e['reference']['measurements'][2]) for s,e in cross['multiface_heldout_cameras'].items()}; exp={s:str(e['reference']['measurements'][2]) for s,e in cross['multiface_expansion_cameras'].items()}
    held={s:float(v) for s,v in held.items()}; exp={s:float(v) for s,v in exp.items()}; fresh={str(r['subject']):float(r['reference']['ratio']) for r in json.loads((data/'multiface-fresh-v2/contour-holdout-results-canny.json').read_text())['results']}
    cohorts={'heldout':load_cases(data,'multiface-holdout',held,detector,template,faces,uvs,anchors),'expansion':load_cases(data,'multiface-expansion',exp,detector,template,faces,uvs,anchors),'fresh':load_cases(data,'multiface-fresh-v2',fresh,detector,template,faces,uvs,anchors)}
    panroot=data/'pan-shot-final'; manifest=json.loads((panroot/'input-manifest.json').read_text()); pan_truth={str(r['subject']):float(r['truth_ratio']) for r in json.loads((panroot/'contour-results.json').read_text())['rows']}; run=data/'dense-benchmark/uvfacefusion/pan-shot-final-all'; pan=[]
    for item in manifest['rows']:
        s=str(item['subject']);
        if s not in pan_truth: continue
        frames=[cv2.imread(str(panroot/'captures'/s/f'{i}.png')) for i in range(5)]; raw,feat=extract_case(frames,run/'subjects'/s,template,faces,uvs,anchors,detector); pan.append({'subject':s,'raw':raw,'feature':feat,'truth':pan_truth[s]})
    outputs={}
    for names in (('heldout','expansion'),('heldout','expansion','fresh')):
        train=[r for n in names for r in cohorts[n]]; model=ridge_fit(np.asarray([r['feature'] for r in train]),np.asarray([np.log(r['truth']/r['raw']) for r in train]),10.); pred=np.asarray([r['raw'] for r in pan])*np.exp(ridge_predict(model,np.asarray([r['feature'] for r in pan]))); truth=np.asarray([r['truth'] for r in pan]); outputs['+'.join(names)]={'train_subjects':len(train),'pan_mape_percent':float(np.mean(abs(pred/truth-1))*100)}
    out={'training_size_sweep':outputs,'pan_subjects':len(pan)}; (data/'real-training-size-sweep.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))

if __name__=='__main__': main()
