"""Leave-one-subject-out real-photo adaptation of the learned residual head."""
import json
from pathlib import Path
import numpy as np
from ratio_rtmpose import FaceLandmarks
from dense_ply_io import read_ply
from score_dense_benchmark import reference_anchors
from score_learned_multiview_correction import external_cases,extract_case,ridge_fit,ridge_predict

def main(root=Path('research-data')):
    data=Path(root); detector=FaceLandmarks(data/'rtmpose-wflw.onnx'); assets=data/'UVFaceFusion/assets'; template,faces=read_ply(assets/'canonical_mesh_flame.ply'); uvs=np.load(assets/'canonical_mesh_flame_uvs.npy'); anchors=reference_anchors(template,faces,uvs)
    rows=external_cases(data,'multiface-fresh-v2',detector,template,faces,uvs,anchors)+external_cases(data,'multiface-expansion',detector,template,faces,uvs,anchors)
    results=[]
    for target in rows:
        train=[r for r in rows if r is not target]; model=ridge_fit(np.asarray([r['feature'] for r in train]),np.asarray([np.log(r['truth']/r['raw']) for r in train]),10.); prediction=target['raw']*np.exp(ridge_predict(model,np.asarray([target['feature']]))[0]); results.append({'subject':target['subject'],'truth':target['truth'],'raw_error_percent':abs(target['raw']/target['truth']-1)*100,'adapted_error_percent':abs(prediction/target['truth']-1)*100,'prediction':float(prediction)})
    panroot=data/'pan-shot-final'; manifest=json.loads((panroot/'input-manifest.json').read_text()); contour=json.loads((panroot/'contour-results.json').read_text()); refs={str(r['subject']):float(r['truth_ratio']) for r in contour['rows']}; run=data/'dense-benchmark/uvfacefusion/pan-shot-final-all'; pan=[]
    for item in manifest['rows']:
        s=str(item['subject']);
        if s not in refs: continue
        frames=[__import__('cv2').imread(str(panroot/'captures'/s/f'{i}.png')) for i in range(5)]; raw,feat=extract_case(frames,run/'subjects'/s,template,faces,uvs,anchors,detector); pan.append((s,raw,feat,refs[s]))
    model=ridge_fit(np.asarray([r['feature'] for r in rows]),np.asarray([np.log(r['truth']/r['raw']) for r in rows]),10.); pan_pred=np.asarray([r[1] for r in pan])*np.exp(ridge_predict(model,np.asarray([r[2] for r in pan]))); pan_truth=np.asarray([r[3] for r in pan])
    pan_rows=[{'subject':i,'truth':float(t),'raw':float(r),'adapted':float(p),'raw_error_percent':float(abs(r/t-1)*100),'adapted_error_percent':float(abs(p/t-1)*100)} for (i,r,f,t),p in zip(pan,pan_pred)]
    delta=np.asarray([r['adapted_error_percent']-r['raw_error_percent'] for r in pan_rows])
    rng=np.random.default_rng(2719); samples=rng.integers(len(delta),size=(20000,len(delta))); ci=np.quantile(delta[samples].mean(1),[.025,.975]).tolist()
    pan_benchmark=json.loads((data/'pan-shot-final/ratio-results.json').read_text())['subjects']; compare_delta=np.asarray([r['adapted_error_percent']-float(pan_benchmark[str(r['subject'])]['absolute_relative_error_percent']['UVFaceFusion + AST-Face calibration']) for r in pan_rows]); compare_samples=rng.integers(len(compare_delta),size=(20000,len(compare_delta))); compare_ci=np.quantile(compare_delta[compare_samples].mean(1),[.025,.975]).tolist()
    out={'n':len(results),'raw_mape_percent':float(np.mean([r['raw_error_percent'] for r in results])),'adapted_mape_percent':float(np.mean([r['adapted_error_percent'] for r in results])),'rows':results,'pan_shot_transfer':{'n':len(pan),'raw_mape_percent':float(np.mean(abs(np.asarray([r[1] for r in pan])/pan_truth-1))*100),'adapted_mape_percent':float(np.mean(abs(pan_pred/pan_truth-1))*100),'paired_change_vs_raw_pp':float(delta.mean()),'paired_bootstrap_ci95_pp':ci,'change_vs_calibrated_uv_pp':float(compare_delta.mean()),'change_vs_calibrated_uv_bootstrap_ci95_pp':compare_ci,'rows':pan_rows}}
    (data/'real-adapted-correction.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))

if __name__=='__main__': main()
