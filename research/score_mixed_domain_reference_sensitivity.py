"""Reference-interval sensitivity for the leakage-safe mixed-domain head."""
import json
from pathlib import Path
import numpy as np
from score_mixed_domain_correction import load_real,weighted_ridge,pred,fresh_v1_truth
from score_learned_multiview_correction import ast_cases,extract_case
from ratio_rtmpose import FaceLandmarks
from dense_ply_io import read_ply
from score_dense_benchmark import reference_anchors
import cv2

def main(root=Path('research-data')):
 data=Path(root); detector=FaceLandmarks(data/'rtmpose-wflw.onnx'); assets=data/'UVFaceFusion/assets'; template,faces=read_ply(assets/'canonical_mesh_flame.ply'); uvs=np.load(assets/'canonical_mesh_flame_uvs.npy'); anchors=reference_anchors(template,faces,uvs); cross=json.loads((data/'cross-dataset-ratios.json').read_text()); held={s:float(e['reference']['measurements'][2]) for s,e in cross['multiface_heldout_cameras'].items()}; exp={s:float(e['reference']['measurements'][2]) for s,e in cross['multiface_expansion_cameras'].items()}; fresh={str(r['subject']):float(r['reference']['ratio']) for r in json.loads((data/'multiface-fresh-v2/contour-holdout-results-canny.json').read_text())['results']}; fresh1=fresh_v1_truth(data); real=load_real(data,'multiface-holdout',held,detector,template,faces,uvs,anchors)+load_real(data,'multiface-expansion',exp,detector,template,faces,uvs,anchors)+load_real(data,'multiface-fresh-v1',fresh1,detector,template,faces,uvs,anchors)+load_real(data,'multiface-fresh-v2',fresh,detector,template,faces,uvs,anchors); ast=ast_cases(data,detector,template,faces,uvs,anchors); selected=json.loads((data/'mixed-domain-correction.json').read_text()); real_weight=float(selected['chosen_real_weight'])
 panroot=data/'pan-shot-final'; manifest=json.loads((panroot/'input-manifest.json').read_text()); refs={str(r['subject']):float(r['truth_ratio']) for r in json.loads((panroot/'contour-results.json').read_text())['rows']}; run=data/'dense-benchmark/uvfacefusion/pan-shot-final-all'; pan=[]
 for item in manifest['rows']:
  s=str(item['subject']);
  if s not in refs: continue
  frames=[cv2.imread(str(panroot/'captures'/s/f'{i}.png')) for i in range(5)]; raw,feat=extract_case(frames,run/'subjects'/s,template,faces,uvs,anchors,detector); pan.append({'subject':s,'raw':raw,'feature':feat,'truth':refs[s]})
 x=np.asarray([r['feature'] for r in ast]+[r['feature'] for r in real]); y=np.asarray([np.log(r['truth']/r['raw']) for r in ast]+[np.log(r['truth']/r['raw']) for r in real]); model=weighted_ridge(x,y,np.r_[np.ones(len(ast)),np.full(len(real),real_weight)]); pp=np.asarray([r['raw'] for r in pan])*np.exp(pred(model,np.asarray([r['feature'] for r in pan]))); bench=json.loads((data/'pan-shot-final/ratio-results.json').read_text())['subjects']; rng=np.random.default_rng(2719); draws=[]
 for _ in range(50000):
  a=[];u=[]
  for r,p in zip(pan,pp):
   lo,hi=bench[r['subject']]['reference']['ratio_interval']; t=rng.uniform(lo,hi); a.append(abs(p/t-1)*100); u.append(abs(bench[r['subject']]['predictions']['UVFaceFusion + AST-Face calibration']/t-1)*100)
  draws.append(np.mean(np.asarray(a)-np.asarray(u)))
 out={'adapted_nominal_mape_percent':float(np.mean(abs(pp/np.asarray([r['truth'] for r in pan])-1))*100),'uv_nominal_mape_percent':22.789321078893913,'real_training_subjects':len(real),'real_weight':real_weight,'reference_interval_adapted_minus_uv_mean_pp':float(np.mean(draws)),'reference_interval_ci95_pp':np.quantile(draws,[.025,.975]).tolist()}; (data/'mixed-domain-reference-sensitivity.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
