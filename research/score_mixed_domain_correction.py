"""Evaluate mixed AST-Face and real-photo supervision for the residual head."""
import json
from pathlib import Path
import cv2,numpy as np
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_learned_multiview_correction import ast_cases,extract_case
from score_contour_fresh_v2 import triangulate

def weighted_ridge(x,y,w,lam=10.):
    mean=np.average(x,axis=0,weights=w); scale=np.sqrt(np.average((x-mean)**2,axis=0,weights=w)); scale[scale<1e-8]=1.; z=(x-mean)/scale; a=np.c_[np.ones(len(z)),z]; wa=w[:,None]; pen=np.diag([0.]+[lam]*z.shape[1]); wy=wa*y if np.ndim(y)>1 else w*y; beta=np.linalg.solve(a.T@(wa*a)+pen,a.T@wy); return mean,scale,beta
def pred(m,x): mean,scale,beta=m; return np.c_[np.ones(len(x)),(x-mean)/scale]@beta
def load_real(data,dataset,truth,detector,template,faces,uvs,anchors):
 root=data/dataset; manifest=json.loads((root/'input-manifest.json').read_text()); run=data/'dense-benchmark/uvfacefusion'/f'{dataset}-all'; out=[]
 for item in manifest['rows']:
  s=str(item['subject']);
  if s not in truth: continue
  frames=[cv2.imread(str(root/'captures'/s/f'{i}.png')) for i in range(5)]
  try:
   raw,feat=extract_case(frames,run/'subjects'/s,template,faces,uvs,anchors,detector)
  except ValueError:
   # Some real-photo captures do not contain enough valid UV correspondences
   # for the shared camera solver. Exclude them rather than silently changing
   # the feature definition or fabricating a fallback estimate.
   continue
  out.append({'raw':raw,'feature':feat,'truth':truth[s],'subject':s})
 return out
def fresh_v1_truth(data):
 root=data/'multiface-fresh-v1'; manifest=json.loads((root/'input-manifest.json').read_text()); marks=json.loads((root/'reference-marks.json').read_text()); out={}
 for item in manifest['rows']:
  marked=[marks[item['identity']][r['camera']] for r in item['annotation_photos']]; pts=triangulate(item['annotation_photos'],marked); out[str(item['subject'])]=float(np.linalg.norm(pts[0]-pts[1])/np.linalg.norm(pts[2]-pts[3]))
 return out
def main(root=Path('research-data')):
 data=Path(root); detector=FaceLandmarks(data/'rtmpose-wflw.onnx'); assets=data/'UVFaceFusion/assets'; template,faces=read_ply(assets/'canonical_mesh_flame.ply'); uvs=np.load(assets/'canonical_mesh_flame_uvs.npy'); anchors=reference_anchors(template,faces,uvs); ast=ast_cases(data,detector,template,faces,uvs,anchors); cross=json.loads((data/'cross-dataset-ratios.json').read_text()); held={s:float(e['reference']['measurements'][2]) for s,e in cross['multiface_heldout_cameras'].items()}; exp={s:float(e['reference']['measurements'][2]) for s,e in cross['multiface_expansion_cameras'].items()}; fresh={str(r['subject']):float(r['reference']['ratio']) for r in json.loads((data/'multiface-fresh-v2/contour-holdout-results-canny.json').read_text())['results']}; fresh1=fresh_v1_truth(data); groups={'heldout':load_real(data,'multiface-holdout',held,detector,template,faces,uvs,anchors),'expansion':load_real(data,'multiface-expansion',exp,detector,template,faces,uvs,anchors),'fresh-v1':load_real(data,'multiface-fresh-v1',fresh1,detector,template,faces,uvs,anchors),'fresh-v2':load_real(data,'multiface-fresh-v2',fresh,detector,template,faces,uvs,anchors)}; groups={k:v for k,v in groups.items() if v}; real=[r for group in groups.values() for r in group]
 panroot=data/'pan-shot-final'; manifest=json.loads((panroot/'input-manifest.json').read_text()); refs={str(r['subject']):float(r['truth_ratio']) for r in json.loads((panroot/'contour-results.json').read_text())['rows']}; run=data/'dense-benchmark/uvfacefusion/pan-shot-final-all'; pan=[]
 for item in manifest['rows']:
  s=str(item['subject']);
  if s not in refs: continue
  frames=[cv2.imread(str(panroot/'captures'/s/f'{i}.png')) for i in range(5)]; raw,feat=extract_case(frames,run/'subjects'/s,template,faces,uvs,anchors,detector); pan.append({'raw':raw,'feature':feat,'truth':refs[s]})
 out={}; cv={}
 for real_weight in (0.,.25,.5,1.,2.,4.):
  x=np.asarray([r['feature'] for r in ast]+[r['feature'] for r in real]); y=np.asarray([np.log(r['truth']/r['raw']) for r in ast]+[np.log(r['truth']/r['raw']) for r in real]); w=np.r_[np.ones(len(ast)),np.full(len(real),real_weight)]; model=weighted_ridge(x,y,w); pp=np.asarray([r['raw'] for r in pan])*np.exp(pred(model,np.asarray([r['feature'] for r in pan]))); truth=np.asarray([r['truth'] for r in pan]); out[str(real_weight)]={'pan_mape_percent':float(np.mean(abs(pp/truth-1))*100),'training_real_subjects':len(real)}
  scores=[]
  for target_name,target_rows in groups.items():
   train_real=[r for name,rows in groups.items() if name!=target_name for r in rows]; x=np.asarray([r['feature'] for r in ast]+[r['feature'] for r in train_real]); y=np.asarray([np.log(r['truth']/r['raw']) for r in ast]+[np.log(r['truth']/r['raw']) for r in train_real]); w=np.r_[np.ones(len(ast)),np.full(len(train_real),real_weight)]; model=weighted_ridge(x,y,w); pp=np.asarray([r['raw'] for r in target_rows])*np.exp(pred(model,np.asarray([r['feature'] for r in target_rows]))); truth=np.asarray([r['truth'] for r in target_rows]); scores.append(float(np.mean(abs(pp/truth-1))*100))
  cv[str(real_weight)]={'heldout_expansion_fresh_mean_mape':float(np.mean(scores)),'cohort_mape':scores}
 chosen=min((float(k) for k in cv),key=lambda k:cv[str(k)]['heldout_expansion_fresh_mean_mape']); train_real=real; x=np.asarray([r['feature'] for r in ast]+[r['feature'] for r in train_real]); y=np.asarray([np.log(r['truth']/r['raw']) for r in ast]+[np.log(r['truth']/r['raw']) for r in train_real]); w=np.r_[np.ones(len(ast)),np.full(len(train_real),chosen)]; model=weighted_ridge(x,y,w); pp=np.asarray([r['raw'] for r in pan])*np.exp(pred(model,np.asarray([r['feature'] for r in pan]))); truth=np.asarray([r['truth'] for r in pan]); result={'cv_by_real_weight':cv,'chosen_real_weight':chosen,'pan_mape_percent':float(np.mean(abs(pp/truth-1))*100),'pan_subjects':len(pan),'training_real_subjects':len(real),'exploratory_pan_sweep':out}; (data/'mixed-domain-correction.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
