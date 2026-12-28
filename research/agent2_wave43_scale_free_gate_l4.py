"""Ablate scale and displacement magnitudes from the RDF-trained gate."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'
sys.path.insert(0,str(ROOT/'research')); sys.path.insert(0,str(ROOT/'scripts/agent2_colab'))
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24
import agent2_wave39_oof_reliability_gate_l4 as wave39
import agent2_wave42_normalized_scale_gate_l4 as wave42
import score_3dwf_l4 as scorer

def paired(a,b,seed):
 d=np.asarray(a,float)-np.asarray(b,float); rng=np.random.default_rng(seed); ix=rng.integers(0,len(d),size=(10000,len(d)))
 return {'mean':float(d.mean()),'ci95':[float(v) for v in np.quantile(d[ix].mean(1),[.025,.975])],'subjects':len(d),'resamples':10000}

def main():
 t=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('Wave43 requires Colab L4')
 rows=json.loads((OUT/'agent2_wave29_temporal_fallback_inputs.json').read_text())
 raw=np.memmap(OUT/'agent2_wave29_temporal_fallback_inputs.f32',mode='r',dtype='<f4')
 pred=np.memmap(OUT/'agent2_wave29_fallback_shrinkage_fused.f32',mode='r',dtype='<f4',shape=(len(rows),6,468,3))
 infos=wave17.load_cohorts(); safe,top=wave24.guard(np.stack((pred[:,0],pred[:,-1]),axis=1).copy(),rows,infos)
 vals={c:wave24.metrics_for(c,rows,safe,infos) for c in ('rdf232','rdf11')}
 by={c:{r['subject']:i for i,r in enumerate(rows) if r['cohort']==c and r['policy']=='cond'} for c in ('rdf232','rdf11')}
 cohorts={}
 for c in ('rdf232','rdf11'):
  subjects=sorted(by[c]); ix=np.asarray([by[c][s] for s in subjects]); X0=np.asarray([wave42.normalized_features(rows[i],raw,safe[i]) for i in ix]); X=X0[:,6:54]
  Y=np.asarray([[vals[c][i]['candidate'][m]-vals[c][i]['off'][m] for m in wave39.METRICS] for i in ix]); cohorts[c]=(subjects,ix,X,Y)
 subjects,ix,X,Y=cohorts['rdf232']; groups=np.asarray(subjects); oof=np.zeros_like(Y); chosen=np.zeros(len(ix),bool); folds=[]
 for f,(tr,ho) in enumerate(GroupKFold(n_splits=5).split(X,Y,groups),1):
  a=wave39.fit_alpha(X[tr],Y[tr],groups[tr]); m=make_pipeline(StandardScaler(),Ridge(alpha=a)).fit(X[tr],Y[tr]); q=m.predict(X[ho]); oof[ho]=q; chosen[ho]=q.mean(1)<0
  folds.append({'fold':f,'alpha':a,'selected':int(chosen[ho].sum()),'train':len(tr),'heldout':len(ho)})
 rows_oof=[{'off':vals['rdf232'][i]['off'],'candidate':vals['rdf232'][i]['candidate'],'useCandidate':bool(chosen[j])} for j,i in enumerate(ix)]
 base_rows=[{'off':vals['rdf232'][i]['off'],'candidate':vals['rdf232'][i]['candidate'],'useCandidate':False} for i in ix]
 oof_metrics=wave39.paired_metrics(rows_oof,base_rows,204300)
 alpha=wave39.fit_alpha(X,Y,groups); model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(X,Y)
 ls,lix,lX,lY=cohorts['rdf11']; le=model.predict(lX); lchosen=le.mean(1)<0
 lrows=[{'off':vals['rdf11'][i]['off'],'candidate':vals['rdf11'][i]['candidate'],'useCandidate':bool(lchosen[j])} for j,i in enumerate(lix)]
 lbase=[{'off':vals['rdf11'][i]['off'],'candidate':vals['rdf11'][i]['candidate'],'useCandidate':False} for i in lix]
 locked=wave39.paired_metrics(lrows,lbase,204350)
 ext=infos['3dwf']; erows=json.loads((OUT/'agent2_wave40_3dwf_rows.json').read_text()); ep=np.fromfile(OUT/'agent2_wave40_pairs.f32',dtype='<f4').reshape(len(erows),2,468,3)
 esafe,topo=wave24.guard(ep,erows,infos); ebytes=np.frombuffer(b''.join(np.asarray(ext['raw'][i],dtype='<f4').tobytes() for i in range(len(erows))),dtype='<f4')
 eX0=np.asarray([wave42.normalized_features(r,ebytes,esafe[i]) for i,r in enumerate(erows)]); eX=eX0[:,6:54]; ee=model.predict(eX); use=ee.mean(1)<0
 gated=np.where(use[:,None,None],esafe[:,1],esafe[:,0]); _,detail=scorer.summarize_surface({'B0':ext['b0'],'alwaysOn':esafe[:,1],'gate':gated},ext['manifest']['rows'],ext['faces'])
 scores={k:np.asarray([r['models'][k]['meanSymmetricChamferPercentIod'] for r in detail]) for k in ('B0','alwaysOn','gate')}
 z=np.abs(model.named_steps['standardscaler'].transform(eX))
 out={'experiment':'agent2_wave43_scale_free_gate','featureAblation':'removed normalized logFaceScale 6 summaries and 14 absolute candidate/off displacement summaries; retained 48 dimensionless view-shape and normalized-z features',
  'rdf232':{'subjects':len(subjects),'selected':int(chosen.sum()),'folds':folds,'gateVsOff':oof_metrics},
  'lockedRdf11':{'subjects':len(ls),'selected':int(lchosen.sum()),'gateVsOff':locked,'predictedDeltaMeanMm':le.mean(0).tolist()},
  'external3dwf':{'subjects':len(erows),'selected':int(use.sum()),'predictedDeltaMeanMm':ee.mean(0).tolist(),
   'gateVsB0':paired(scores['gate'],scores['B0'],204340),'gateVsAlwaysOn':paired(scores['gate'],scores['alwaysOn'],204341),
   'meanAbsFeatureZ':float(z.mean()),'maxAbsFeatureZ':float(z.max()),'subjectsAnyFeatureAbsZOver3':int((z>3).any(1).sum()),'retainedFlips':topo['3dwf']['retainedFlips']},
  'frozenAlpha':alpha,'bootstrapResamples':10000,'gpuName':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-t,3),'researchOnly':True,
  'scopeCaveat':'RDF-only fitting; 3DWF used only for zero-shot scoring. Auxiliary fixed-five Chamfer/IOD and synthetic sweep are not production validation.'}
 (OUT/'agent2_wave43_scale_free_gate_result.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__': main()
