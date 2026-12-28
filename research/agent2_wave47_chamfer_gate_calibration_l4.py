"""Calibration audit for the Wave46 RDF-Chamfer gate and 3DWF transfer."""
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
import agent2_wave46_chamfer_metric_gate_l4 as wave46
import score_3dwf_l4 as scorer

def describe(pred,obs):
 p=np.asarray(pred,float); y=np.asarray(obs,float); err=p-y
 return {'n':len(y),'predMean':float(p.mean()),'observedMean':float(y.mean()),'bias':float(err.mean()),
  'mae':float(np.mean(np.abs(err))),'rmse':float(np.sqrt(np.mean(err*err))),
  'pearsonR':float(np.corrcoef(p,y)[0,1]) if np.std(p)>1e-9 and np.std(y)>1e-9 else None,
  'signAgreement':float(np.mean((p<0)==(y<0)))}

def main():
 started=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('Wave47 requires Colab L4')
 rows=json.loads((OUT/'agent2_wave29_temporal_fallback_inputs.json').read_text()); raw=np.memmap(OUT/'agent2_wave29_temporal_fallback_inputs.f32',mode='r',dtype='<f4')
 pred=np.memmap(OUT/'agent2_wave29_fallback_shrinkage_fused.f32',mode='r',dtype='<f4',shape=(len(rows),6,468,3))
 infos=wave17.load_cohorts(); safe,top=wave24.guard(np.stack((pred[:,0],pred[:,-1]),axis=1).copy(),rows,infos)
 vals={c:wave24.metrics_for(c,rows,safe,infos) for c in ('rdf232','rdf11')}
 ids={r['subject']:i for i,r in enumerate(rows) if r['cohort']=='rdf232' and r['policy']=='cond'}; subjects=sorted(ids); ix=np.asarray([ids[s] for s in subjects])
 X=np.asarray([wave42.normalized_features(rows[i],raw,safe[i])[6:54] for i in ix])
 subject_index={str(s):i for i,s in enumerate(infos['rdf232']['identity'])}
 observed=[]
 for subject,i in zip(subjects,ix):
  si=subject_index[subject]; cohort=infos['rdf232']; target=cohort['target'][si]
  cloud=cohort['scanVerts'][cohort['scanMap'][int(subject.rsplit('_',1)[1])]]; seed=701+si
  observed.append(wave46.rdf_chamfer(safe[i,1],target,cloud,cohort['faces'],seed)-
                  wave46.rdf_chamfer(safe[i,0],target,cloud,cohort['faces'],seed))
 obs=np.asarray(observed)
 groups=np.asarray(subjects); oof=np.zeros(len(obs)); alphas=[]
 for tr,ho in GroupKFold(n_splits=5).split(X,obs,groups):
  a=wave39.fit_alpha(X[tr],obs[tr,None],groups[tr]); alphas.append(a); m=make_pipeline(StandardScaler(),Ridge(alpha=a)).fit(X[tr],obs[tr]); oof[ho]=m.predict(X[ho]).reshape(-1)
 alpha=wave39.fit_alpha(X,obs[:,None],groups); model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(X,obs)
 ext=infos['3dwf']; erows=json.loads((OUT/'agent2_wave40_3dwf_rows.json').read_text()); ep=np.fromfile(OUT/'agent2_wave40_pairs.f32',dtype='<f4').reshape(len(erows),2,468,3); esafe,topo=wave24.guard(ep,erows,infos)
 eb=np.frombuffer(b''.join(np.asarray(ext['raw'][i],dtype='<f4').tobytes() for i in range(len(erows))),dtype='<f4'); EX=np.asarray([wave42.normalized_features(r,eb,esafe[i])[6:54] for i,r in enumerate(erows)]); epred=model.predict(EX).reshape(-1)
 _,detail=scorer.summarize_surface({'B0':ext['b0'],'alwaysOn':esafe[:,1]},ext['manifest']['rows'],ext['faces'])
 eobs=np.asarray([r['models']['alwaysOn']['meanSymmetricChamferPercentIod']-r['models']['B0']['meanSymmetricChamferPercentIod'] for r in detail])
 result={'experiment':'agent2_wave47_chamfer_gate_calibration','protocol':'RDF five-fold subject-OOF predictions and frozen full-RDF gate predictions on 3DWF; external outcomes computed only for post-hoc evaluation; no external fitting or calibration',
  'rdf232Oof':describe(oof,obs),'lockedExternal3dwf':describe(epred,eobs),'foldAlphas':alphas,'frozenAlpha':alpha,
  'externalCorrectionOutcome':{'meanAlwaysOnMinusB0PercentIod':float(eobs.mean()),'gateSelectedCountAtZeroThreshold':int((epred<0).sum()),'subjects':len(eobs)},
  'topologyRetainedFlips':topo['3dwf']['retainedFlips'],'gpuName':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-started,3),'researchOnly':True,
  'scopeCaveat':'3DWF outcomes are held out from model fitting and used only to measure transfer calibration. RDF uses one scan and five target-mesh anchors; 3DWF uses five marker scans and per-marker 3D anchors.'}
 (OUT/'agent2_wave47_chamfer_gate_calibration_result.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
