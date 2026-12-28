"""RDF-only feature-support reject option for the scale-free reliability gate."""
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
QS=(.90,.95,.99)

def paired(a,b,seed):
 d=np.asarray(a,float)-np.asarray(b,float); rng=np.random.default_rng(seed); ix=rng.integers(0,len(d),size=(10000,len(d)))
 return {'mean':float(d.mean()),'ci95':[float(v) for v in np.quantile(d[ix].mean(1),[.025,.975])],'subjects':len(d),'resamples':10000}

def main():
 start=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('Wave44 requires Colab L4')
 rows=json.loads((OUT/'agent2_wave29_temporal_fallback_inputs.json').read_text()); raw=np.memmap(OUT/'agent2_wave29_temporal_fallback_inputs.f32',mode='r',dtype='<f4')
 pred=np.memmap(OUT/'agent2_wave29_fallback_shrinkage_fused.f32',mode='r',dtype='<f4',shape=(len(rows),6,468,3))
 infos=wave17.load_cohorts(); safe,top=wave24.guard(np.stack((pred[:,0],pred[:,-1]),axis=1).copy(),rows,infos)
 vals={c:wave24.metrics_for(c,rows,safe,infos) for c in ('rdf232','rdf11')}
 by={c:{r['subject']:i for i,r in enumerate(rows) if r['cohort']==c and r['policy']=='cond'} for c in ('rdf232','rdf11')}
 subjects=sorted(by['rdf232']); ix=np.asarray([by['rdf232'][s] for s in subjects]); groups=np.asarray(subjects)
 X=np.asarray([wave42.normalized_features(rows[i],raw,safe[i])[6:54] for i in ix]); Y=np.asarray([[vals['rdf232'][i]['candidate'][m]-vals['rdf232'][i]['off'][m] for m in wave39.METRICS] for i in ix])
 oofpred=np.zeros_like(Y); support=np.zeros(len(ix)); thresholds={q:np.zeros(len(ix)) for q in QS}; alphas=[]
 for fold,(tr,ho) in enumerate(GroupKFold(n_splits=5).split(X,Y,groups),1):
  alpha=wave39.fit_alpha(X[tr],Y[tr],groups[tr]); alphas.append(alpha)
  model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(X[tr],Y[tr]); oofpred[ho]=model.predict(X[ho])
  scaler=model.named_steps['standardscaler']; zfit=np.abs(scaler.transform(X[tr])); zhold=np.abs(scaler.transform(X[ho]))
  fit_support=np.sqrt(np.mean(zfit*zfit,axis=1)); hold_support=np.sqrt(np.mean(zhold*zhold,axis=1)); support[ho]=hold_support
  for q in QS: thresholds[q][ho]=np.quantile(fit_support,q)
 result={'experiment':'agent2_wave44_support_reject_gate','thresholdProtocol':'RMS absolute standardized 48-feature distance; StandardScaler fit on RDF fold-train only; support cutoff is the train-only in-sample q90/q95/q99; candidate requires predicted mean error delta < 0 and support <= cutoff','rdf232':{'subjects':len(ix),'foldAlphas':alphas,'meanOofSupport':float(support.mean()),'thresholds':{}},'bootstrapResamples':10000,'gpuName':torch.cuda.get_device_name(0),'researchOnly':True}
 for q in QS:
  accept=(oofpred.mean(1)<0)&(support<=thresholds[q]); gate=[{'off':vals['rdf232'][i]['off'],'candidate':vals['rdf232'][i]['candidate'],'useCandidate':bool(accept[j])} for j,i in enumerate(ix)]; off=[{'off':vals['rdf232'][i]['off'],'candidate':vals['rdf232'][i]['candidate'],'useCandidate':False} for i in ix]
  result['rdf232']['thresholds'][str(q)]={'meanTrainCutoff':float(thresholds[q].mean()),'selected':int(accept.sum()),'coverage':float(accept.mean()),'gateVsOff':wave39.paired_metrics(gate,off,204400+int(q*100))}
 # Full RDF-only scaler/model/cutoffs frozen before locked and external evaluation.
 alpha=wave39.fit_alpha(X,Y,groups); model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(X,Y); scaler=model.named_steps['standardscaler']; train_support=np.sqrt(np.mean(scaler.transform(X)**2,axis=1))
 ls=sorted(by['rdf11']); lix=np.asarray([by['rdf11'][s] for s in ls]); LX=np.asarray([wave42.normalized_features(rows[i],raw,safe[i])[6:54] for i in lix]); LY=model.predict(LX); Lsupport=np.sqrt(np.mean(scaler.transform(LX)**2,axis=1))
 locked_rows={}; ext=infos['3dwf']; erows=json.loads((OUT/'agent2_wave40_3dwf_rows.json').read_text()); ep=np.fromfile(OUT/'agent2_wave40_pairs.f32',dtype='<f4').reshape(len(erows),2,468,3); esafe,etop=wave24.guard(ep,erows,infos); eb=np.frombuffer(b''.join(np.asarray(ext['raw'][i],dtype='<f4').tobytes() for i in range(len(erows))),dtype='<f4'); EX=np.asarray([wave42.normalized_features(r,eb,esafe[i])[6:54] for i,r in enumerate(erows)]); EY=model.predict(EX); Esupport=np.sqrt(np.mean(scaler.transform(EX)**2,axis=1))
 model_predictions={'B0':ext['b0'],'alwaysOn':esafe[:,1]}; gates={}
 for q in QS:
  cut=float(np.quantile(train_support,q)); laccept=(LY.mean(1)<0)&(Lsupport<=cut); eaccept=(EY.mean(1)<0)&(Esupport<=cut)
  lgate=[{'off':vals['rdf11'][i]['off'],'candidate':vals['rdf11'][i]['candidate'],'useCandidate':bool(laccept[j])} for j,i in enumerate(lix)]; loff=[{'off':vals['rdf11'][i]['off'],'candidate':vals['rdf11'][i]['candidate'],'useCandidate':False} for i in lix]
  locked_rows[str(q)]={'cutoff':cut,'selected':int(laccept.sum()),'coverage':float(laccept.mean()),'gateVsOff':wave39.paired_metrics(lgate,loff,204450+int(q*100))}
  gated=np.where(eaccept[:,None,None],esafe[:,1],esafe[:,0]); name=f'gate{int(q*100)}'; model_predictions[name]=gated; gates[str(q)]=eaccept
 summary,detail=scorer.summarize_surface(model_predictions,ext['manifest']['rows'],ext['faces']); scores={k:np.asarray([r['models'][k]['meanSymmetricChamferPercentIod'] for r in detail]) for k in model_predictions}
 result['lockedRdf11']={'subjects':len(ls),'thresholds':locked_rows}; result['external3dwf']={'subjects':len(erows),'thresholds':{}}
 for q in QS:
  qstr=str(q); name=f'gate{int(q*100)}'; accepted=gates[qstr]
  result['external3dwf']['thresholds'][qstr]={'cutoff':locked_rows[qstr]['cutoff'],'selected':int(accepted.sum()),'coverage':float(accepted.mean()),'meanSupport':float(Esupport.mean()),'gateVsB0':paired(scores[name],scores['B0'],204470+int(q*100)),'gateVsAlwaysOn':paired(scores[name],scores['alwaysOn'],204480+int(q*100))}
 result['external3dwf']['retainedFlips']=etop['3dwf']['retainedFlips']; result['frozenFullDataAlpha']=alpha; result['runtimeSec']=round(time.time()-start,3)
 (OUT/'agent2_wave44_support_reject_gate_result.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
