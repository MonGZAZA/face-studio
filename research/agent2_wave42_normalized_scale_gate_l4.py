"""Test image-diagonal-normalized face scale in the frozen reliability gate."""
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
import score_3dwf_l4 as scorer

def normalized_features(row, payload, pred_pair):
 start=row['offsetBytes']//4; n=row['nViews']*row['landmarkCount']*3
 views=np.asarray(payload[start:start+n],dtype=np.float64).reshape(row['nViews'],row['landmarkCount'],3)
 stats={k:[] for k in ('logFaceScale','iodOverWidth','faceHeightOverIod','noseWidthOverIod','mouthWidthOverIod','eyeApertureOverIod','meanAbsZ','stdZ','leftRightScaleRatio')}
 for view,(width,height) in zip(views,row['sizes']):
  def dist(a,b):
   dx=(view[a,0]-view[b,0])*width; dy=(view[a,1]-view[b,1])*height
   return float(np.hypot(dx,dy))
  iod=dist(33,263); fw=dist(234,454); fh=dist(10,152); nw=dist(98,327); mw=dist(61,291); le=dist(159,145); re=dist(386,374); eps=1e-6
  stats['logFaceScale'].append(float(np.log(max(iod/np.hypot(width,height),eps))))
  stats['iodOverWidth'].append(iod/max(fw,eps)); stats['faceHeightOverIod'].append(fh/max(iod,eps))
  stats['noseWidthOverIod'].append(nw/max(iod,eps)); stats['mouthWidthOverIod'].append(mw/max(iod,eps))
  stats['eyeApertureOverIod'].append((le+re)/max(2*iod,eps)); stats['meanAbsZ'].append(float(np.nanmean(np.abs(view[:,2]))))
  stats['stdZ'].append(float(np.nanstd(view[:,2]))); stats['leftRightScaleRatio'].append(le/max(re,eps))
 x=[]
 for a in stats.values(): x.extend(wave39.robust_summary(np.asarray(a)))
 off,cand=pred_pair; displacement=np.linalg.norm(cand-off,axis=1)
 x.extend(wave39.robust_summary(displacement)); x.extend(wave39.robust_summary(np.abs(cand-off).reshape(-1)))
 x.extend([float(np.sqrt(np.mean(off**2))),float(np.sqrt(np.mean(cand**2)))])
 out=np.asarray(x,float); out[~np.isfinite(out)]=0
 return out

def main():
 t=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('Wave42 requires Colab L4')
 rows=json.loads((OUT/'agent2_wave29_temporal_fallback_inputs.json').read_text())
 raw=np.memmap(OUT/'agent2_wave29_temporal_fallback_inputs.f32',mode='r',dtype='<f4')
 pred=np.memmap(OUT/'agent2_wave29_fallback_shrinkage_fused.f32',mode='r',dtype='<f4',shape=(len(rows),6,468,3))
 infos=wave17.load_cohorts(); safe,top=wave24.guard(np.stack((pred[:,0],pred[:,-1]),axis=1).copy(),rows,infos)
 vals={c:wave24.metrics_for(c,rows,safe,infos) for c in ('rdf232','rdf11')}
 data={}
 for cohort in ('rdf232','rdf11'):
  subjects=sorted({r['subject'] for r in rows if r['cohort']==cohort and r['policy']=='cond'})
  ix=np.asarray([{r['subject']:i for i,r in enumerate(rows) if r['cohort']==cohort and r['policy']=='cond'}[s] for s in subjects])
  X=np.asarray([normalized_features(rows[i],raw,safe[i]) for i in ix])
  Y=np.asarray([[vals[cohort][i]['candidate'][m]-vals[cohort][i]['off'][m] for m in wave39.METRICS] for i in ix])
  data[cohort]=(subjects,ix,X,Y)
 subjects,ix,X,Y=data['rdf232']; groups=np.asarray(subjects); oof=np.zeros_like(Y); selected=np.zeros(len(ix),bool); fold=[]
 for f,(tr,ho) in enumerate(GroupKFold(n_splits=5).split(X,Y,groups),1):
  a=wave39.fit_alpha(X[tr],Y[tr],groups[tr]); model=make_pipeline(StandardScaler(),Ridge(alpha=a)).fit(X[tr],Y[tr]); est=model.predict(X[ho]); oof[ho]=est; selected[ho]=est.mean(1)<0
  fold.append({'fold':f,'alpha':a,'trainSubjects':len(tr),'heldoutSubjects':len(ho),'selected':int(selected[ho].sum())})
 oof_rows=[{'off':vals['rdf232'][i]['off'],'candidate':vals['rdf232'][i]['candidate'],'useCandidate':bool(selected[j])} for j,i in enumerate(ix)]
 fallback=[{'off':vals['rdf232'][i]['off'],'candidate':vals['rdf232'][i]['candidate'],'useCandidate':False} for i in ix]
 oof_summary=wave39.paired_metrics(oof_rows,fallback,204200)
 alpha=wave39.fit_alpha(X,Y,groups); full=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(X,Y)
 lsubjects,lix,lX,lY=data['rdf11']; lest=full.predict(lX); lsel=lest.mean(1)<0
 lrows=[{'off':vals['rdf11'][i]['off'],'candidate':vals['rdf11'][i]['candidate'],'useCandidate':bool(lsel[j])} for j,i in enumerate(lix)]
 lfallback=[{'off':vals['rdf11'][i]['off'],'candidate':vals['rdf11'][i]['candidate'],'useCandidate':False} for i in lix]
 locked=wave39.paired_metrics(lrows,lfallback,204250)
 # Zero-shot external gate; all scaling remains fitted on RDF-232.
 ext=infos['3dwf']; erows=json.loads((OUT/'agent2_wave40_3dwf_rows.json').read_text()); ep=np.fromfile(OUT/'agent2_wave40_pairs.f32',dtype='<f4').reshape(len(erows),2,468,3)
 esafe,etop=wave24.guard(ep,erows,infos); ebytes=np.frombuffer(b''.join(np.asarray(ext['raw'][i],dtype='<f4').tobytes() for i in range(len(erows))),dtype='<f4')
 eX=np.asarray([normalized_features(r,ebytes,esafe[i]) for i,r in enumerate(erows)]); eest=full.predict(eX); esel=eest.mean(1)<0
 gated=np.where(esel[:,None,None],esafe[:,1],esafe[:,0])
 _,detail=scorer.summarize_surface({'B0':ext['b0'],'alwaysOn':esafe[:,1],'gate':gated},ext['manifest']['rows'],ext['faces'])
 score={k:np.asarray([r['models'][k]['meanSymmetricChamferPercentIod'] for r in detail]) for k in ('B0','alwaysOn','gate')}
 rng=np.random.default_rng(204242); boot=lambda a,b: {'mean':float((a-b).mean()),'ci95':[float(v) for v in np.quantile((a-b)[rng.integers(0,len(a),size=(10000,len(a)))].mean(1),[.025,.975])],'subjects':len(a),'resamples':10000}
 scaler=full.named_steps['standardscaler']; z=np.abs(scaler.transform(eX))
 result={'experiment':'agent2_wave42_resolution_normalized_scale_gate','featureChange':'log(iodPixels) replaced by log(iodPixels / hypot(imageWidth,imageHeight)); all other 67 features and gate logic unchanged',
  'rdf232':{'subjects':len(subjects),'selected':int(selected.sum()),'folds':fold,'gateVsOff':oof_summary},
  'lockedRdf11':{'subjects':len(lsubjects),'selected':int(lsel.sum()),'gateVsOff':locked,'predictedDeltaMeanMm':lest.mean(0).tolist()},
  'external3dwf':{'subjects':len(erows),'selected':int(esel.sum()),'predictedDeltaMeanMm':eest.mean(0).tolist(),
    'gateVsB0':boot(score['gate'],score['B0']),'gateVsAlwaysOn':boot(score['gate'],score['alwaysOn']),
    'meanAbsFeatureZ':float(z.mean()),'maxAbsFeatureZ':float(z.max()),'subjectsAnyFeatureAbsZOver3':int((z>3).any(1).sum()),'retainedFlips':etop['3dwf']['retainedFlips']},
  'frozenRidgeAlpha':alpha,'bootstrapResamples':10000,'gpuName':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-t,3),'researchOnly':True,
  'scopeCaveat':'3DWF is evaluation-only; no external labels used for fitting, normalization, thresholds or selection. Synthetic RDF sweep and 3DWF auxiliary Chamfer/IOD remain non-production evidence.'}
 (OUT/'agent2_wave42_normalized_scale_gate_result.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
