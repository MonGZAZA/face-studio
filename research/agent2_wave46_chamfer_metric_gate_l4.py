"""Train an RDF-only reliability gate on normalized symmetric surface Chamfer."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import trimesh
ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'
sys.path.insert(0,str(ROOT/'research')); sys.path.insert(0,str(ROOT/'scripts/agent2_colab'))
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24
import agent2_wave39_oof_reliability_gate_l4 as wave39
import agent2_wave42_normalized_scale_gate_l4 as wave42
import score_3dwf_l4 as scorer
ANCH=np.asarray([33,263,1,61,291],np.int64); NBOOT=10000

def paired(a,b,seed):
 d=np.asarray(a,float)-np.asarray(b,float); rng=np.random.default_rng(seed); ix=rng.integers(0,len(d),size=(NBOOT,len(d)))
 return {'meanCandidateMinusBaseline':float(d.mean()),'ci95':[float(x) for x in np.quantile(d[ix].mean(1),[.025,.975])],'subjects':len(d),'bootstrapResamples':NBOOT}

def rdf_chamfer(mesh, target468, cloud, faces, seed):
 aligned=scorer.similarity_align(mesh,mesh[ANCH],target468[ANCH])
 surface=trimesh.Trimesh(vertices=aligned,faces=faces,process=False).sample(6000,seed=seed)
 cloud=np.asarray(cloud,np.float64); iod=float(np.linalg.norm(target468[33]-target468[263]))
 a=cKDTree(cloud).query(surface,workers=-1)[0].mean(); b=cKDTree(surface).query(cloud,workers=-1)[0].mean()
 return float((a+b)*50.0/max(iod,1e-8))

def main():
 start=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('Wave46 requires Colab L4')
 rows=json.loads((OUT/'agent2_wave29_temporal_fallback_inputs.json').read_text()); raw=np.memmap(OUT/'agent2_wave29_temporal_fallback_inputs.f32',mode='r',dtype='<f4')
 pred=np.memmap(OUT/'agent2_wave29_fallback_shrinkage_fused.f32',mode='r',dtype='<f4',shape=(len(rows),6,468,3))
 infos=wave17.load_cohorts(); pair=np.stack((pred[:,0],pred[:,-1]),axis=1).copy(); safe,top=wave24.guard(pair,rows,infos)
 if sum(sum(v['retainedFlips'].values()) for v in top.values()): raise RuntimeError('RDF topology flips retained')
 ids={c:{str(s):i for i,s in enumerate(infos[c]['identity'])} for c in ('rdf232','rdf11')}
 metric={}
 for c in ('rdf232','rdf11'):
  out={}; cohort=infos[c]
  for j,row in enumerate(rows):
   if row['cohort']!=c or row['policy']!='cond': continue
   si=ids[c][row['subject']]; target=cohort['target'][si]; scan=cohort['scanVerts'][cohort['scanMap'][int(row['subject'].rsplit('_',1)[1])]]
   off=rdf_chamfer(safe[j,0],target,scan,cohort['faces'],701+si); cand=rdf_chamfer(safe[j,1],target,scan,cohort['faces'],701+si)
   out[row['subject']]={'off':off,'candidate':cand}
  metric[c]=out
 subjects=sorted(metric['rdf232']); ixmap={r['subject']:i for i,r in enumerate(rows) if r['cohort']=='rdf232' and r['policy']=='cond'}
 ix=np.asarray([ixmap[s] for s in subjects]); X=np.asarray([wave42.normalized_features(rows[i],raw,safe[i])[6:54] for i in ix]); y=np.asarray([metric['rdf232'][s]['candidate']-metric['rdf232'][s]['off'] for s in subjects])[:,None]; groups=np.asarray(subjects)
 oof=np.zeros(len(y)); select=np.zeros(len(y),bool); fold=[]
 for f,(tr,ho) in enumerate(GroupKFold(n_splits=5).split(X,y,groups),1):
  alpha=wave39.fit_alpha(X[tr],y[tr],groups[tr]); model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(X[tr],y[tr]); q=model.predict(X[ho]).reshape(-1); oof[ho]=q; select[ho]=q<0
  fold.append({'fold':f,'alpha':alpha,'train':len(tr),'heldout':len(ho),'selected':int(select[ho].sum())})
 oofgate=np.asarray([metric['rdf232'][s]['candidate'] if select[k] else metric['rdf232'][s]['off'] for k,s in enumerate(subjects)])
 oofcand=np.asarray([metric['rdf232'][s]['candidate'] for s in subjects]); ooff=np.asarray([metric['rdf232'][s]['off'] for s in subjects])
 alpha=wave39.fit_alpha(X,y,groups); model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(X,y)
 lsubjects=sorted(metric['rdf11']); lmap={r['subject']:i for i,r in enumerate(rows) if r['cohort']=='rdf11' and r['policy']=='cond'}; lix=np.asarray([lmap[s] for s in lsubjects]); LX=np.asarray([wave42.normalized_features(rows[i],raw,safe[i])[6:54] for i in lix]); lp=model.predict(LX).reshape(-1); ls=lp<0
 lgate=np.asarray([metric['rdf11'][s]['candidate'] if ls[k] else metric['rdf11'][s]['off'] for k,s in enumerate(lsubjects)]); lcand=np.asarray([metric['rdf11'][s]['candidate'] for s in lsubjects]); loff=np.asarray([metric['rdf11'][s]['off'] for s in lsubjects])
 # Zero-shot 3DWF: gate score uses RDF-only Chamfer-trained model; 3DWF scores are read only for final comparison.
 ext=infos['3dwf']; erows=json.loads((OUT/'agent2_wave40_3dwf_rows.json').read_text()); ep=np.fromfile(OUT/'agent2_wave40_pairs.f32',dtype='<f4').reshape(len(erows),2,468,3); esafe,etop=wave24.guard(ep,erows,infos)
 eb=np.frombuffer(b''.join(np.asarray(ext['raw'][i],dtype='<f4').tobytes() for i in range(len(erows))),dtype='<f4'); EX=np.asarray([wave42.normalized_features(r,eb,esafe[i])[6:54] for i,r in enumerate(erows)]); epred=model.predict(EX).reshape(-1); esel=epred<0
 gated=np.where(esel[:,None,None],esafe[:,1],esafe[:,0]); summary,detail=scorer.summarize_surface({'B0':ext['b0'],'alwaysOn':esafe[:,1],'gate':gated},ext['manifest']['rows'],ext['faces'])
 ext_scores={k:np.asarray([r['models'][k]['meanSymmetricChamferPercentIod'] for r in detail]) for k in ('B0','alwaysOn','gate')}
 result={'experiment':'agent2_wave46_chamfer_metric_gate','protocol':'fit 48-feature scale-free Ridge gate on normalized symmetric RDF mesh-to-scan Chamfer/IOD; five-fold subject GroupKFold OOF; frozen full RDF-232 model applied zero-shot to locked RDF-11 and 3DWF',
  'rdfMetricDefinition':'For each RDF condition-policy subject, similarity-align predicted 468 mesh to target 468 mesh at five anchor indices [33,263,1,61,291], sample 6000 predicted surface points, compute symmetric mean nearest-neighbor distance to the subject registered scan vertices, divide by target IOD, report percent IOD. This approximates but is not identical to 3DWF five-marker per-view alignment.',
  'rdf232':{'subjects':len(subjects),'selected':int(select.sum()),'coverage':float(select.mean()),'folds':fold,'gateVsOff':paired(oofgate,ooff,204600),'gateVsAlwaysOn':paired(oofgate,oofcand,204601),'predictedDeltaMeanPercentIod':float(oof.mean())},
  'lockedRdf11':{'subjects':len(lsubjects),'selected':int(ls.sum()),'coverage':float(ls.mean()),'gateVsOff':paired(lgate,loff,204611),'gateVsAlwaysOn':paired(lgate,lcand,204612),'predictedDeltaMeanPercentIod':float(lp.mean())},
  'external3dwf':{'subjects':len(erows),'selected':int(esel.sum()),'coverage':float(esel.mean()),'predictedDeltaMeanPercentIod':float(epred.mean()),'summary':summary,'gateVsB0':paired(ext_scores['gate'],ext_scores['B0'],204620),'gateVsAlwaysOn':paired(ext_scores['gate'],ext_scores['alwaysOn'],204621),'retainedFlips':etop['3dwf']['retainedFlips']},
  'frozenAlpha':alpha,'bootstrapResamples':NBOOT,'gpuName':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-start,3),'researchOnly':True,
  'scopeCaveat':'No 3DWF label is used in fitting. RDF uses one registered scan and target-mesh anchors; 3DWF uses five registered marker clouds and per-marker 3D anchors. Shared normalized symmetric Chamfer/IOD form does not make acquisition protocols identical.'}
 (OUT/'agent2_wave46_chamfer_metric_gate_result.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
