"""W126 audit of RDF-232 refRatio and baryRef target disagreement."""
from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'
GEO=Path('/content/nvme_cache/cgf-geometric-cache.npz')
W125=OUT/'agent2_w125_postfusion_ratio_anchor_transfer_result.json'
RESULT=OUT/'agent2_w126_ratio_target_disagreement_result.json'; PROGRESS=OUT/'agent2_w126_ratio_target_disagreement_progress.json'
SEED=20261326
def ratio(mesh): return np.linalg.norm(mesh[...,129,:]-mesh[...,358,:],axis=-1)/np.maximum(np.linalg.norm(mesh[...,133,:]-mesh[...,362,:],axis=-1),1e-9)
def boot_mean(x,rng):
 x=np.asarray(x,dtype=np.float64); draw=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(axis=1); q=np.quantile(draw,(.025,.975)); return {'mean':float(x.mean()),'ci95':[float(q[0]),float(q[1])],'subjects':len(x),'bootstrapResamples':10000}
def ranks(x):
 x=np.asarray(x); order=np.argsort(x,kind='mergesort'); out=np.empty(len(x),dtype=np.float64); i=0
 while i<len(x):
  j=i+1
  while j<len(x) and x[order[j]]==x[order[i]]: j+=1
  out[order[i:j]]=(i+j-1)/2+1; i=j
 return out
def corr(a,b):
 x=ranks(a); y=ranks(b); x-=x.mean(); y-=y.mean(); den=np.sqrt(np.sum(x*x)*np.sum(y*y)); return float(np.sum(x*y)/den) if den else 0.0
def boot_corr(a,b,rng):
 n=len(a); draws=np.empty(10000,dtype=np.float64)
 for i in range(len(draws)):
  ix=rng.integers(0,n,size=n); draws[i]=corr(a[ix],b[ix])
 q=np.quantile(draws,(.025,.975)); return {'spearmanRho':corr(a,b),'ci95':[float(q[0]),float(q[1])],'subjects':n,'bootstrapResamples':10000}
def main():
 start=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('W126 requires Colab Pro NVIDIA L4')
 if not GEO.is_file() or not W125.is_file(): raise FileNotFoundError('W126 geometric cache or W125 result missing')
 z=np.load(GEO,allow_pickle=False); result=json.loads(W125.read_text()); ids=z['tr_b_subject'].astype(int); rows=result['perSubjectMetrics']
 if len(ids)!=232 or len(rows)!=232 or [int(r['subject']) for r in rows]!=ids.tolist(): raise RuntimeError('W126 subject inventory mismatch')
 ref=z['tr_b_ref_ratio'].astype(np.float64); bary=ratio(z['tr_b_target']).astype(np.float64)
 if not np.isfinite(ref).all() or not np.isfinite(bary).all() or np.any(ref<=0) or np.any(bary<=0): raise RuntimeError('invalid target ratio values')
 signed=100*(bary/ref-1); absolute=np.abs(signed)
 raw_ref=np.asarray([r['raw']['refRatioApePct'] for r in rows]); cand_ref=np.asarray([r['postfusionRawAnchor']['refRatioApePct'] for r in rows]); raw_bary=np.asarray([r['raw']['baryRefApePct'] for r in rows]); cand_bary=np.asarray([r['postfusionRawAnchor']['baryRefApePct'] for r in rows])
 ref_gain=raw_ref-cand_ref; bary_gain=raw_bary-cand_bary; rng=np.random.default_rng(SEED)
 PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','subjectsProcessed':0,'subjectsExpected':232})+'\n')
 out={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w126_ratio_target_disagreement_audit','status':'complete_metric_definition_audit','gpu':torch.cuda.get_device_name(0),'runtimeSec':None,'subjects':232,'targetDefinition':'signed target disagreement is 100*(baryRefTargetRatio/refRatioTarget - 1); positive means baryRef target ratio exceeds refRatio target ratio','signedTargetDisagreementPct':boot_mean(signed,rng),'absoluteTargetDisagreementPct':boot_mean(absolute,rng),'targetDisagreementDistributionPct':{'median':float(np.median(signed)),'q25':float(np.quantile(signed,.25)),'q75':float(np.quantile(signed,.75)),'positiveSubjects':int(np.sum(signed>0)),'negativeSubjects':int(np.sum(signed<0)),'equalSubjects':int(np.sum(signed==0))},'w125PairedApeCandidateMinusRaw':{'refRatioApePct':boot_mean(cand_ref-raw_ref,rng),'baryRefApePct':boot_mean(cand_bary-raw_bary,rng)},'associationWithTargetDisagreement':{'absoluteDisagreementVsRefRatioApeGain':boot_corr(absolute,ref_gain,rng),'absoluteDisagreementVsBaryRefApeGain':boot_corr(absolute,bary_gain,rng)},'provenance':{'geometricCache':'research-data/cgf-geometric-cache.npz','candidateResult':'artifacts/agent2_colab_explorer/agent2_w125_postfusion_ratio_anchor_transfer_result.json'},'claimBoundary':'RDF-232 metric-definition diagnostic only; no model selection or validation claim; no RDF-11 or external cohort.'}
 out['runtimeSec']=round(time.time()-start,3); RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n'); PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':232})+'\n'); print(json.dumps(out,indent=2,allow_nan=False),flush=True)
if __name__=='__main__': main()
