"""W123 paired subject-bootstrap contrasts from frozen per-frame measurements."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/content/workspace')
SRC=ROOT/'artifacts/agent2_colab_explorer/agent2_w123_closed_loop_yaw_gap_guidance_result.json'
OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w123_guidance_control_bootstrap_result.json'
SEED=20261324
def main():
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('W123 bootstrap requires Colab Pro NVIDIA L4')
 result=json.loads(SRC.read_text()); frames=result['perFrame']; subjects=sorted({r['subject'] for r in frames})
 if len(subjects)!=13: raise RuntimeError(f'expected 13 subject clusters, got {len(subjects)}')
 subj=[]
 for sid in subjects:
  rr=[r for r in frames if r['subject']==sid]
  g=np.asarray([r['guidedGapDegByK'] for r in rr],dtype=np.float64)
  q=np.asarray([r['quantileGapDegByK'] for r in rr],dtype=np.float64)
  rnd=np.asarray([r['randomMeanGapDegByK'] for r in rr],dtype=np.float64)
  subj.append({'subject':sid,'frames':len(rr),'guidedMinusRandomDegByK':(g-rnd).mean(axis=0).tolist(),'quantileMinusRandomDegByK':(q-rnd).mean(axis=0).tolist(),'guidedMinusQuantileDegByK':(g-q).mean(axis=0).tolist()})
 mat={name:np.asarray([s[name] for s in subj],dtype=np.float64) for name in ('guidedMinusRandomDegByK','quantileMinusRandomDegByK','guidedMinusQuantileDegByK')}
 rng=np.random.default_rng(SEED); comparisons=[]
 for j,k in enumerate(range(2,6)):
  for name,label in (('guidedMinusRandomDegByK','guided minus ten-draw random mean'),('quantileMinusRandomDegByK','yaw-quantile minus ten-draw random mean'),('guidedMinusQuantileDegByK','guided minus yaw-quantile')):
   vals=mat[name][:,j]; boot=np.asarray([vals[rng.integers(0,len(vals),size=len(vals))].mean() for _ in range(10000)])
   comparisons.append({'kViews':k,'contrast':label,'meanDeg':float(vals.mean()),'ci95Deg':[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))],'subjects':13,'bootstrapResamples':10000})
 out={'experiment':'agent2_w123_closed_loop_yaw_gap_guidance','sourceResult':str(SRC.relative_to(ROOT)),'gpu':torch.cuda.get_device_name(0),'seed':SEED,'comparisons':comparisons,'perSubject':subj,'note':'Subject-level paired means computed from the frozen W123 per-frame selector outcomes; no selector or input changes.'}
 OUT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n'); print(json.dumps(out,indent=2,allow_nan=False),flush=True)
if __name__=='__main__': main()
