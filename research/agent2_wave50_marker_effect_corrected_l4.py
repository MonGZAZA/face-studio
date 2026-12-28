"""Per-marker and per-subject audit of Wave24's fixed-five 3DWF correction."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'
sys.path.insert(0,str(ROOT/'research')); sys.path.insert(0,str(ROOT/'scripts/agent2_colab'))
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24
import score_3dwf_l4 as scorer

def paired(a,b,seed):
 d=np.asarray(a,float)-np.asarray(b,float); rng=np.random.default_rng(seed); ix=rng.integers(0,len(d),size=(10000,len(d)))
 return {'meanCandidateMinusBaseline':float(d.mean()),'ci95':[float(v) for v in np.quantile(d[ix].mean(1),[.025,.975])],
  'subjects':len(d),'bootstrapResamples':10000,'wins':int((d<0).sum()),'ties':int((d==0).sum()),'losses':int((d>0).sum())}

def main():
 start=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('Wave48 requires Colab NVIDIA L4')
 infos=wave17.load_cohorts(); rows=json.loads((OUT/'agent2_wave40_3dwf_rows.json').read_text())
 pred=np.fromfile(OUT/'agent2_wave40_pairs.f32',dtype='<f4').reshape(len(rows),2,468,3)
 safe,top=wave24.guard(pred,rows,infos)
 if any(top['3dwf']['retainedFlips'].values()): raise RuntimeError('3DWF retained topology flips')
 ext=infos['3dwf']; summary,detail=wave17.external_score.summarize_surface({'B0':ext['b0'],'wave24AlwaysOn':safe[:,1]},ext['manifest']['rows'],ext['faces'])
 names=sorted({entry['marker'] for row in detail for entry in row['models']['B0']['perMarker']})
 markers={}
 for mi,name in enumerate(names):
  result={}
  for key in ('symmetricChamferPercentIod','surfaceToPointCloudPercentIod','pointCloudToSurfacePercentIod'):
   pairs=[(next((x[key] for x in r['models']['wave24AlwaysOn']['perMarker'] if x['marker']==name),None),next((x[key] for x in r['models']['B0']['perMarker'] if x['marker']==name),None)) for r in detail]
   pairs=[(a,b) for a,b in pairs if a is not None and b is not None]
   result[key]=paired([a for a,b in pairs],[b for a,b in pairs],204800+mi*10+len(key))
  markers[name]=result
 subject_delta=np.asarray([r['models']['wave24AlwaysOn']['meanSymmetricChamferPercentIod']-r['models']['B0']['meanSymmetricChamferPercentIod'] for r in detail])
 marker_means={k:v['symmetricChamferPercentIod']['meanCandidateMinusBaseline'] for k,v in markers.items()}
 out={'experiment':'agent2_wave50_3dwf_marker_effect_corrected','protocol':'fixed-five Wave24 perspective correction vs cached B0 on 92 evaluation-only 3DWF subjects; identical per-marker 3D anchors, point clouds and mesh sample seed; no model fitting or threshold tuning',
  'subjects':len(detail),'markers':markers,'subjectMeanDelta':paired([r['models']['wave24AlwaysOn']['meanSymmetricChamferPercentIod'] for r in detail],[r['models']['B0']['meanSymmetricChamferPercentIod'] for r in detail],204899),
  'subjectDeltaQuantiles':{'p10':float(np.quantile(subject_delta,.1)),'median':float(np.median(subject_delta)),'p90':float(np.quantile(subject_delta,.9))},
  'meanDeltaByMarker':marker_means,'summary':summary,'retainedFlips':top['3dwf']['retainedFlips'],'gpuName':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-start,3),'evaluationOnly':True,'researchOnly':True,
  'scopeCaveat':'Auxiliary symmetric Chamfer normalized by source eye-anchor distance; 3DWF is nonclinical evaluation-only and results do not establish accuracy on phone captures.'}
 (OUT/'agent2_wave50_3dwf_marker_effect_result.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__': main()
