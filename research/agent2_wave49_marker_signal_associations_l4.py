"""Exploratory association of 3DWF marker gains with observable view signals."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import shutil
import numpy as np
import torch
from scipy.stats import spearmanr, pearsonr
ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'
STAGED_HELPER=Path('/content/drive/MyDrive/face-studio-colab/staged/scripts/agent2_colab/score_3dwf_l4.py')
LOCAL_HELPER=ROOT/'scripts/agent2_colab/score_3dwf_l4.py'
if STAGED_HELPER.exists():
 LOCAL_HELPER.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(STAGED_HELPER,LOCAL_HELPER)
elif not LOCAL_HELPER.exists():
 raise FileNotFoundError(f'Missing staged nested Colab helper: {STAGED_HELPER}')
sys.path.insert(0,str(ROOT/'research')); sys.path.insert(0,str(ROOT/'scripts/agent2_colab'))
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24
import score_3dwf_l4 as scorer

def main():
 start=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('Wave49 requires Colab NVIDIA L4')
 infos=wave17.load_cohorts(); ext=infos['3dwf']; manifest=ext['manifest']; rows=json.loads((OUT/'agent2_wave40_3dwf_rows.json').read_text())
 pred=np.fromfile(OUT/'agent2_wave40_pairs.f32',dtype='<f4').reshape(len(rows),2,468,3); safe,top=wave24.guard(pred,rows,infos)
 _,detail=wave17.external_score.summarize_surface({'B0':ext['b0'],'corrected':safe[:,1]},manifest['rows'],ext['faces'])
 if [r['identity'] for r in manifest['rows']] != list(ext['identity']): raise RuntimeError('manifest/data identity order mismatch')
 markers=sorted({v['marker'] for row in manifest['rows'] for v in row['targets']})
 per={m:{'gain':[],'absYaw':[],'absPitch':[],'normalizedIod':[],'eyeApertureOverIod':[],'zStd':[]} for m in markers}
 for i,sid in enumerate(ext['identity']):
  view_index={v['marker']:j for j,v in enumerate(manifest['rows'][i]['views'])}
  for j,target in enumerate(manifest['rows'][i]['targets']):
   marker=target['marker']
   if marker not in view_index: continue
   k=view_index[marker]; view=ext['raw'][i,k]; w,h=map(float,ext['sizes'][i,k]); pose=scorer.detector_pose_compat(view[:468])
   def dist(a,b): return float(np.hypot((view[a,0]-view[b,0])*w,(view[a,1]-view[b,1])*h))
   iod=max(dist(33,263),1e-8); eyes=0.5*(dist(159,145)+dist(386,374))
   b=detail[i]['models']['B0']['perMarker'][j]['symmetricChamferPercentIod']; c=detail[i]['models']['corrected']['perMarker'][j]['symmetricChamferPercentIod']
   p=per[marker]; p['gain'].append(float(c-b)); p['absYaw'].append(abs(pose['yaw'])); p['absPitch'].append(abs(pose['pitch']))
   p['normalizedIod'].append(iod/max(np.hypot(w,h),1)); p['eyeApertureOverIod'].append(eyes/iod); p['zStd'].append(float(np.std(view[:468,2])))
 associations={}
 for marker,p in per.items():
  result={'subjects':len(p['gain']),'meanGainPpIod':float(np.mean(p['gain'])),'signals':{}}
  for signal in ('absYaw','absPitch','normalizedIod','eyeApertureOverIod','zStd'):
   x=np.asarray(p[signal]); y=np.asarray(p['gain']); pr=pearsonr(x,y); sr=spearmanr(x,y)
   result['signals'][signal]={'pearsonR':float(pr.statistic),'pearsonPUnadjusted':float(pr.pvalue),
    'spearmanRho':float(sr.statistic),'spearmanPUnadjusted':float(sr.pvalue)}
  result['gainWinsLosses']={'improved':int((np.asarray(p['gain'])<0).sum()),'worsened':int((np.asarray(p['gain'])>0).sum())}
  associations[str(marker)]=result
 out={'experiment':'agent2_wave49_marker_signal_associations','protocol':'post-hoc exploratory per-marker associations on evaluation-only 3DWF; match selected input view to target scan by marker ID, excluding missing pairs; no model fit, threshold tuning or correction selection',
  'markers':associations,'signals':['absolute pose proxies yaw/pitch','IOD/image diagonal','eye aperture/IOD','landmark z spread'],
  'multipleTesting':'Pearson and Spearman p-values are unadjusted exploratory summaries across marker-signal pairs; not confirmatory evidence; small marker samples are unstable.',
  'retainedFlips':top['3dwf']['retainedFlips'],'gpuName':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-start,3),'evaluationOnly':True,'researchOnly':True,
  'scopeCaveat':'Associations are observational, may reflect correlated scan/camera conditions, and do not establish causal sources of marker-specific gain or phone-domain behavior.'}
 (OUT/'agent2_wave49_marker_signal_associations_result.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__': main()
