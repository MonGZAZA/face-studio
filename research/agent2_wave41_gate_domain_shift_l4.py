"""Diagnose RDF-to-3DWF gate input shift without external-label fitting."""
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
sys.path.insert(0,str(ROOT/'research'))
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24
import agent2_wave39_oof_reliability_gate_l4 as wave39

def main():
 t=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('Wave41 requires Colab L4')
 rows=json.loads((OUT/'agent2_wave29_temporal_fallback_inputs.json').read_text())
 raw=np.memmap(OUT/'agent2_wave29_temporal_fallback_inputs.f32',mode='r',dtype='<f4')
 pred=np.memmap(OUT/'agent2_wave29_fallback_shrinkage_fused.f32',mode='r',dtype='<f4',shape=(len(rows),6,468,3))
 infos=wave17.load_cohorts(); safe,top=wave24.guard(np.stack((pred[:,0],pred[:,-1]),axis=1).copy(),rows,infos)
 values=wave24.metrics_for('rdf232',rows,safe,infos)
 ixmap={r['subject']:i for i,r in enumerate(rows) if r['cohort']=='rdf232' and r['policy']=='cond'}
 subjects=sorted(ixmap); ix=np.asarray([ixmap[s] for s in subjects]); groups=np.asarray(subjects)
 X=np.asarray([wave39.row_features(rows[i],raw,safe[i]) for i in ix])
 Y=np.asarray([[values[i]['candidate'][m]-values[i]['off'][m] for m in wave39.METRICS] for i in ix])
 oof=np.zeros_like(Y); alphas=[]
 for fit,hold in GroupKFold(n_splits=5).split(X,Y,groups):
  a=wave39.fit_alpha(X[fit],Y[fit],groups[fit]); alphas.append(a)
  model=make_pipeline(StandardScaler(),Ridge(alpha=a)).fit(X[fit],Y[fit]); oof[hold]=model.predict(X[hold])
 fullalpha=wave39.fit_alpha(X,Y,groups); model=make_pipeline(StandardScaler(),Ridge(alpha=fullalpha)).fit(X,Y)
 ext=infos['3dwf']; erows=json.loads((OUT/'agent2_wave40_3dwf_rows.json').read_text())
 ep=np.fromfile(OUT/'agent2_wave40_pairs.f32',dtype='<f4').reshape(len(erows),2,468,3)
 ebytes=b''.join(np.asarray(ext['raw'][i],dtype='<f4').tobytes() for i in range(len(erows)))
 epair=wave24.guard(ep,erows,infos)[0]
 eX=np.asarray([wave39.row_features(r,np.frombuffer(ebytes,dtype='<f4'),epair[i]) for i,r in enumerate(erows)])
 eY=model.predict(eX); scaler=model.named_steps['standardscaler']; z=scaler.transform(eX)
 absz=np.abs(z); support={'meanAbsZ':float(absz.mean()),'medianAbsZ':float(np.median(absz)),
  'featuresAbsZAbove2':int((absz>2).sum()),'featuresAbsZAbove3':int((absz>3).sum()),
  'subjectsWithAnyAbsZAbove3':int((absz>3).any(axis=1).sum()),'maxAbsZ':float(absz.max())}
 order=np.argsort(absz.mean(axis=0))[::-1][:12]
 # Report compact names for the 68 predeclared summary features.
 base=[]
 for block in ('logFaceScale','iodOverWidth','faceHeightOverIod','noseWidthOverIod','mouthWidthOverIod','eyeApertureOverIod','meanAbsZ','stdZ','leftRightScaleRatio'):
  base.extend([f'{block}_{s}' for s in ('mean','std','q10','median','q90','max')])
 base.extend([f'meshDisplacement_{s}' for s in ('mean','std','q10','median','q90','max')])
 base.extend([f'absoluteVertexDisplacement_{s}' for s in ('mean','std','q10','median','q90','max')])
 base.extend(['offMeshRms','candidateMeshRms'])
 result={'experiment':'agent2_wave41_gate_domain_shift','protocol':'condition gate outer five-fold OOF on RDF-232; full gate fit only on RDF-232; 3DWF fixed-five features and predictions evaluated without target access or adaptation',
  'rdf232Subjects':len(subjects),'3dwfEvaluationOnlySubjects':len(erows),'foldAlphas':alphas,'frozenAlpha':fullalpha,
  'rdf232OofPredictedBenefit':{'meanMm':oof.mean(axis=0).tolist(),'stdMm':oof.std(axis=0).tolist(),
    'fractionPredictedCandidateBeneficial':float((oof.mean(axis=1)<0).mean()),
    'fractionPredictedAllThreeBeneficial':float((oof<0).all(axis=1).mean())},
  '3dwfFrozenPredictions':{'meanMm':eY.mean(axis=0).tolist(),'stdMm':eY.std(axis=0).tolist(),
    'fractionPredictedCandidateBeneficial':float((eY.mean(axis=1)<0).mean()),
    'fractionPredictedAllThreeBeneficial':float((eY<0).all(axis=1).mean())},
  'standardizedFeatureShift':support,
  'largestMeanAbsoluteZFeatures':[{'feature':base[int(i)],'meanAbsZ':float(absz[:,i].mean()),'maxAbsZ':float(absz[:,i].max())} for i in order],
  'gpuName':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-t,3),'researchOnly':True,
  'scopeCaveat':'3DWF labels are never used for fitting, scaling, thresholds, or selection; feature z-scores are descriptive support diagnostics and do not establish causality.'}
 (OUT/'agent2_wave41_gate_domain_shift_result.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
