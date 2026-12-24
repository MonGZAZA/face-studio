from __future__ import annotations
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'research-data'
TRANSFERS={'fiveViewModel':DATA/'3dmdlab-projected-vertex-corrector-transfer.json','twoViewTrainedModel':DATA/'3dmdlab-two-view-projected-vertex-corrector-transfer.json','poseRobustTwoViewModel':DATA/'3dmdlab-pose-robust-projected-vertex-transfer.json'}
BASE=DATA/'dense-benchmark'/'3dmdlab-face-studio-surface-comparison.json'; OUT=DATA/'3dmdlab-projected-vertex-corrector-competitor-comparison.json'
def ci(a,b,seed):
 d=np.asarray(a)-np.asarray(b); draws=np.random.default_rng(seed).choice(d,(100000,len(d)),replace=True).mean(1)
 return {'candidateMinusCompetitor':float(d.mean()),'ci95':[float(x) for x in np.quantile(draws,[.025,.975])],'candidateBetterSubjects':int((d<0).sum()),'candidateWorseSubjects':int((d>0).sum())}
def macro(rows,method,metric,base=False):
 ids=sorted({int(r['subject']) for r in rows}); result={}
 for sid in ids:
  vals=[]
  for r in rows:
   if int(r['subject'])!=sid:continue
   if base:
    vals.append(float(r['ratioErrorsPercent'][method]) if metric=='ratio' else float(r['surface' if metric=='noseSurface' else 'faceSurface'][method]['symmetricChamferMeanPercentIwd']))
   else:
    m=r['methods'][method]; vals.append(float(m['ratioApePercent']) if metric=='ratio' else float(m[metric]['symmetricChamferMeanPercentIwd']))
  result[sid]=float(np.mean(vals))
 return result
def main():
 b=json.loads(BASE.read_text()); brows=b['rows']; out={'nIndependentSubjects':4,'nScanPairs':8,'protocol':'Same two 3dMDLab images and eight registered scans as existing baselines. Paired bootstrap uses four independent subjects after averaging two scan captures. Scan registration uses seven non-nasal anchors. Surface diagnostics are custom and normalized by IWD, not official ITWMM.','transfers':{}}
 for transfer_name,path in TRANSFERS.items():
  c=json.loads(path.read_text()); rows=c['results']; block={'comparisons':{}}
  for cand in ('ProjectedVertexCorrector','SpatialGateCorrector','LandmarkHullCorrector','LandmarkHullSpatialGate','LandmarkHullFrontCorrector','LandmarkHullFrontSpatialGate'):
   block['comparisons'][cand]={}
   for comp in ('Face Studio','UVFaceFusion','VGGTFace'):
    block['comparisons'][cand][comp]={}
    for k,metric in enumerate(('ratio','noseSurface','faceSurface')):
     a=macro(rows,cand,metric); z=macro(brows,comp,metric,True); ids=sorted(a)
     block['comparisons'][cand][comp][metric]={'candidateMean':float(np.mean([a[s] for s in ids])),'competitorMean':float(np.mean([z[s] for s in ids])),'paired':ci([a[s] for s in ids],[z[s] for s in ids],202612310+len(block['comparisons'])*7+k)}
  out['transfers'][transfer_name]=block
 OUT.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))
if __name__=='__main__':main()
