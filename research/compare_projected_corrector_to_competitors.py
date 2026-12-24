from __future__ import annotations
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'research-data'/'skullptor-normal-estimator'
RESULT_FILES={
    'projectedFeature':BASE/'projected-vertex-feature-corrector.json',
    'topologyRegularized':BASE/'projected-vertex-topology-corrector.json',
    'spatialGate':BASE/'projected-vertex-spatial-gate-corrector.json',
}
BASELINE=BASE/'generic-dinov2-normal-guided-mesh-validation.json'
TARGETS=ROOT/'research-data'/'realdenseface-shape-correction-targets.json'
OUT=BASE/'projected-vertex-feature-corrector-competitor-comparison.json'

def paired(a,b,seed):
 d=np.asarray(a)-np.asarray(b); r=np.random.default_rng(seed)
 boot=r.choice(d,(50_000,len(d)),replace=True).mean(1)
 return {'candidateMinusCompetitor':float(d.mean()),'ci95':[float(x) for x in np.quantile(boot,[.025,.975])],
         'candidateBetter':int((d<0).sum()),'candidateWorse':int((d>0).sum())}

def main():
 baseline=json.loads(BASELINE.read_text()); targets=json.loads(TARGETS.read_text())['datasets']['validation']['rows']
 bmap={int(x['subject']):x for x in baseline['rows']}; tmap={int(x['subject']):x for x in targets}
 out={'protocol':'Paired comparison on the exact 11 held-out RealDenseFace identities. Competitor measurements use the same scan-derived referenceRatio stored for candidate evaluation; surface comparisons use the existing fixed face-region protocol.','candidateComparisons':{}}
 for candidate_key,path in RESULT_FILES.items():
  candidate=json.loads(path.read_text()); sid=sorted(map(int,candidate['validationPredictions']))
  cand_surface={int(x['subject']):float(x['faceRegionSurface']['mean_mm']) for x in candidate['surfaceMetrics']['candidateRows']}
  block={'subjects':sid,'n':len(sid),'comparisons':{}}
  for i,name in enumerate(('UVFaceFusion','VGGTFace')):
   c_surface=np.array([cand_surface[s] for s in sid]); o_surface=np.array([float(bmap[s]['competitors'][name]['faceRegionSurface']['mean_mm']) for s in sid])
   c_ratio=np.array([float(candidate['validationPredictions'][str(s)]['candidateMetrics']['ratioApePercent']) for s in sid])
   o_ratio=np.array([abs(float(bmap[s]['competitors'][name]['noseWidthOverInnerCanthal'])/float(tmap[s]['referenceRatio'])-1)*100 for s in sid])
   block['comparisons'][name]={'faceRegionSurfaceMeanMm':{'candidateMean':float(c_surface.mean()),'competitorMean':float(o_surface.mean()),'paired':paired(c_surface,o_surface,202612260+i)},
                               'alarWidthOverInnerCanthalRatioMapePercent':{'candidateMean':float(c_ratio.mean()),'competitorMean':float(o_ratio.mean()),'paired':paired(c_ratio,o_ratio,202612270+i)}}
  out['candidateComparisons'][candidate_key]=block
 OUT.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
