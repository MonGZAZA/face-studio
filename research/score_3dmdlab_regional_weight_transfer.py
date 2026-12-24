"""Score AST-selected regional landmark weights on exact 3dMDLab scans."""
from __future__ import annotations
import json,pickle
from pathlib import Path
import numpy as np
import trimesh
from score_3dmdlab_face_studio_surface import face_region_surface_error,nose_metric_errors,surface_error,uniform_surface
from score_3dmdlab_surface import transform_mesh,read_obj
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'research-data'
PRED=DATA/'3dmdlab-regional-weight-transfer-predictions.json'
BASE=DATA/'3dmdlab-face-studio-meshes.json';COHORT=DATA/'3dmdlab-real'
STABLE_FS=np.asarray((33,133,362,263,61,291,152),dtype=int)
STABLE_SCAN=np.asarray((36,39,42,45,48,54,8),dtype=int)
def ratio(p):return float(np.linalg.norm(p[129]-p[358])/np.linalg.norm(p[133]-p[362]))
def boot(v,seed):
 r=np.random.default_rng(seed);a=r.integers(0,len(v),(20000,len(v)));z=np.asarray(v)[a].mean(1);return [float(x) for x in np.quantile(z,[.025,.975])]
def main():
 pred=json.loads(PRED.read_text());base=json.loads(BASE.read_text());manifest=json.loads((COHORT/'input-manifest.json').read_text())
 with (ROOT/'research/external/itwmm/evaluation/lsfm_lms_indexes.pkl').open('rb') as f:lsfm=np.asarray(pickle.load(f),dtype=int)
 bmap={int(x['subject']):x for x in base['rows']};pmap={int(x['subject']):x for x in pred['rows']}
 faces=np.asarray(base['canonicalTemplateTriangles'],dtype=int).reshape(-1,3);allrows=[]
 for sr in manifest['rows']:
  sid=int(sr['subject']);raw=np.asarray(bmap[sid]['geometry']['positionsCm'],float).reshape(468,3)
  cand=np.asarray(pmap[sid]['regionalPositionsCm'],float).reshape(468,3)
  for scanref in sr['reference_scans']:
   scanpath=COHORT/scanref['scan'];scan=read_obj(scanpath);marks=scan[lsfm]
   nose=marks[[31,35]].mean(0);iwd=float(np.linalg.norm(marks[39]-marks[42]))
   mesh=trimesh.load(scanpath,force='mesh',process=False);scan_sample=uniform_surface(np.asarray(mesh.vertices),np.asarray(mesh.faces),7182+sid)
   methods={}
   for name,vertices in [('Face Studio',raw),('Regional nose weight 0.5',cand)]:
    aligned=transform_mesh(vertices,vertices[STABLE_FS],marks[STABLE_SCAN])
    sample=uniform_surface(aligned,faces,20261222+sid)
    r=ratio(vertices)
    methods[name]={'ratioApePercent':abs(r/float(scanref['ratio'])-1)*100,
     'noseSurface':surface_error(sample,scan_sample,nose,iwd),
     'faceSurface':face_region_surface_error(sample,scan_sample,marks,iwd),
     'noseMetricErrorsPercentIwd':nose_metric_errors(aligned[[168,4,2]],marks,iwd)}
   allrows.append({'subject':sid,'captureKey':scanref['capture_key'],'methods':methods})
 subjects=sorted({x['subject'] for x in allrows});by={s:[x for x in allrows if x['subject']==s] for s in subjects}
 metrics=('ratioApePercent','noseSurface','faceSurface')
 summary={}
 for name in ('Face Studio','Regional nose weight 0.5'):
  d={}
  for metric in metrics:
   vals=[]
   for sid in subjects:
    x=[r['methods'][name][metric] if metric=='ratioApePercent' else r['methods'][name][metric]['symmetricChamferMeanPercentIwd'] for r in by[sid]]
    vals.append(float(np.mean(x)))
   d[metric]={'mean':float(np.mean(vals)),'perSubject':vals}
  summary[name]=d
 paired={}
 for i,m in enumerate(metrics):
  a=np.asarray(summary['Regional nose weight 0.5'][m]['perSubject']);b=np.asarray(summary['Face Studio'][m]['perSubject']);delta=a-b
  paired[m]={'candidateMinusFaceStudioMean':float(delta.mean()),'subjectBootstrap95':boot(delta,8320+i),'subjectsImproved':int((delta<0).sum()),'subjectsWorse':int((delta>0).sum()),'subjectDeltas':delta.tolist()}
 result={'dataset':'iBUG 3dMDLab real','independentSubjects':len(subjects),'scanReferences':len(allrows),'protocol':'Exact two input photos; scan-free reconstruction; seven non-nasal scan-anchor alignment; same 30k sampled surface protocol and seeds as smoothing scorer; four independent subject units; custom surface metrics, not official ITWMM ARMSE.','inputManifestSha256':pred['inputManifestSha256'],'summary':summary,'pairedRegionalMinusFaceStudio':paired,'rows':allrows}
 out=DATA/'3dmdlab-regional-weight-transfer-score.json';out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'output':str(out),'summary':summary,'paired':paired},indent=2))
if __name__=='__main__':main()
