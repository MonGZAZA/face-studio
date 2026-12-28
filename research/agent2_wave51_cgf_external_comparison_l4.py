"""Paired evaluation of restored correction against frozen 3DWF comparators."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'; DRIVE=Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave51_3dwf_predictions.npz')
sys.path[:0]=[str(ROOT/'research'),str(ROOT/'scripts/agent2_colab')]
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24
import score_3dwf_l4 as scorer

def main():
 start=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('NVIDIA L4 required')
 for i in range(24):
  if DRIVE.exists(): break
  print('waiting for Drive payload',i,flush=True);time.sleep(5)
 with DRIVE.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
 if digest!='49d1b3b07289efb8f2f5b01d0879b839e1b048c163544190b58390b38b64491f': raise RuntimeError('prediction payload checksum mismatch')
 infos=wave17.load_cohorts(); ext=infos['3dwf']; rows=json.loads((OUT/'agent2_wave40_3dwf_rows.json').read_text()); raw=np.fromfile(OUT/'agent2_wave40_pairs.f32',dtype='<f4').reshape(len(rows),2,468,3); safe,top=wave24.guard(raw,rows,infos)
 with np.load(DRIVE,allow_pickle=False) as z:
  if not np.array_equal(z['identity'].astype(str),ext['identity']): raise RuntimeError('identity order mismatch')
  models={k:z[k].copy() for k in z.files if k!='identity'}
 base=ext['b0']; cached_base=models['B0']; mismatch=float(np.max(np.abs(cached_base-base)))
 models['wave24B0']=base; models['correction']=safe[:,1]; faces=ext['faces']; flips={}
 for k,p in models.items():
  reference=base if k in ('wave24B0','correction') else cached_base
  n0=np.cross(reference[:,faces[:,1]]-reference[:,faces[:,0]],reference[:,faces[:,2]]-reference[:,faces[:,0]])
  n1=np.cross(p[:,faces[:,1]]-p[:,faces[:,0]],p[:,faces[:,2]]-p[:,faces[:,0]])
  flips[k]=int(np.sum(np.einsum('ijk,ijk->ij',n0,n1)<=0))
  if flips[k]: raise RuntimeError(f'{k} retained {flips[k]} flips')
 summary,detail=scorer.summarize_surface(models,ext['manifest']['rows'],faces)
 scores={k:np.asarray([r['models'][k]['meanSymmetricChamferPercentIod'] for r in detail]) for k in models}
 rng=np.random.default_rng(205100); draws=rng.integers(0,len(rows),(10000,len(rows))); comparisons={}
 for k in models:
  delta=scores['correction']-scores[k]; comparisons[k]={'meanCorrectionMinusComparatorPpIod':float(delta.mean()),'ci95':[float(v) for v in np.quantile(delta[draws].mean(1),[.025,.975])],'wins':int((delta<0).sum()),'losses':int((delta>0).sum()),'subjects':len(delta)}
 out={'experiment':'agent2_wave51_cgf_external_comparison','protocol':'92 evaluation-only 3DWF identities; fixed-five Wave24 correction and cached frozen comparator meshes scored on identical five registered marker clouds, anchors and sampling seeds; 10000 paired subject bootstrap; no external fitting','summary':summary,'correctionMinusComparator':comparisons,'baselineMeshMaxAbsDifference':mismatch,'retainedFlips':flips,'gpuName':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-start,3),'researchOnly':True,'scopeCaveat':'Cached comparator B0 and Wave24 B0 differ; comparison is paired by subject but not a controlled common-input ablation. CGF-v9 is a saved frozen comparator; current production checkpoint identity not established. Auxiliary symmetric Chamfer/IOD; no clinical or real-phone conclusion.'}
 (OUT/'agent2_wave51_cgf_external_comparison_result.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
