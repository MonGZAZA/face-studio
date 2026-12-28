"""Independent subject coverage and B0-relative orientation audit for Wave55."""
import json,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'; F=OUT/'agent2_wave55_v112_folds'
def main():
 start=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('requires L4')
 d=np.load(ROOT/'research-data/cgf-geometric-cache.npz',allow_pickle=False); ids=d['tr_b_subject'].astype(int); faces=d['triangles'].astype(int); index={int(s):i for i,s in enumerate(ids)}
 seen=[]; folds=[]; all_flips=0; errors=[]
 for fold in range(1,6):
  with np.load(F/f'agent2_wave55_fold{fold}_oof.npz',allow_pickle=False) as z:
   held=z['subjects'].astype(int); train=z['train_subjects'].astype(int); pred=z['prediction'].copy(); reported=int(z['reported_flips'])
  if set(held)&set(train) or set(held)|set(train)!=set(ids):raise RuntimeError(f'bad fold partition {fold}')
  if pred.shape!=(len(held),468,3) or not np.isfinite(pred).all():raise RuntimeError('invalid predictions')
  ix=np.asarray([index[int(s)] for s in held]); base=d['tr_b_m_full'][ix]; target=d['tr_b_target'][ix]
  n0=np.cross(base[:,faces[:,1]]-base[:,faces[:,0]],base[:,faces[:,2]]-base[:,faces[:,0]])
  n1=np.cross(pred[:,faces[:,1]]-pred[:,faces[:,0]],pred[:,faces[:,2]]-pred[:,faces[:,0]])
  bad=np.einsum('ijk,ijk->ij',n0,n1)<=0; flips=int(bad.sum());all_flips+=flips
  errors.extend((np.sqrt(np.mean(np.sum((pred-target)**2,axis=-1),axis=1))*10).tolist());seen.extend(held.tolist())
  folds.append({'fold':fold,'trainSubjects':len(train),'heldoutSubjects':len(held),'internalReportedFlips':reported,'independentB0RelativeFlips':flips,'subjectsWithFlips':int(np.any(bad,axis=1).sum())})
 if len(seen)!=len(ids) or len(set(seen))!=len(ids) or set(seen)!=set(ids):raise RuntimeError('OOF coverage is not exactly once per subject')
 result={'experiment':'agent2_wave55_fold_integrity','subjects':len(ids),'folds':folds,'subjectsCoveredExactlyOnce':True,'independentB0RelativeFlips':all_flips,'meanWholeRmseMmUnrepaired':float(np.mean(errors)),'comparisonCaveat':'Independent B0-relative flips may differ from internal stage1-relative guard; repair required before any scored mesh is retained. OOF model reruns are not full-data deployed binary.','gpuName':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-start,3)}
 (OUT/'agent2_wave55_fold_integrity_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
