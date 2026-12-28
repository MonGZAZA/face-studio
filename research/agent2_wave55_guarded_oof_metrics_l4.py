"""Repair Wave55 OOF meshes against B0 and calculate paired RDF scan metrics."""
import json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/content/workspace');OUT=ROOT/'artifacts/agent2_colab_explorer';F=OUT/'agent2_wave55_v112_folds';sys.path[:0]=[str(ROOT/'research'),str(ROOT/'scripts/agent2_colab')]
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24
def main():
 t=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('requires L4')
 d=np.load(ROOT/'research-data/cgf-geometric-cache.npz',allow_pickle=False); ids=d['tr_b_subject'].astype(int); index={int(s):i for i,s in enumerate(ids)};pred=np.zeros((len(ids),468,3),np.float32);seen=[]
 for fold in range(1,6):
  with np.load(F/f'agent2_wave55_fold{fold}_oof.npz',allow_pickle=False) as z:
   held=z['subjects'].astype(int);train=z['train_subjects'].astype(int)
   if set(held)&set(train):raise RuntimeError('subject leakage')
   for j,s in enumerate(held):pred[index[int(s)]]=z['prediction'][j];seen.append(int(s))
 if len(seen)!=len(ids) or len(set(seen))!=len(ids) or set(seen)!=set(ids):raise RuntimeError('invalid OOF coverage')
 info=wave17.load_cohorts(); expected=[f'rdf232_{s:03d}' for s in ids]
 if list(info['rdf232']['identity'])!=expected:raise RuntimeError('RDF subject order mismatch')
 base=d['tr_b_m_full'].astype(np.float32);info['rdf232']['b0']=base
 rows=[{'cohort':'rdf232','subject':sid,'policy':'original5'} for sid in expected]
 safe,top=wave24.guard(np.stack((base,pred),axis=1),rows,info)
 if any(top['rdf232']['retainedFlips'].values()):raise RuntimeError('guard retained flips')
 vals=wave24.metrics_for('rdf232',rows,safe,info);metrics={}
 for j,name in enumerate(('whole','nose','exactScanMm','refRatioApe','baryRefApe','tgtRatio')):
  metrics[name]=wave24.paired([vals[i]['candidate'][name] for i in range(len(ids))],[vals[i]['off'][name] for i in range(len(ids))],205500+j)
  metrics[name]['meanCandidate']=float(np.mean([vals[i]['candidate'][name] for i in range(len(ids))]));metrics[name]['meanBaseline']=float(np.mean([vals[i]['off'][name] for i in range(len(ids))]))
 np.savez_compressed(F/'agent2_wave55_guarded_oof.npz',subjects=ids,prediction=safe[:,1],baseline=safe[:,0])
 result={'experiment':'agent2_wave55_guarded_oof_metrics','subjects':len(ids),'protocol':'subject-disjoint five-fold v11.2 architecture rerun, fixed cached original five-view inputs; independent B0-relative topology guard; paired 10000-subject-bootstrap metrics versus same B0','metrics':metrics,'topology':top['rdf232'],'gpuName':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-t,3),'scopeCaveat':'Retrained fold models are not the deployed full-data binary. Original cached views, not the Wave24 synthetic sweep; no paired correction comparison is established by this job.'}
 (OUT/'agent2_wave55_guarded_oof_metrics_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
