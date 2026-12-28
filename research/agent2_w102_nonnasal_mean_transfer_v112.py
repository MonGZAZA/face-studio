"""W102: transfer a train-fold mean residual to v11.2, zeroing nasal support."""
from __future__ import annotations
import hashlib, json, shutil, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/content/workspace')
sys.path.insert(0, str(ROOT / 'research'))
ART = ROOT / 'artifacts' / 'agent2_colab_explorer'
V112 = ROOT / 'artifacts' / 'v11_2_campaign' / 'v11_2_rdf232_oof_cache.npz'
DRIVE_V112 = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_v11_2_rdf232_oof_cache.npz')
W3 = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave3_shading_residual_cgf_oof_predictions.npz')
GEOMETRY = ROOT / 'research-data' / 'cgf-geometric-cache.npz'
SCANS = ROOT / 'artifacts' / 'v9_campaign' / 'rdf_5023_scan_cache.npz'
RESULT = ART / 'agent2_w102_nonnasal_mean_transfer_v112_result.json'
SEED = 20261302

def main():
    t0=time.monotonic()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('W102 requires Colab Pro NVIDIA L4')
    if not V112.is_file() and DRIVE_V112.is_file():
        V112.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(DRIVE_V112,V112)
    for p in (V112,W3,GEOMETRY,SCANS):
        if not p.is_file(): raise FileNotFoundError(p)
    from agent2_wave3_shading_residual_oof_l4 import ape, bootstrap, ratio, scan_rms, screened_operator
    from agent2_w98_photometric_feature_derangement_null import count_flips, guard_proposal, load_faces
    vhash=hashlib.sha256(V112.read_bytes()).hexdigest(); w3hash=hashlib.sha256(W3.read_bytes()).hexdigest()
    with np.load(V112,allow_pickle=False) as z:
        ids,folds=z['subject_ids'].astype(int),z['fold_id'].astype(int); target=z['target'].astype(np.float32); base=z['prediction'].astype(np.float32)
    with np.load(W3,allow_pickle=False) as z:
        wids,wfolds=z['subject'].astype(int),z['fold'].astype(int); wraw=z['raw'].astype(np.float32)
    geo=np.load(GEOMETRY,allow_pickle=False); sc=np.load(SCANS,allow_pickle=False)
    if not np.array_equal(ids,wids) or not np.array_equal(ids,geo['tr_b_subject'].astype(int)) or not np.array_equal(target,geo['tr_b_target'].astype(np.float32)):
        raise ValueError('W102 exact subject/target alignment failed')
    faces,topology=load_faces(); labels=geo['region_labels'].astype(int); nose_mask=labels==3
    if not nose_mask.any(): raise ValueError('W102 nose region mask empty')
    smoother=screened_operator(faces,.05); candidate=np.full_like(base,np.nan); audits=[]
    for fold in range(5):
        tr,te=np.flatnonzero(wfolds!=fold),np.flatnonzero(wfolds==fold)
        mean_delta=torch.as_tensor(np.broadcast_to((target[tr]-wraw[tr]).mean(axis=0)[None],(len(te),468,3)).copy(),dtype=torch.float32,device='cuda')
        d=torch.einsum('ij,njk->nik',smoother,mean_delta)
        d*=torch.clamp(.15/torch.linalg.vector_norm(d,dim=-1,keepdim=True).clamp_min(1e-12),max=1.)
        d[:,torch.as_tensor(nose_mask,device='cuda'),:]=0.
        base_t=torch.as_tensor(base[te],dtype=torch.float32,device='cuda')
        safe,audit=guard_proposal((base_t+d).cpu().numpy(),base[te],faces)
        candidate[te]=safe; audits.append({'fold':fold,'trainSubjects':len(tr),'heldoutSubjects':len(te),'guard':audit})
        print(f'W102 fold {fold+1}/5 guarded, retained flips={audit["retainedTriangleFlips"]}',flush=True)
    if not np.isfinite(candidate).all(): raise RuntimeError('W102 candidate incomplete')
    scanpos={int(s):i for i,s in enumerate(sc['tr_sids'].astype(int))}
    if set(scanpos)!=set(ids.tolist()): raise ValueError('W102 scan coverage mismatch')
    scan=np.stack([sc['tr_verts'][scanpos[int(s)]] for s in ids]).astype(np.float32)
    sf=torch.as_tensor(sc['faces'].astype(np.int64),device='cuda')
    anchor=np.asarray((129,358,133,362),dtype=np.int64); refs=geo['tr_b_ref_ratio'].astype(np.float64); tratio=ratio(target[:,anchor]).astype(np.float64)
    def metrics(mesh):
        whole=np.sqrt(np.mean(np.sum(((mesh-target)*10.)**2,axis=-1),axis=1))
        nd=((mesh-target)*10.)[:,nose_mask]; nose=np.sqrt(np.mean(np.sum(nd**2,axis=-1),axis=1))
        pr=ratio(mesh[:,anchor])
        return {'wholeRmseMm':whole,'noseRmseMm':nose,'scan5023RmsMm':scan_rms(mesh,scan,sf),'refRatioApePercent':ape(pr,refs),'baryRefApePercent':ape(pr,tratio)}
    bm,cm=metrics(base),metrics(candidate); comp={k:bootstrap(cm[k],bm[k],SEED+i) for i,k in enumerate(bm)}
    flips=sum(count_flips(candidate[i],base[i],faces) for i in range(len(ids)))
    if flips: raise RuntimeError(f'W102 retained flips={flips}')
    result={'status':'COMPLETE','experiment':'agent2_w102_nonnasal_mean_transfer_v112','subjects':len(ids),'folds':5,'seed':SEED,
      'gpu':{'name':torch.cuda.get_device_name(0),'vramGiB':torch.cuda.get_device_properties(0).total_memory/1024**3},
      'v112CacheSha256':vhash,'w3CacheSha256':w3hash,'topology':topology,'noseVerticesForcedZero':int(nose_mask.sum()),
      'baselineMetrics':{k:float(v.mean()) for k,v in bm.items()},'candidateMetrics':{k:float(v.mean()) for k,v in cm.items()},
      'comparisons':comp,'retainedFlips':flips,'foldAudit':audits,'runtimeSec':round(time.monotonic()-t0,2),
      'claimBoundary':'RDF-232 OOF only; no locked RDF-11, external, physical-scan generalization, or production claim.'}
    ART.mkdir(parents=True,exist_ok=True); tmp=RESULT.with_suffix('.json.tmp'); tmp.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8'); tmp.replace(RESULT)
    print(json.dumps({k:result[k] for k in ('status','baselineMetrics','candidateMetrics','comparisons','retainedFlips','runtimeSec')},indent=2),flush=True)

if __name__=='__main__': main()
