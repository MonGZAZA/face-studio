"""Fold-local bounded perspective blend search with exact RDF scan scoring."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
sys.path.insert(0, str(ROOT / 'research'))
from cgf_net import closest_point_on_scan_gpu, local_jacobian_topology_guard

GAMMAS = np.asarray([0.0, .25, .5, .75, 1.0], np.float32)


def bootstrap(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(d), size=(10000, len(d)))
    ci = np.quantile(d[ix].mean(axis=1), [.025, .975])
    return {'selectedMinusPerspectiveOffMean': float(d.mean()), 'ci95': [float(x) for x in ci],
            'subjects': int(len(d)), 'bootstrapResamples': 10000}


def evaluate_meshes(meshes: np.ndarray, target: np.ndarray, labels: np.ndarray, scans: np.ndarray,
                    scan_faces: torch.Tensor, anchors: np.ndarray, ref_ratio: np.ndarray) -> dict:
    whole = np.sqrt(np.mean(np.sum(((meshes-target)*10)**2, axis=-1), axis=1))
    nose = np.sqrt(np.mean(np.sum(((meshes[:, labels == 3]-target[:, labels == 3])*10)**2, axis=-1), axis=1))
    pred_ratio = np.linalg.norm(meshes[:, anchors[0]]-meshes[:, anchors[1]], axis=-1) / np.linalg.norm(meshes[:, anchors[2]]-meshes[:, anchors[3]], axis=-1)
    target_ratio = np.linalg.norm(target[:, anchors[0]]-target[:, anchors[1]], axis=-1) / np.linalg.norm(target[:, anchors[2]]-target[:, anchors[3]], axis=-1)
    ref = 100*np.abs(pred_ratio/ref_ratio-1)
    bary = 100*np.abs(pred_ratio/target_ratio-1)
    dense=[]
    with torch.no_grad():
        for i, mesh in enumerate(meshes):
            p=torch.as_tensor(mesh,device='cuda',dtype=torch.float32)
            sv=torch.as_tensor(scans[i],device='cuda',dtype=torch.float32)
            _,_,dist=closest_point_on_scan_gpu(p,sv,scan_faces,chunk=768)
            dense.append(float(torch.sqrt(torch.mean(dist*dist)).item()*10))
    return {'whole':whole,'nose':nose,'scan':np.asarray(dense),'refRatioApe':ref,'baryRefApe':bary,'tgtRatio':pred_ratio,'baryRef':target_ratio}


def cohort(name: str, rows: list[dict], subjects: np.ndarray, fold: np.ndarray | None, cache: np.lib.npyio.NpzFile,
           scan_cache: np.lib.npyio.NpzFile, b0: np.ndarray, scan_key: str, scan_ids_key: str, target: np.ndarray, refs: np.ndarray,
           faces: np.ndarray, anchors: np.ndarray, fixed_gamma: float | None = None) -> dict:
    row_map={int(str(r['identity']).rsplit('_',1)[1]):r for r in rows}
    off=np.stack([np.asarray(row_map[int(s)]['perspectiveOff'],np.float32).reshape(468,3) for s in subjects])
    on=np.stack([np.asarray(row_map[int(s)]['perspectiveOn'],np.float32).reshape(468,3) for s in subjects])
    scan_pos={int(s):i for i,s in enumerate(scan_cache[scan_ids_key].astype(int))}
    scans=np.stack([scan_cache[scan_key][scan_pos[int(s)]] for s in subjects]).astype(np.float32)
    device=torch.device('cuda')
    ft=torch.as_tensor(faces,device=device,dtype=torch.long)
    adj=torch.as_tensor(cache['adj_1ring'],device=device,dtype=torch.float32)
    base=torch.as_tensor(b0,device=device,dtype=torch.float32)
    scan_faces=torch.as_tensor(scan_cache['faces'],device=device,dtype=torch.long)
    metrics=[]; guarded=[]; pre_flips=[]; retention=[]
    for gi,gamma in enumerate(GAMMAS):
        proposal=off+float(gamma)*(on-off)
        pred=torch.as_tensor(proposal,device=device,dtype=torch.float32)
        n0=torch.cross(base[:,ft[:,1]]-base[:,ft[:,0]],base[:,ft[:,2]]-base[:,ft[:,0]],dim=-1)
        n1=torch.cross(pred[:,ft[:,1]]-pred[:,ft[:,0]],pred[:,ft[:,2]]-pred[:,ft[:,0]],dim=-1)
        pre_flips.append(int(((n0*n1).sum(dim=-1)<=0).sum().item()))
        safe,ret,fl=local_jacobian_topology_guard(base,pred-base,ft,adj,min_ratio=.10,steps=12)
        if int(fl.sum().item()) != 0: raise AssertionError(f'{name}: gamma={gamma} retained flips')
        guarded.append(safe.cpu().numpy());retention.append(float(ret.mean().item()))
        metrics.append(evaluate_meshes(guarded[-1],target,cache['region_labels'],scans,scan_faces,anchors,refs))
        (OUT/'agent2_wave9_perspective_gamma_progress.json').write_text(json.dumps({'cohort':name,'completedGammas':[float(x) for x in GAMMAS[:gi+1]],'preGuardFlips':pre_flips,'meanRetention':retention},indent=2))
        print(f'{name}: completed gamma={gamma:.2f}; guard pre-flips={pre_flips[-1]}; mean retention={retention[-1]:.4f}',flush=True)
    base_metrics=metrics[0]
    cached_b0_metrics=evaluate_meshes(b0,target,cache['region_labels'],scans,scan_faces,anchors,refs)
    selected_gamma=[]; selected_idx=[]
    folds=np.zeros(len(subjects),dtype=int) if fold is None else fold.astype(int)
    if fold is not None:
        for f in sorted(np.unique(folds)):
            train=folds!=f
            feasible=[]
            for gi in range(len(GAMMAS)):
                ok=True
                for ki,key in enumerate(('whole','nose','scan')):
                    d=metrics[gi][key][train]-base_metrics[key][train]
                    rng=np.random.default_rng(20270110 + int(f)*10 + gi*3 + ki)
                    bix=rng.integers(0,len(d),size=(10000,len(d)))
                    upper=float(np.quantile(d[bix].mean(axis=1),.975))
                    if upper >= 0:
                        ok=False
                        break
                if ok: feasible.append(gi)
            if feasible:
                pick=max(feasible)
            else:
                pick=0
            selected_gamma.append(float(GAMMAS[pick]));selected_idx.extend(np.flatnonzero(folds==f).tolist())
            print(f'{name}: outer fold={f}, selected gamma={GAMMAS[pick]:.2f}, training Pareto-feasible={bool(feasible)}',flush=True)
        order=np.asarray(selected_idx); gamma_by_idx=np.empty(len(subjects),np.float32)
        cursor=0
        for f in sorted(np.unique(folds)):
            idx=np.flatnonzero(folds==f);gamma_by_idx[idx]=selected_gamma[cursor];cursor+=1
        selected=np.stack([guarded[int(np.argmin(np.abs(GAMMAS-gamma_by_idx[i])))][i] for i in range(len(subjects))])
        selected_metrics=evaluate_meshes(selected,target,cache['region_labels'],scans,scan_faces,anchors,refs)
    else:
        if fixed_gamma is None:
            raise ValueError('locked cohort requires a training-selected fixed gamma')
        chosen=float(fixed_gamma)
        selected=np.stack([guarded[int(np.argmin(np.abs(GAMMAS-chosen)))][i] for i in range(len(subjects))])
        selected_metrics=evaluate_meshes(selected,target,cache['region_labels'],scans,scan_faces,anchors,refs)
        selected_gamma=[chosen]
    deltas={key:bootstrap(selected_metrics[key],base_metrics[key],260100+i) for i,key in enumerate(('whole','nose','scan','refRatioApe','baryRefApe'))}
    b0_deltas={key:bootstrap(selected_metrics[key],cached_b0_metrics[key],260200+i) for i,key in enumerate(('whole','nose','scan','refRatioApe','baryRefApe'))}
    return {'cohort':name,'subjects':len(subjects),'gammaGrid':GAMMAS.tolist(),'selectedGammaByOuterFold':selected_gamma,
            'lockedGamma' if fold is None else 'outerSelectedGammaSummary':selected_gamma,
            'pairedDeltasVsPerspectiveOff':deltas,'pairedDeltasVsCachedProductionB0':b0_deltas,
            'cachedProductionB0Metrics':{key:float(np.mean(value)) for key,value in cached_b0_metrics.items()},
            'preGuardFlipCountPerGamma':pre_flips,
            'retainedFlipsPerGamma':[0]*len(GAMMAS),'meanGuardRetentionPerGamma':retention,
            'subjectResults':[{'subject':int(subjects[i]),'selectedGamma':float(selected_gamma[0] if fold is None else gamma_by_idx[i]),
                               'wholeRmseMm':float(selected_metrics['whole'][i]),'noseRmseMm':float(selected_metrics['nose'][i]),
                               'predTo5023TriangleRmseMm':float(selected_metrics['scan'][i]),'refRatioApePercent':float(selected_metrics['refRatioApe'][i]),
                               'baryRefApePercent':float(selected_metrics['baryRefApe'][i]),'tgtRatio':float(selected_metrics['tgtRatio'][i]),
                               'baryRef':float(selected_metrics['baryRef'][i]),'refRatio':float(refs[i])} for i in range(len(subjects))]}


def main() -> None:
    started=time.time()
    cache=np.load(ROOT/'research-data/cgf-geometric-cache.npz',allow_pickle=False)
    scan=np.load(ROOT/'artifacts/v9_campaign/rdf_5023_scan_cache.npz',allow_pickle=False)
    oof=np.load(OUT/'agent2_wave2_dinov2_student_distill_cgf_oof_predictions.npz',allow_pickle=False)
    fold=oof['fold'].astype(int)
    trz=np.load(OUT/'agent2_wave1_flip_tta_rdf232_fuseshape.npz',allow_pickle=False)
    vaz=np.load(OUT/'agent2_wave1_flip_tta_rdf11_fuseshape.npz',allow_pickle=False)
    tr_ids=cache['tr_b_subject'].astype(int);va_ids=cache['va_b_subject'].astype(int)
    trmap={int(str(s).rsplit('_',1)[1]):trz['raw_b0'][i] for i,s in enumerate(trz['identity'])}
    vamap={int(str(s).rsplit('_',1)[1]):vaz['raw_b0'][i] for i,s in enumerate(vaz['identity'])}
    tr_b0=np.stack([trmap[int(s)] for s in tr_ids]);va_b0=np.stack([vamap[int(s)] for s in va_ids])
    tr_rows=json.loads((OUT/'agent2_wave9_rdf232_production_fuseshape_output.json').read_text())
    va_rows=json.loads((OUT/'agent2_wave9_rdf11_production_fuseshape_output.json').read_text())
    anchors=np.asarray([129,358,133,362],np.int64)
    train=cohort('RDF-232 OOF',tr_rows,tr_ids,fold,cache,scan,tr_b0,'tr_verts','tr_sids',cache['tr_b_target'],cache['tr_b_ref_ratio'],trz['triangles'],anchors)
    # The locked gamma is the modal fold-local training choice, tie-broken toward the larger gamma.
    from collections import Counter
    counts=Counter(train['selectedGammaByOuterFold'])
    locked_gamma=max(counts,key=lambda x:(counts[x],x))
    locked=cohort('RDF-11 locked',va_rows,va_ids,None,cache,scan,va_b0,'va_verts','va_sids',cache['va_b_target'],cache['va_b_ref_ratio'],vaz['triangles'],anchors,fixed_gamma=locked_gamma)
    result={'experiment':'agent2_wave9_fold_local_perspective_blend',
      'protocol':'five gamma interpolation values between exact fuseShape perspective-off/on meshes; gamma choice uses only other RDF-232 GroupKFold folds and requires paired-bootstrap 95% upper bounds below zero for whole, nose and exact scan deltas; if no nonzero gamma qualifies, select zero; locked gamma is modal outer-fold choice; B0 topology guard; exact 5023-scan scoring',
      'gammaGrid':GAMMAS.tolist(),'lockedGammaFromRdf232Only':locked_gamma,'train':train,'locked':locked,'runtimeSec':time.time()-started,'gpuName':torch.cuda.get_device_name(0)}
    path=OUT/'agent2_wave9_perspective_gamma_oof_locked_result.json'
    path.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
