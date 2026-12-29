"""W147: attribute the W143 ratio change to its two defining mesh edges."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
FUSED = OUT / 'agent2_w124_soft_ratio_anchor_fuse_output.json'
W146 = OUT / 'agent2_w146_multi_null_weight_sensitivity_fused.json'
RESULT = OUT / 'agent2_w147_ratio_component_attribution_result.json'
PROGRESS = OUT / 'agent2_w147_ratio_component_attribution_progress.json'
SEED = 20261470
KEYS = ('wholeMm','noseMm','scanRmsMm','refRatioApePct','baryRefApePct',
        'numeratorLenMm','denominatorLenMm','numeratorRelErrorPct','denominatorRelErrorPct',
        'signedLogRatioResidual')


def ratio(mesh: np.ndarray) -> float:
    numerator = np.linalg.norm(mesh[129] - mesh[358])
    denominator = np.linalg.norm(mesh[133] - mesh[362])
    return float(numerator / max(float(denominator), 1e-9))


def boot(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = np.asarray(candidate, np.float64) - np.asarray(baseline, np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(10_000, len(delta)))
    ci = np.quantile(delta[idx].mean(axis=1), (0.025, 0.975))
    return {'meanCandidateMinusBaseline': float(delta.mean()), 'ci95': [float(ci[0]), float(ci[1])],
            'subjects': int(len(delta)), 'bootstrapResamples': 10_000}


def main() -> None:
    started = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W147 requires the Colab Pro NVIDIA L4 worker')
    rows, fused = json.loads(FUSED.read_text()), json.loads(W146.read_text())
    if len(rows) != 232 or len(fused) != 232:
        raise RuntimeError('expected 232 RDF-232 rows in W124 and W146 artifacts')
    subjects = [int(x['subject']) for x in rows]
    if subjects != [int(x['subject']) for x in fused]:
        raise RuntimeError('W124 and W146 subject order mismatch')
    if any('rawMesh' not in a or 'distinctWeightedMesh' not in b for a,b in zip(rows,fused)):
        raise RuntimeError('raw or weighted mesh missing from frozen inputs')

    geo = np.load(Path('/content/nvme_cache/cgf-geometric-cache.npz'), allow_pickle=False)
    scan = np.load(Path('/content/nvme_cache/rdf_5023_scan_cache.npz'), allow_pickle=False)
    if geo['tr_b_subject'].astype(int).tolist() != subjects:
        raise RuntimeError('RDF-232 subject order mismatch with geometry cache')
    base_mesh = geo['tr_b_m_full'].astype(np.float32)
    target = geo['tr_b_target'].astype(np.float32)
    pred = np.empty((232,2,468,3),np.float32)
    for i,(a,b) in enumerate(zip(rows,fused)):
        pred[i,0] = np.asarray(a['rawMesh'],np.float32).reshape(468,3)
        pred[i,1] = np.asarray(b['distinctWeightedMesh'],np.float32).reshape(468,3)
        if len(a['raw']) != 5 or any(not np.isfinite(np.asarray(v['landmarks'],np.float32)).all() for v in a['raw']):
            raise RuntimeError(f'subject {subjects[i]} has invalid five-view raw input')
    if not np.isfinite(pred).all():
        raise RuntimeError('raw or weighted mesh contains non-finite coordinates')
    device = torch.device('cuda')
    import sys
    sys.path.insert(0,str(ROOT/'research'))
    from cgf_net import closest_point_on_scan_gpu, local_jacobian_topology_guard
    faces = torch.as_tensor(geo['triangles'].astype(np.int64),device=device,dtype=torch.long)
    adj = torch.as_tensor(geo['adj_1ring'].astype(np.float32),device=device)
    base = np.repeat(base_mesh[:,None],2,axis=1).reshape(-1,468,3)
    safe_t,retention_t,flips_t = local_jacobian_topology_guard(
        torch.as_tensor(base,device=device),torch.as_tensor(pred.reshape(-1,468,3)-base,device=device),
        faces,adj,min_ratio=.10,steps=12)
    safe = safe_t.cpu().numpy().reshape(232,2,468,3)
    flips = int(flips_t.sum().item())
    labels, names = geo['region_labels'], [x.decode() if isinstance(x,bytes) else str(x) for x in geo['region_names']]
    nose = labels == next(i for i,n in enumerate(names) if 'nose' in n.lower())
    ref = geo['tr_b_ref_ratio'].astype(np.float64)
    scan_faces = torch.as_tensor(scan['faces'].astype(np.int64),device=device,dtype=torch.long)
    scan_map = {int(s):i for i,s in enumerate(scan['tr_sids'])}
    methods = ('raw','distinctWeighted')
    metrics = {m:{k:np.zeros(232,np.float64) for k in KEYS} for m in methods}
    components = {m:{k:np.zeros(232,np.float64) for k in ('numeratorMm','denominatorMm','baryTargetRatio')}
                  for m in methods}
    for i,sid in enumerate(subjects):
        tgt = target[i]
        tnum = float(np.linalg.norm(tgt[129]-tgt[358]))
        tden = float(np.linalg.norm(tgt[133]-tgt[362]))
        tratio = tnum/max(tden,1e-9)
        scan_vertices = torch.as_tensor(scan['tr_verts'][scan_map[sid]].astype(np.float32),device=device)
        for j,m in enumerate(methods):
            mesh = safe[i,j]
            num = float(np.linalg.norm(mesh[129]-mesh[358]))
            den = float(np.linalg.norm(mesh[133]-mesh[362]))
            value = num/max(den,1e-9)
            components[m]['numeratorMm'][i] = num*10
            components[m]['denominatorMm'][i] = den*10
            components[m]['baryTargetRatio'][i] = tratio
            metrics[m]['wholeMm'][i] = float(np.sqrt(np.mean((mesh-tgt)**2))*10)
            metrics[m]['noseMm'][i] = float(np.sqrt(np.mean((mesh[nose]-tgt[nose])**2))*10)
            _,_,dist = closest_point_on_scan_gpu(torch.as_tensor(mesh,device=device),scan_vertices,scan_faces,chunk=768)
            metrics[m]['scanRmsMm'][i] = float(torch.sqrt(torch.mean(dist*dist)).item()*10)
            metrics[m]['refRatioApePct'][i] = float(100*abs(value/ref[i]-1))
            metrics[m]['baryRefApePct'][i] = float(100*abs(value/tratio-1))
            metrics[m]['numeratorLenMm'][i] = num*10
            metrics[m]['denominatorLenMm'][i] = den*10
            metrics[m]['numeratorRelErrorPct'][i] = 100*(num/max(tnum,1e-9)-1)
            metrics[m]['denominatorRelErrorPct'][i] = 100*(den/max(tden,1e-9)-1)
            metrics[m]['signedLogRatioResidual'][i] = float(np.log(max(value,1e-12)/max(tratio,1e-12)))
        if (i+1)%40==0 or i==231:
            PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','subjectsProcessed':i+1,
                                            'subjectsExpected':232,'retainedTriangleFlips':flips})+'\n')
            print(f'W147 scan and ratio attribution {i+1}/232',flush=True)
    contrasts = {k:boot(metrics['distinctWeighted'][k],metrics['raw'][k],SEED+i) for i,k in enumerate(KEYS)}
    scan_gain = metrics['raw']['scanRmsMm']-metrics['distinctWeighted']['scanRmsMm']
    bary_delta = metrics['distinctWeighted']['baryRefApePct']-metrics['raw']['baryRefApePct']
    observed = float(spearmanr(scan_gain,bary_delta).statistic)
    rng = np.random.default_rng(SEED+100)
    corr_boot = np.empty(10_000,np.float64)
    corr_null = np.empty(10_000,np.float64)
    for b in range(10_000):
        ix = rng.integers(0,232,size=232)
        corr_boot[b] = spearmanr(scan_gain[ix],bary_delta[ix]).statistic
        corr_null[b] = spearmanr(rng.permutation(scan_gain),bary_delta).statistic
    corr_ci = np.quantile(corr_boot,(.025,.975))
    null_ci = np.quantile(corr_null,(.025,.975))
    out={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w147_ratio_component_attribution',
         'status':'diagnostic_complete','gpu':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-started,3),
         'subjects':232,'viewsPerSubject':5,'pairedContrastsWeightedMinusRaw':contrasts,
         'scanGainVsBaryRefApeChangeSpearman':{'rho':observed,'bootstrapCi95':[float(corr_ci[0]),float(corr_ci[1])],
                                               'permutationNull95':[float(null_ci[0]),float(null_ci[1])],
                                               'subjects':232,'bootstrapResamples':10000,'permutationResamples':10000},
         'absoluteMeanMetrics':{m:{k:float(v.mean()) for k,v in metrics[m].items()} for m in methods},
         'topology':{'meshesChecked':464,'retainedTriangleFlips':flips,
                     'meanDisplacementRetention':{m:float(retention_t.cpu().numpy().reshape(232,2)[:,j].mean())
                                                  for j,m in enumerate(methods)}},
         'claimBoundary':'RDF-232 diagnostic attribution only; no candidate selection, RDF-11, external, or production claim.'}
    RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':232,'resultStatus':out['status'],
                                    'retainedTriangleFlips':flips})+'\n')
    print(json.dumps(out,indent=2,allow_nan=False),flush=True)


if __name__ == '__main__':
    main()
