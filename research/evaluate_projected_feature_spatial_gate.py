from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader
import experiment_normal_guided_local_alar_correction as alar
from dense_ply_io import write_ply
from train_realdenseface_topology_regularized_corrector import (
    OUT_DIR, BASE_REPORT, FS_PATH, TARGETS_PATH, CHECKPOINT, MESH_DIR as TOPOLOGY_MESH_DIR,
    SCALE_MM, SEED, VertexViewCorrector, ProjectedSubjects, load_records, predict_metrics,
    mesh_metrics, balanced_score, bootstrap)
from train_realdenseface_generic_dinov2_camera_normal_predictor import FEATURES

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=OUT_DIR/'projected-vertex-spatial-gate-corrector.json'
MESH_DIR=OUT_DIR/'projected-vertex-spatial-gate-corrector-meshes'

def gate(base,candidate,outside,sigma):
    ids=np.array([2,4,5,6,168,195,197,98,327,129,358],dtype=int)
    center=base[ids].mean(axis=0)
    dist=np.linalg.norm(base-center,axis=1)
    local=np.exp(-0.5*(dist/max(sigma,1e-8))**2)
    w=outside+(1-outside)*local
    return base+(candidate-base)*w[:,None]

def main():
    torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda': raise RuntimeError('CUDA required')
    records,corr,train_dirs,val_dirs=load_records(); fmap=np.load(FEATURES,mmap_mode='r')
    train_idx=np.array([i for i,r in enumerate(records) if r['split']=='train']); val_idx=np.array([i for i,r in enumerate(records) if r['split']=='validation'])
    early_idx=np.array([i for i in train_idx if records[i]['subject']%5==0])
    early_loader=DataLoader(ProjectedSubjects(records,fmap,early_idx),batch_size=2,shuffle=False,num_workers=0)
    val_loader=DataLoader(ProjectedSubjects(records,fmap,val_idx),batch_size=2,shuffle=False,num_workers=0)
    model=VertexViewCorrector().to(device); model.load_state_dict(torch.load(CHECKPOINT,map_location=device,weights_only=True)); model.eval()
    early=predict_metrics(model,early_loader,device,records,early_idx)
    validation=predict_metrics(model,val_loader,device,records,val_idx)
    grid=[]
    for outside in (0.0,0.25,0.5,0.75,1.0):
      for sigma in (10.0,20.0,35.0):
        rows=[]; bases=[]; flipped=0
        fs=json.loads(FS_PATH.read_text()); faces=np.asarray(fs['triangles'],dtype=np.int64).reshape(-1,3)
        for sid,e in early.items():
            cand=gate(e['baseline'],e['candidate'],outside,sigma)
            rows.append({'subject':sid,**mesh_metrics(cand,records[int(early_idx[list(early).index(sid)])]['target_mm'],records[int(early_idx[list(early).index(sid)])]['reference_ratio'])})
            bases.append({'subject':sid,**e['baselineMetrics']})
            flipped+=alar.mesh_quality(e['baseline'],cand,faces)['orientationFlips']
        score=balanced_score(rows,bases)+ (1000.0 if flipped else 0.0)
        grid.append({'outsideCorrectionScale':outside,'sigmaMm':sigma,'earlyBalancedRelativeScore':score,'earlyTriangleFlips':flipped})
    selected=min(grid,key=lambda r:r['earlyBalancedRelativeScore']); outside=selected['outsideCorrectionScale']; sigma=selected['sigmaMm']
    val_rows=[]; base_rows=[]; topo_rows=[]
    gated={}
    for sid,e in validation.items():
        cand=gate(e['baseline'],e['candidate'],outside,sigma); gated[sid]=cand
        val_rows.append({'subject':sid,**mesh_metrics(cand,records[int(val_idx[list(validation).index(sid)])]['target_mm'],records[int(val_idx[list(validation).index(sid)])]['reference_ratio'])})
        base_rows.append({'subject':sid,**e['baselineMetrics']})
        topo_rows.append({'subject':sid,**e['candidateMetrics']})
    metric_deltas={}
    for key in val_rows[0]:
        if key=='subject': continue
        c=np.array([r[key] for r in val_rows]); b=np.array([r[key] for r in base_rows]); t=np.array([r[key] for r in topo_rows])
        metric_deltas[key]={'candidateMean':float(c.mean()),'baselineMean':float(b.mean()),'pairedVsFaceStudio':bootstrap(c,b,202612280+len(metric_deltas)),
                            'topologyRegularizedMean':float(t.mean()),'pairedVsTopology':bootstrap(c,t,202612290+len(metric_deltas))}
    report=json.loads(BASE_REPORT.read_text()); rmap={int(r['subject']):r for r in report['rows']}; ids=sorted(validation)
    target_full={int(r['subject']):r for r in json.loads(TARGETS_PATH.read_text())['datasets']['validation']['rows']}
    val_report=[rmap[s] for s in ids]; targets={s:target_full[s] for s in ids}
    fs=json.loads(FS_PATH.read_text()); faces=np.asarray(fs['triangles'],dtype=np.int64).reshape(-1,3); region_faces=np.load(alar.ASSETS,allow_pickle=False)['key_region_faces'].astype(np.int64)
    surfaces=alar.load_surfaces(val_report,targets,faces,region_faces)
    base_world={int(r['subject']):np.asarray(r['faceStudioPositionsMm']).reshape(468,3) for r in val_report}
    candidate_world={}
    for sid in ids:
      target_anchor=np.asarray(targets[sid]['referencePointsWorld'],dtype=np.float64); rot,scale,trans=alar.similarity_transform(gated[sid][alar.ANCHORS],target_anchor); candidate_world[sid]=scale*gated[sid]@rot+trans
    cs=alar.score_surfaces(val_report,candidate_world,faces,surfaces); bs=alar.score_surfaces(val_report,base_world,faces,surfaces)
    cw=np.array([r['wholeSurface']['mean_mm'] for r in cs]); bw=np.array([r['wholeSurface']['mean_mm'] for r in bs]); cf=np.array([r['faceRegionSurface']['mean_mm'] for r in cs]); bf=np.array([r['faceRegionSurface']['mean_mm'] for r in bs])
    MESH_DIR.mkdir(parents=True,exist_ok=True); quality={k:0 for k in ('degenerate','orientationFlips','areaRatioBelow0_1','areaRatioAbove10')}
    for sid in ids:
      points=gated[sid]; q=alar.mesh_quality(validation[sid]['baseline'],points,faces)
      for k in quality: quality[k]+=q[k]
      write_ply(MESH_DIR/f'validation-{sid:03d}.ply',SimpleNamespace(vertices=points/10,triangles=faces))
    out={'method':'training-fold-selected spatial gate on the topology-regularized projected-feature correction; full residual retained near the nose and shrunk by a Gaussian distance gate away from it',
         'trainingSubjects':186,'earlyStopSubjects':46,'validationSubjects':11,'gateSelectedOnEarlyStopOnly':selected,'gateSweep':grid,
         'selectionObjective':'Equal relative mean error across corresponding vertices, alar width, nose length, nasal height, tip projection, and width/IOD ratio; any triangle orientation flip incurs rejection penalty.',
         'validationMetrics':metric_deltas,'surfaceMetrics':{'candidateWholeMeanMm':float(cw.mean()),'baselineWholeMeanMm':float(bw.mean()),'wholeCandidateMinusBaseline':bootstrap(cw,bw,202612295),
             'candidateFaceRegionMeanMm':float(cf.mean()),'baselineFaceRegionMeanMm':float(bf.mean()),'faceCandidateMinusBaseline':bootstrap(cf,bf,202612296),
             'candidateRows':cs,'baselineRows':bs},
         'validationPredictions':{str(s):{'candidateMetrics':{k:v for k,v in row.items() if k!='subject'},
                                          'baselineMetrics':validation[s]['baselineMetrics']}
                                 for s,row in zip(sorted(gated),val_rows)},
         'meshQuality':quality,'limitations':['Same repeatedly used 11-subject RealDenseFace validation cohort; exploratory only.','Gate is selected on training-fold measurements, not scan-surface validation scores.','Calibrated capture intrinsics and controlled RealDenseFace acquisition; ordinary phone generalization is not measured.']}
    OUTPUT.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps({k:v for k,v in out.items() if k!='gateSweep'},indent=2))
if __name__=='__main__': main()
