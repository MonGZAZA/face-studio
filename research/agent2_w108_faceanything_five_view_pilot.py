"""W108: run official Face Anything jointly on five uncalibrated HSRD RGB crops."""
from __future__ import annotations
import gc, hashlib, json, os, time, traceback
from pathlib import Path
import cv2, numpy as np, torch
from scipy.spatial import cKDTree
from huggingface_hub import HfApi, hf_hub_download

ROOT=Path('/content/workspace')
INPUT=ROOT/'agent2_w107_hsrd_pilot/image_selected_face_crops'
MODEL_DIR=ROOT/'agent2_w108_models'
HF_HOME=ROOT/'agent2_w108_hf_cache'
OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w108_faceanything_five_view_pilot_result.json'
REPO='UmutKocasari/FaceAnything'

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def finish(result):
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)

def main():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W108 requires Colab Pro NVIDIA L4')
    t0=time.monotonic();MODEL_DIR.mkdir(parents=True,exist_ok=True);HF_HOME.mkdir(parents=True,exist_ok=True)
    os.environ['HF_HOME']=str(HF_HOME)
    os.environ['MPLBACKEND']='Agg'
    images=sorted(INPUT.glob('view_*.jpg'))
    masks=[INPUT/f'{p.stem}.mask.png' for p in images]
    if len(images)!=5 or not all(p.exists() for p in masks):
        raise RuntimeError(f'Expected five RGB crops and five masks; got {len(images)}, masks={sum(p.exists() for p in masks)}')
    input_meta=[]
    for p,m in zip(images,masks):
        im=cv2.imread(str(p));mk=cv2.imread(str(m),cv2.IMREAD_GRAYSCALE)
        input_meta.append({'rgb':p.name,'rgbBytes':p.stat().st_size,'rgbSha256':digest(p),
            'mask':m.name,'maskBytes':m.stat().st_size,'maskSupportFraction':float((mk>0).mean()),
            'width':im.shape[1],'height':im.shape[0]})
    result={'experiment':'agent2_w108_faceanything_five_view_pilot','gpu':torch.cuda.get_device_name(0),
        'vramGiB':torch.cuda.get_device_properties(0).total_memory/1024**3,'python':'3.12 isolated venv',
        'torch':torch.__version__,'inputs':input_meta,'inputContract':'exactly five RGB crops; no XMP, camera IDs, or extrinsics passed',
        'checkpointRepo':REPO,'checkpointLicense':'cc-by-nc-4.0','checkpointBytes':None,
        'baseModel':'depth-anything/DA3-GIANT-1.1','allModelPayloadsRemainOnColab':True}
    model=None
    try:
        info=HfApi().model_info(REPO,files_metadata=True)
        sib=next((x for x in (info.siblings or []) if x.rfilename=='checkpoint.pt'),None)
        if sib is None or sib.size is None:raise RuntimeError('Checkpoint file size unavailable from Hub metadata')
        result['checkpointBytes']=int(sib.size)
        print(f"Downloading official research checkpoint to Colab scratch ({sib.size} bytes)",flush=True)
        checkpoint=hf_hub_download(repo_id=REPO,filename='checkpoint.pt',local_dir=str(MODEL_DIR))
        result['checkpointSha256']=digest(Path(checkpoint))
        result['checkpointDownloadedBytes']=Path(checkpoint).stat().st_size
        from faceanything.model import load_model
        from faceanything.predict import run_inference
        # Keep PyTorch's safe weights-only deserialization enabled for the public .pt checkpoint.
        original_load=torch.load
        def safe_load(*args,**kwargs):
            kwargs['weights_only']=True
            return original_load(*args,**kwargs)
        torch.load=safe_load
        try:
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();t_load=time.monotonic()
            model=load_model(checkpoint,device='cuda',verbose=True)
            torch.cuda.synchronize();result['modelLoadSec']=round(time.monotonic()-t_load,3)
            result['modelLoadPeakAllocatedGiB']=torch.cuda.max_memory_allocated()/1024**3
            result['modelLoadPeakReservedGiB']=torch.cuda.max_memory_reserved()/1024**3
        finally:torch.load=original_load
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();t_inf=time.monotonic()
        pred=run_inference(model,[str(p) for p in images],mask_paths=[str(p) for p in masks],
            process_res=504,monocular=False,conf_percentile=0.0,per_frame=False)
        torch.cuda.synchronize();result['inferenceSec']=round(time.monotonic()-t_inf,3)
        result['inferencePeakAllocatedGiB']=torch.cuda.max_memory_allocated()/1024**3
        result['inferencePeakReservedGiB']=torch.cuda.max_memory_reserved()/1024**3
        result['depthShape']=list(pred.depth.shape);result['intrinsicsShape']=list(pred.intrinsics.shape)
        result['extrinsicsShape']=list(pred.extrinsics.shape)
        result['canonicalShape']=None if pred.canonical is None else list(pred.canonical.shape)
        result['validFractionPerView']=[float(x.mean()) for x in pred.valid]
        result['depthFiniteFractionPerView']=[float(np.isfinite(x).mean()) for x in pred.depth]
        result['canonicalFiniteFractionPerView']=(None if pred.canonical is None else
            [float(np.isfinite(x).all(axis=-1).mean()) for x in pred.canonical])
        rotations=pred.extrinsics[:,:3,:3]
        result['poseRotationDeterminants']=[float(np.linalg.det(r)) for r in rotations]
        result['poseOrthogonalityResiduals']=[float(np.linalg.norm(r.T@r-np.eye(3))) for r in rotations]
        result['poseTranslations']=[[float(v) for v in e[:3,3]] for e in pred.extrinsics]
        pair_stats=[]
        if pred.canonical is not None:
            coords=pred.canonical
            for i in range(len(images)):
                ai=pred.valid[i]&np.isfinite(coords[i]).all(axis=-1)
                pi=coords[i][ai]
                if len(pi)>5000:pi=pi[np.linspace(0,len(pi)-1,5000).astype(int)]
                for j in range(i+1,len(images)):
                    aj=pred.valid[j]&np.isfinite(coords[j]).all(axis=-1);pj=coords[j][aj]
                    if len(pj)>5000:pj=pj[np.linspace(0,len(pj)-1,5000).astype(int)]
                    if len(pi)==0 or len(pj)==0:pair_stats.append({'views':[i,j],'median':None,'p95':None});continue
                    d=cKDTree(pj).query(pi,k=1,workers=1)[0]
                    pair_stats.append({'views':[i,j],'median':float(np.median(d)),'p95':float(np.quantile(d,.95)),
                        'sampleCount':[len(pi),len(pj)]})
        result['canonicalPairwiseNearestNeighborDistances']=pair_stats
        result['status']='COMPLETE'
        result['claimBoundary']='single-identity inference feasibility only; no scan score, no accuracy or production claim'
    except Exception as exc:
        result.update({'status':'FAILED','errorType':type(exc).__name__,'error':str(exc),
            'traceback':traceback.format_exc()[-10000:],'claimBoundary':'no reconstruction accuracy claim'})
    finally:
        if model is not None:del model
        gc.collect();torch.cuda.empty_cache()
    result['runtimeSec']=round(time.monotonic()-t0,3)
    result['workspaceFreeBytesAfterRun']=__import__('shutil').disk_usage(ROOT).free
    finish(result)

if __name__=='__main__':main()
