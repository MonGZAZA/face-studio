"""W114: one-identity metric-depth probe against XMP-projected HSRD LOD2."""
from __future__ import annotations
import gc, hashlib, json, os, re, time, traceback, urllib.request, zipfile
from pathlib import Path
import cv2, numpy as np, torch

ROOT=Path('/content/workspace')
INPUT=ROOT/'agent2_w107_hsrd_pilot/image_selected_face_crops'
MODEL_DIR=ROOT/'agent2_w108_models'; HF_HOME=ROOT/'agent2_w108_hf_cache'
WORK=ROOT/'agent2_w114_hsrd_depth_probe'
OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w114_hsrd_faceanything_depth_surface_probe_result.json'
W107=ROOT/'artifacts/agent2_colab_explorer/agent2_w107_image_only_five_view_selector_result.json'
W108=ROOT/'artifacts/agent2_colab_explorer/agent2_w108_faceanything_five_view_pilot_result.json'
W113=ROOT/'artifacts/agent2_colab_explorer/agent2_w113_five_view_xmp_registration_audit_result.json'
REPO='digitalrealitylab/HSRD-100';PREFIX='data/HSR0040/HSR0040-Body-004';MODEL_REPO='UmutKocasari/FaceAnything'
RES=504

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def download(url,path,expected):
    h=hashlib.sha256();n=0;req=urllib.request.Request(url,headers={'User-Agent':'FaceStudio-Agent2-research/1.0'})
    with urllib.request.urlopen(req,timeout=300) as src,path.open('wb') as dst:
        while True:
            b=src.read(8*1024*1024)
            if not b:break
            dst.write(b);h.update(b);n+=len(b)
    if n!=expected:raise RuntimeError(f'archive byte mismatch {n}!={expected}')
    return {'bytes':n,'sha256':h.hexdigest()}

def xmp_attr(text,name):
    m=re.search(rf'xcr:{name}="([^"]+)"',text)
    if not m:raise RuntimeError(f'missing XMP {name}')
    return m.group(1)

def xmp_elem(text,name,n):
    m=re.search(rf'<xcr:{name}>([^<]+)</xcr:{name}>',text)
    if not m:raise RuntimeError(f'missing XMP {name}')
    a=np.fromstring(m.group(1),sep=' ')
    if len(a)!=n:raise RuntimeError(f'XMP {name} needs {n} floats, got {len(a)}')
    return a

def obj_arrays(z,info):
    vertices=[];faces=[]
    with z.open(info) as f:
        for raw in f:
            if raw.startswith(b'v '):
                a=raw.decode('ascii','ignore').split()
                if len(a)>=4:vertices.append([float(a[1]),float(a[2]),float(a[3])])
            elif raw.startswith(b'f '):
                a=raw.decode('ascii','ignore').split()[1:]
                ids=[int(x.split('/')[0])-1 for x in a]
                for i in range(1,len(ids)-1):faces.append([ids[0],ids[i],ids[i+1]])
    return np.asarray(vertices,np.float64),np.asarray(faces,np.int32)

def raster_depth(points,faces,R,C,K,crop_xyxy,size=RES):
    # Fixed publisher XMP transform. Scoring uses XMP only after model inference.
    rvec,_=cv2.Rodrigues(R);tvec=(-R@C.reshape(3,1)).reshape(3,1)
    projected,_=cv2.projectPoints(points,rvec,tvec,K,np.zeros(5))
    uv=projected.reshape(-1,2)
    x0,y0,x1,y1=crop_xyxy;scale=size/max(x1-x0,y1-y0)
    uv=(uv-np.array([x0,y0]))*scale
    cam=(points-C)@R.T
    z=cam[:,2]
    depth=np.full((size,size),np.nan,np.float32)
    # LOD2 has ~10k faces; small crop-space triangles keep this CPU raster pass bounded.
    for tri in faces:
        zz=z[tri]
        if np.any(zz<=1e-5) or not np.isfinite(zz).all():continue
        p=uv[tri]
        if not np.isfinite(p).all():continue
        xa=max(0,int(np.floor(p[:,0].min())));xb=min(size-1,int(np.ceil(p[:,0].max())))
        ya=max(0,int(np.floor(p[:,1].min())));yb=min(size-1,int(np.ceil(p[:,1].max())))
        if xb<xa or yb<ya:continue
        a,b,c=p;den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-8:continue
        yy,xx=np.mgrid[ya:yb+1,xa:xb+1]
        w0=((b[1]-c[1])*(xx-c[0])+(c[0]-b[0])*(yy-c[1]))/den
        w1=((c[1]-a[1])*(xx-c[0])+(a[0]-c[0])*(yy-c[1]))/den
        w2=1-w0-w1;inside=(w0>=-1e-5)&(w1>=-1e-5)&(w2>=-1e-5)
        invz=w0/zz[0]+w1/zz[1]+w2/zz[2]
        tri_depth=np.where(invz>0,1/invz,np.nan)
        view=depth[ya:yb+1,xa:xb+1]
        upd=inside&np.isfinite(tri_depth)&(~np.isfinite(view)|(tri_depth<view))
        view[upd]=tri_depth[upd]
    return depth

def main():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('W114 requires Colab L4')
    t0=time.monotonic();MODEL_DIR.mkdir(parents=True,exist_ok=True);HF_HOME.mkdir(parents=True,exist_ok=True);WORK.mkdir(parents=True,exist_ok=True)
    os.environ['HF_HOME']=str(HF_HOME);os.environ['MPLBACKEND']='Agg'
    imgs=sorted(INPUT.glob('view_*.jpg'));masks=[INPUT/f'{p.stem}.mask.png' for p in imgs]
    if len(imgs)!=5 or not all(p.exists() for p in masks):raise RuntimeError('requires exact existing five crops and masks')
    old=json.loads(W108.read_text(encoding='utf-8'));expected=old['inputs']
    input_hashes=[digest(p) for p in imgs]
    if input_hashes!=[x['rgbSha256'] for x in expected]:raise RuntimeError('W108 input crop hashes differ; stop before scoring')
    sel=json.loads(W107.read_text(encoding='utf-8'))['selectedFiveViews']
    if len(sel)!=5:raise RuntimeError('W107 does not record exactly five selected sources')
    registration=json.loads(W113.read_text(encoding='utf-8'))
    reg_by_camera={x['camera']:x for x in registration['views']}
    # Fetch only one paired photo archive and LOD2 scan; both remain on ephemeral Colab scratch.
    api=f'https://huggingface.co/api/datasets/{REPO}/tree/main/{PREFIX}?recursive=true&expand=true'
    with urllib.request.urlopen(api,timeout=90) as r:tree=json.loads(r.read())
    photo=next(x for x in tree if x.get('path','').endswith('-Photos.zip') and (x.get('size') or 0)>1000)
    scan=next(x for x in tree if x.get('path','').endswith('-Scan-LOD2.zip') and (x.get('size') or 0)>1000)
    pz=WORK/'agent2_photos.zip';sz=WORK/'agent2_scan.zip'
    ph=({'bytes':pz.stat().st_size,'reusedColabScratch':True} if pz.exists() and pz.stat().st_size==int(photo['size'])
        else download(f'https://huggingface.co/datasets/{REPO}/resolve/main/{photo["path"]}',pz,int(photo['size'])))
    sh=({'bytes':sz.stat().st_size,'reusedColabScratch':True} if sz.exists() and sz.stat().st_size==int(scan['size'])
        else download(f'https://huggingface.co/datasets/{REPO}/resolve/main/{scan["path"]}',sz,int(scan['size'])))
    source_data=[]
    with zipfile.ZipFile(pz) as z:
        byname={x.filename.casefold():x for x in z.infolist() if not x.is_dir()}
        for pick in sel:
            stem=Path(pick['archiveName']).stem
            img_info=next(x for x in byname.values() if Path(x.filename).stem.casefold()==stem.casefold() and Path(x.filename).suffix.lower() in {'.jpg','.jpeg'})
            xmp_info=next(x for x in byname.values() if Path(x.filename).stem.casefold()==stem.casefold() and Path(x.filename).suffix.lower()=='.xmp')
            source_data.append((stem,z.read(img_info),z.read(xmp_info).decode('utf-8')))
    with zipfile.ZipFile(sz) as z:
        obj=next(x for x in z.infolist() if x.filename.lower().endswith('.obj'));points,faces=obj_arrays(z,obj)

    # Inference receives only the exact five RGB crops and their RGB-derived masks.
    from huggingface_hub import HfApi,hf_hub_download
    from faceanything.model import load_model
    from faceanything.predict import run_inference
    info=HfApi().model_info(MODEL_REPO,files_metadata=True)
    sib=next(x for x in info.siblings or [] if x.rfilename=='checkpoint.pt')
    checkpoint=hf_hub_download(repo_id=MODEL_REPO,filename='checkpoint.pt',local_dir=str(MODEL_DIR))
    original_load=torch.load
    def safe_load(*args,**kwargs):kwargs['weights_only']=True;return original_load(*args,**kwargs)
    torch.load=safe_load
    try:model=load_model(checkpoint,device='cuda',verbose=True)
    finally:torch.load=original_load
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();tinf=time.monotonic()
    pred=run_inference(model,[str(p) for p in imgs],mask_paths=[str(p) for p in masks],process_res=RES,
        monocular=False,conf_percentile=0.0,per_frame=False)
    torch.cuda.synchronize();inference_sec=time.monotonic()-tinf
    joint_peak_allocated=torch.cuda.max_memory_allocated()/1024**3
    joint_peak_reserved=torch.cuda.max_memory_reserved()/1024**3
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();tsingle=time.monotonic()
    pred_independent=run_inference(model,[str(p) for p in imgs],mask_paths=[str(p) for p in masks],process_res=RES,
        monocular=True,conf_percentile=0.0,per_frame=True)
    torch.cuda.synchronize();independent_inference_sec=time.monotonic()-tsingle
    independent_peak_allocated=torch.cuda.max_memory_allocated()/1024**3
    independent_peak_reserved=torch.cuda.max_memory_reserved()/1024**3
    pred_depth=np.asarray(pred.depth);pred_valid=np.asarray(pred.valid,dtype=bool)
    independent_depth=np.asarray(pred_independent.depth);independent_valid=np.asarray(pred_independent.valid,dtype=bool)
    view_metrics=[]
    for i,(stem,rgbbytes,xmp) in enumerate(source_data):
        im=cv2.imdecode(np.frombuffer(rgbbytes,np.uint8),cv2.IMREAD_COLOR);h,w=im.shape[:2]
        # Recompute only the crop geometry from image-derived landmarks; do not read XMP here.
        crop_w,crop_h=ImageSize(imgs[i])
        meta=expected[i]
        # W107 output images are square; recover the source-to-crop transform by matching
        # image-only detector landmarks exactly as in the saved selector script.
        # Reuse the crop center computed by the image-only W113 landmark pass;
        # do not install a second detector stack in the isolated model venv.
        reg=reg_by_camera.get(stem)
        if reg is None:raise RuntimeError(f'W113 has no matching image-only crop center for {stem}')
        hb=reg['headBoxPx'];cx=(hb[0]+hb[2])/2;cy=(hb[1]+hb[3])/2
        crop_xyxy=[round(cx-crop_w/2),round(cy-crop_h/2),round(cx-crop_w/2)+crop_w,round(cy-crop_h/2)+crop_h]
        R=xmp_elem(xmp,'Rotation',9).reshape(3,3);C=xmp_elem(xmp,'Position',3)
        f35=float(xmp_attr(xmp,'FocalLength35mm'));ppu=float(xmp_attr(xmp,'PrincipalPointU'));ppv=float(xmp_attr(xmp,'PrincipalPointV'))
        fpx=f35/36*w;K=np.array([[fpx,0,w*(.5+ppu)],[0,fpx,h*(.5+ppv)],[0,0,1]],np.float64)
        gt=raster_depth(points,faces,R,C,K,crop_xyxy,RES)
        pm=cv2.imread(str(masks[i]),cv2.IMREAD_GRAYSCALE)
        pm=cv2.resize(pm,(RES,RES),interpolation=cv2.INTER_NEAREST)>127
        d=pred_depth[i];ok=pred_valid[i]&np.isfinite(d)&np.isfinite(gt)&(gt>0)&pm
        n=int(ok.sum())
        if n:
            err=d[ok]-gt[ok]
            met={'rmse_m':float(np.sqrt(np.mean(err**2))),'absRel':float(np.mean(np.abs(err)/gt[ok])),
                 'medianAbsError_m':float(np.median(np.abs(err))),'meanBias_m':float(np.mean(err))}
            met['predictionQuantiles_m']=[float(x) for x in np.quantile(d[ok],[0,.25,.5,.75,1])]
            met['scanDepthQuantiles_m']=[float(x) for x in np.quantile(gt[ok],[0,.25,.5,.75,1])]
        else:met={'rmse_m':None,'absRel':None,'medianAbsError_m':None,'meanBias_m':None}
        single_ok=independent_valid[i]&np.isfinite(independent_depth[i])&np.isfinite(gt)&(gt>0)&pm
        if single_ok.any():
            se=independent_depth[i][single_ok]-gt[single_ok]
            single_met={'rmse_m':float(np.sqrt(np.mean(se**2))),'absRel':float(np.mean(np.abs(se)/gt[single_ok])),
                'medianAbsError_m':float(np.median(np.abs(se))),'meanBias_m':float(np.mean(se))}
        else:single_met={'rmse_m':None,'absRel':None,'medianAbsError_m':None,'meanBias_m':None}
        view_metrics.append({'camera':stem,'inputCropSha256':input_hashes[i],'cropRectXYXY':crop_xyxy,
            'groundTruthRasterPixels':int(np.isfinite(gt).sum()),'rgbMaskPixels':int(pm.sum()),'modelValidPixels':int(pred_valid[i].sum()),
            'evaluatedPixels':n,'jointFiveViewDepthMetrics':met,
            'independentSingleViewDepthMetrics':single_met,'independentEvaluatedPixels':int(single_ok.sum())})
    result={'experiment':'agent2_w114_hsrd_faceanything_depth_surface_probe','status':'COMPLETE',
        'gpu':torch.cuda.get_device_name(0),'vramGiB':torch.cuda.get_device_properties(0).total_memory/1024**3,
        'python':'3.12 isolated venv','torch':torch.__version__,'subject':'HSR0040','pose':'HSR0040-Body-004',
        'inputContract':'exactly five crop hashes match W108; inference receives RGB and RGB-derived masks only; XMP/scan held until scoring',
        'checkpointLicense':'cc-by-nc-4.0; research-only','checkpointBytes':int(sib.size),'checkpointSha256':digest(Path(checkpoint)),
        'scanLod2Vertices':len(points),'scanLod2Faces':len(faces),'photoArchive':ph,'scanArchive':sh,
        'inferenceSec':round(inference_sec,3),'peakAllocatedGiB':joint_peak_allocated,
        'peakReservedGiB':joint_peak_reserved,
        'independentPerFrameInferenceSec':round(independent_inference_sec,3),
        'independentPeakAllocatedGiB':independent_peak_allocated,'independentPeakReservedGiB':independent_peak_reserved,
        'depthShape':list(pred_depth.shape),
        'viewMetrics':view_metrics,'archivesRemovedAfterInspection':True,'payloadsRemainOnColabOnly':True,
        'runtimeSec':round(time.monotonic()-t0,2),
        'claimBoundary':'one identity only; diagnostic metric-depth comparison against projected LOD2 mesh; no cohort accuracy claim, bootstrap, 5,023-vertex metric, or production conclusion'}
    pz.unlink(missing_ok=True);sz.unlink(missing_ok=True);del model;gc.collect();torch.cuda.empty_cache()
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2),flush=True)

def ImageSize(path):
    im=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if im is None:raise RuntimeError(f'cannot read crop {path}')
    return im.shape[1],im.shape[0]

if __name__=='__main__':
    try:main()
    except Exception as e:
        OUT.parent.mkdir(parents=True,exist_ok=True)
        OUT.write_text(json.dumps({'experiment':'agent2_w114_hsrd_faceanything_depth_surface_probe','status':'FAILED',
            'errorType':type(e).__name__,'error':str(e),'traceback':traceback.format_exc()[-12000:]},indent=2)+'\n',encoding='utf-8')
        raise
