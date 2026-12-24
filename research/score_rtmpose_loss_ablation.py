"""Select the RTMPose reprojection robust-loss scale on AST folds only."""
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from dense_ply_io import read_ply
from ratio_geometry import dlt, project, renderer_cameras
from ratio_rtmpose import FaceLandmarks
from score_eye_width import face_bounds
from ast_label_sensitivity import reference_definitions

SCALES=(0.5,1.,2.,4.,8.)

def ratio_fit(P, obs, sizes, fscale):
    pts=[]
    for i in range(4):
        p=np.asarray(P); q=np.asarray(obs[:,i]); init=dlt(p,q)
        pix=np.array([min(x) for x in sizes],float)
        def residual(x): return ((project(p,x[None])[:,0]-q)/pix[:,None]*512).ravel()
        fit=least_squares(residual,init,loss='soft_l1',f_scale=fscale,max_nfev=120)
        pts.append(fit.x if fit.success and np.isfinite(fit.x).all() else init)
    pts=np.asarray(pts); return float(np.linalg.norm(pts[0]-pts[1])/np.linalg.norm(pts[2]-pts[3]))

def observations_ast(data, detector):
    baseline=json.loads((data/'ast-face-five-photo-ratio-baseline.json').read_text()); run=data/'dense-benchmark/uvfacefusion/all'; K=np.array([[772.548,0,320],[0,772.548,320],[0,0,1.]])
    out=[]
    for item in baseline['rows']:
        frames=[cv2.imread(str(data/'ratio-original-frames'/str(item['subject'])/f'{i}.png')) for i in range(5)]; sizes=[f.shape[1::-1] for f in frames]
        bounds=face_bounds(run/'subjects'/str(item['subject']),sizes); obs=np.asarray([detector.detect(f,np.asarray(b)) for f,b in zip(frames,bounds)])
        P=np.asarray([K@e for e in renderer_cameras(item['views'],35.)]); out.append((item['subject'],P,obs,sizes,float(item['reference']['ratio'])))
    return out

def observations_external(data, dataset, detector):
    root=data/dataset; manifest=json.loads((root/'input-manifest.json').read_text()); marks=json.loads((root/'reference-marks.json').read_text()); reference_ratios={str(r['subject']):float(r['reference']['ratio']) for r in json.loads((root/'contour-holdout-results-canny.json').read_text())['results']}; run=data/'dense-benchmark/uvfacefusion'/f'{dataset}-all'; template,faces=read_ply(data/'UVFaceFusion/assets/canonical_mesh_flame.ply'); uvs=np.load(data/'UVFaceFusion/assets/canonical_mesh_flame_uvs.npy')
    from ratio_multiview_refinement import photo_correspondences
    from ratio_uv_anchors import estimate_uv_cameras
    out=[]
    for item in manifest['rows']:
        ref=marks[item['identity']];
        if str(item['subject']) not in reference_ratios: continue
        frames=[cv2.imread(str(root/'captures'/str(item['subject'])/f'{i}.png')) for i in range(5)]; sizes=[f.shape[1::-1] for f in frames]; folder=run/'subjects'/str(item['subject'])
        vertices,returned=read_ply(folder/'result.ply'); ids,pixels=photo_correspondences(folder,template,uvs,frames); P,_=estimate_uv_cameras(vertices[ids],pixels,sizes); bounds=face_bounds(folder,sizes); obs=np.asarray([detector.detect(f,np.asarray(b)) for f,b in zip(frames,bounds)])
        truth=reference_ratios[str(item['subject'])]; out.append((item['subject'],P,obs,sizes,truth))
    return out

def main(root=Path('research-data')):
    data=Path(root); detector=FaceLandmarks(data/'rtmpose-wflw.onnx'); ast=observations_ast(data,detector); _,_,_,_=reference_definitions(data); folds=json.loads((data/'ratio-comparison-exact/results.json').read_text())['folds']; by={str(s):(P,o,z,t) for s,P,o,z,t in ast}
    cv={}; full={}
    for scale in SCALES:
        vals={str(s):ratio_fit(P,o,z,scale) for s,P,o,z,t in ast}; truth={str(s):t for s,P,o,z,t in ast}; scores=[]
        for fold in folds:
            test={str(x) for x in fold if str(x) in vals}; train=[s for s in vals if s not in test]; scalar=np.exp(np.median([np.log(truth[s]/vals[s]) for s in train])); scores.extend(abs(vals[s]*scalar/truth[s]-1) for s in test)
        cv[str(scale)]=float(np.mean(scores)*100); full[str(scale)]=vals
    chosen=min(SCALES,key=lambda x:cv[str(x)]); scalar=np.exp(np.median([np.log(t/full[str(chosen)][str(s)]) for s,P,o,z,t in ast])); ext={}
    for dataset in ('multiface-fresh-v2','multiface-expansion'):
        rows=observations_external(data,dataset,detector); ext[dataset]={'n':len(rows),'mape':float(np.mean([abs(ratio_fit(P,o,z,chosen)*scalar/t-1)*100 for s,P,o,z,t in rows]))}
    out={'loss_scales_cv_mape_percent':cv,'chosen_scale':chosen,'ast_scalar':float(scalar),'external':ext}; (data/'rtmpose-loss-ablation.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))

if __name__=='__main__': main()
