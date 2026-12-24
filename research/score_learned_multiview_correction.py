"""Train a landmark-specific five-view correction head on AST-Face only."""
import json
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import least_squares
from dense_ply_io import read_ply
from ratio_geometry import project
from ratio_multiview_refinement import photo_correspondences
from ratio_rtmpose import FaceLandmarks
from ratio_uv_anchors import estimate_uv_cameras
from score_eye_width import face_bounds
from score_dense_benchmark import measure,reference_anchors
from ast_label_sensitivity import reference_definitions

def ridge_fit(x,y,lam):
    mean=x.mean(0); scale=x.std(0); scale[scale<1e-8]=1.; z=(x-mean)/scale; a=np.c_[np.ones(len(z)),z]; pen=np.diag([0.]+[lam]*z.shape[1]); return mean,scale,np.linalg.solve(a.T@a+pen,a.T@y)
def ridge_predict(model,x):
    mean,scale,beta=model; return np.c_[np.ones(len(x)),(x-mean)/scale]@beta

def extract_case(frames,folder,template,faces,uvs,anchors,detector,known_projection=None):
    sizes=[f.shape[1::-1] for f in frames]; vertices,returned=read_ply(folder/'result.ply')
    if not np.array_equal(returned,faces): raise ValueError('topology mismatch')
    ids,pixels=photo_correspondences(folder,template,uvs,frames)
    P=known_projection if known_projection is not None else estimate_uv_cameras(vertices[ids],pixels,sizes)[0]
    raw,points=measure(vertices,anchors); bounds=face_bounds(folder,sizes); detected=np.asarray([detector.detect(f,np.asarray(b)) for f,b in zip(frames,bounds)])
    residual=(detected-project(P,points)/1.0)
    residual=residual/(np.asarray([min(s) for s in sizes])[:,None,None])*512
    # Preserve landmark identity and view order. Include raw ratio so the head can learn nonlinear bias.
    feature=np.r_[np.log(max(raw,1e-8)),residual.ravel()]
    return raw,feature

def ast_cases(data,detector,template,faces,uvs,anchors):
    manifest=json.loads((data/'ast-face-five-photo-ratio-baseline.json').read_text()); labels,_,_,_=reference_definitions(data); run=data/'dense-benchmark/uvfacefusion/all'; out=[]
    for row in manifest['rows']:
        s=row['subject']; frames=[cv2.imread(str(data/'ratio-original-frames'/str(s)/f'{i}.png')) for i in range(5)]
        raw,feat=extract_case(frames,run/'subjects'/str(s),template,faces,uvs,anchors,detector)
        out.append({'subject':s,'raw':raw,'feature':feat.tolist(),'truth':labels[s]})
    return out

def external_cases(data,dataset,detector,template,faces,uvs,anchors):
    root=data/dataset; manifest=json.loads((root/'input-manifest.json').read_text()); refs={str(r['subject']):float(r['reference']['ratio']) for r in json.loads((root/'contour-holdout-results-canny.json').read_text())['results']}; run=data/'dense-benchmark/uvfacefusion'/f'{dataset}-all'; out=[]
    for row in manifest['rows']:
        s=str(row['subject']);
        if s not in refs: continue
        frames=[cv2.imread(str(root/'captures'/s/f'{i}.png')) for i in range(5)]; raw,feat=extract_case(frames,run/'subjects'/s,template,faces,uvs,anchors,detector)
        out.append({'subject':int(s),'raw':raw,'feature':feat.tolist(),'truth':refs[s]})
    return out

def main(root=Path('research-data')):
    data=Path(root); detector=FaceLandmarks(data/'rtmpose-wflw.onnx'); assets=data/'UVFaceFusion/assets'; template,faces=read_ply(assets/'canonical_mesh_flame.ply'); uvs=np.load(assets/'canonical_mesh_flame_uvs.npy'); anchors=reference_anchors(template,faces,uvs)
    ast=ast_cases(data,detector,template,faces,uvs,anchors); folds=json.loads((data/'ratio-comparison-exact/results.json').read_text())['folds']; scales=(0.01,0.1,1.,10.); cv={}
    for lam in scales:
        vals=[]
        for fold in folds:
            test={int(x) for x in fold}; train=[r for r in ast if r['subject'] not in test]; hold=[r for r in ast if r['subject'] in test]; model=ridge_fit(np.asarray([r['feature'] for r in train]),np.asarray([np.log(r['truth']/r['raw']) for r in train]),lam); pred=np.asarray([r['raw'] for r in hold])*np.exp(ridge_predict(model,np.asarray([r['feature'] for r in hold]))); vals.extend(abs(pred/np.asarray([r['truth'] for r in hold])-1))
        cv[str(lam)]=float(np.mean(vals)*100)
    chosen=min(scales,key=lambda l:cv[str(l)]); x=np.asarray([r['feature'] for r in ast]); y=np.asarray([np.log(r['truth']/r['raw']) for r in ast]); model=ridge_fit(x,y,chosen); ast_pred=np.asarray([r['raw'] for r in ast])*np.exp(ridge_predict(model,x)); ast_truth=np.asarray([r['truth'] for r in ast]); result={'cv_mape_percent':cv,'chosen_lambda':chosen,'cv_mean_mape_percent':float(cv[str(chosen)]),'ast_fit_mape_percent':float(np.mean(np.abs(ast_pred/ast_truth-1))*100),'external':{}}
    for dataset in ('multiface-fresh-v2','multiface-expansion'):
        rows=external_cases(data,dataset,detector,template,faces,uvs,anchors); pred=np.asarray([r['raw'] for r in rows])*np.exp(ridge_predict(model,np.asarray([r['feature'] for r in rows]))); truth=np.asarray([r['truth'] for r in rows]); result['external'][dataset]={'n':len(rows),'raw_mape_percent':float(np.mean(abs(np.asarray([r['raw'] for r in rows])/truth-1))*100),'learned_mape_percent':float(np.mean(abs(pred/truth-1))*100)}
    pan_rows=json.loads((data/'pan-shot-final/ratio-results.json').read_text())['subjects']; pan=[]
    # Pan Shot uses the same estimated-camera path as other external cases.
    rootp=data/'pan-shot-final'; manifest=json.loads((rootp/'input-manifest.json').read_text()); refs={str(r['subject']):float(r['truth_ratio']) for r in json.loads((rootp/'contour-results.json').read_text())['rows']}; run=data/'dense-benchmark/uvfacefusion/pan-shot-final-all'
    for row in manifest['rows']:
        s=str(row['subject']);
        if s not in refs: continue
        frames=[cv2.imread(str(rootp/'captures'/s/f'{i}.png')) for i in range(5)]; raw,feat=extract_case(frames,run/'subjects'/s,template,faces,uvs,anchors,detector); pan.append((raw,feat,refs[s]))
    pred=np.asarray([r[0] for r in pan])*np.exp(ridge_predict(model,np.asarray([r[1] for r in pan]))); truth=np.asarray([r[2] for r in pan]); result['external']['pan-shot-final']={'n':len(pan),'raw_mape_percent':float(np.mean(abs(np.asarray([r[0] for r in pan])/truth-1))*100),'learned_mape_percent':float(np.mean(abs(pred/truth-1))*100)}
    (data/'learned-multiview-correction.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))

if __name__=='__main__': main()
