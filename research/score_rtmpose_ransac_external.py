"""Evaluate three-view RANSAC landmark triangulation on real external cohorts."""
import json,itertools
from pathlib import Path
import cv2,numpy as np
from dense_ply_io import read_ply
from ratio_geometry import dlt,project
from ratio_multiview_refinement import photo_correspondences
from ratio_rtmpose import FaceLandmarks
from ratio_uv_anchors import estimate_uv_cameras
from score_eye_width import face_bounds
from score_rtmpose_robust_multiview import detect_with_uncertainty,measure

def ransac_point(P,obs,sizes):
    best=None
    for combo in itertools.combinations(range(len(P)),3):
        x=dlt(np.asarray(P)[list(combo)],np.asarray(obs)[list(combo)])
        err=np.linalg.norm(project(np.asarray(P),x[None])[:,0]-obs,axis=1)/np.array([min(s) for s in sizes])*512
        score=float(np.median(err))
        if best is None or score<best[0]: best=(score,x,err.tolist(),combo)
    return best[1],best[0],best[2],best[3]

def main(root=Path('research-data')):
    data=Path(root); detector=FaceLandmarks(data/'rtmpose-wflw.onnx'); scalar=json.loads((data/'rtmpose-robust-multiview.json').read_text())['ast']['scalar']; outputs={}
    for dataset in ('multiface-fresh-v2','multiface-expansion'):
        rootd=data/dataset; manifest=json.loads((rootd/'input-manifest.json').read_text()); marks=json.loads((rootd/'reference-marks.json').read_text()); truths={str(r['subject']):r['reference']['ratio'] for r in json.loads((rootd/'contour-holdout-results-canny.json').read_text())['results']}; run=data/'dense-benchmark/uvfacefusion'/f'{dataset}-all'; template,faces=read_ply(data/'UVFaceFusion/assets/canonical_mesh_flame.ply'); uvs=np.load(data/'UVFaceFusion/assets/canonical_mesh_flame_uvs.npy'); rows=[]
        for item in manifest['rows']:
            s=str(item['subject']);
            if s not in truths: continue
            frames=[cv2.imread(str(rootd/'captures'/s/f'{i}.png')) for i in range(5)]; sizes=[f.shape[1::-1] for f in frames]; folder=run/'subjects'/s; vertices,_=read_ply(folder/'result.ply'); ids,pix=photo_correspondences(folder,template,uvs,frames); P,_=estimate_uv_cameras(vertices[ids],pix,sizes); bounds=face_bounds(folder,sizes); obs,_=detect_with_uncertainty(detector,frames,bounds); points=[]; diagnostics=[]
            for i in range(4):
                x,score,err,combo=ransac_point(P,obs[:,i],sizes); points.append(x); diagnostics.append({'score':score,'errors':err,'views':combo})
            ratio=measure(np.asarray(points)); truth=float(truths[s]); rows.append({'subject':int(s),'ratio':ratio,'truth':truth,'raw_error_percent':abs(ratio/truth-1)*100,'calibrated_error_percent':abs(ratio*scalar/truth-1)*100,'diagnostics':diagnostics})
        outputs[dataset]={'n':len(rows),'raw_mape_percent':float(np.mean([r['raw_error_percent'] for r in rows])),'calibrated_mape_percent':float(np.mean([r['calibrated_error_percent'] for r in rows])),'rows':rows}
    (data/'rtmpose-ransac-external.json').write_text(json.dumps(outputs,indent=2)+'\n'); print(json.dumps(outputs,indent=2))

if __name__=='__main__': main()
