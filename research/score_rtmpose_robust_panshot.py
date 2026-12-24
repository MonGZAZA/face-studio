"""Evaluate robust RTMPose triangulation on Pan Shot using estimated five-view cameras."""
import json
from pathlib import Path
import cv2
import numpy as np

from dense_ply_io import read_ply
from ratio_multiview_refinement import photo_correspondences
from ratio_rtmpose import FaceLandmarks
from ratio_uv_anchors import estimate_uv_cameras
from score_eye_width import face_bounds
from score_rtmpose_robust_multiview import detect_with_uncertainty, measure, robust_point, subset_ensemble, weighted_point


def main(root=Path('research-data'), capture_name='pan-shot-final'):
    data=Path(root); capture=data/capture_name
    manifest=json.loads((capture/'input-manifest.json').read_text())
    references=json.loads((capture/'reference-results.json').read_text())['subjects']
    assets=data/'UVFaceFusion/assets'
    template,faces=read_ply(assets/'canonical_mesh_flame.ply')
    uvs=np.load(assets/'canonical_mesh_flame_uvs.npy',allow_pickle=False)
    run=data/'dense-benchmark/uvfacefusion'/f'{capture_name}-all'
    detector=FaceLandmarks(data/'rtmpose-wflf.onnx') if (data/'rtmpose-wflf.onnx').exists() else FaceLandmarks(data/'rtmpose-wflw.onnx')
    rows=[]
    for item in manifest['rows']:
        subject=item['subject']; reference=references[str(subject)]
        if 'ratio' not in reference: continue
        frames=[cv2.imread(str(capture/'captures'/str(subject)/f'{i}.png')) for i in range(5)]
        sizes=[f.shape[1::-1] for f in frames]
        folder=run/'subjects'/str(subject); vertices,returned=read_ply(folder/'result.ply')
        if not np.array_equal(returned,faces): raise ValueError('unexpected topology')
        ids,pixels=photo_correspondences(folder,template,uvs,frames)
        cameras,_=estimate_uv_cameras(vertices[ids],pixels,sizes)
        bounds=face_bounds(folder,sizes)
        detected,sigmas=detect_with_uncertainty(detector,frames,bounds)
        direct=np.asarray([robust_point(cameras,detected[:,i],sizes) for i in range(4)])
        weighted=np.asarray([weighted_point(cameras,detected[:,i],sigmas[:,i]) for i in range(4)])
        # robust_point is the soft-L1 fit. Re-run DLT via loss-free initialization for direct comparison.
        from ratio_geometry import dlt
        baseline=np.asarray([dlt(cameras,detected[:,i]) for i in range(4)])
        truth=float(reference['ratio']); raw=measure(baseline); robust=measure(direct)
        weighted_ratio=measure(weighted); ensemble_ratio,_=subset_ensemble(cameras,detected,sizes)
        rows.append({'subject':subject,'truth':truth,'direct':raw,'robust':robust,'weighted':weighted_ratio,'ensemble':ensemble_ratio,
                     'direct_error_percent':abs(raw/truth-1)*100,'robust_error_percent':abs(robust/truth-1)*100})
    scalar=json.loads((data/'rtmpose-robust-multiview.json').read_text())['ast']['scalar']
    out={'dataset':capture_name,'ast_scalar':scalar,'rows':rows,
         'raw_direct_mape_percent':float(np.mean([r['direct_error_percent'] for r in rows])),
         'raw_robust_mape_percent':float(np.mean([r['robust_error_percent'] for r in rows])),
         'calibrated_direct_mape_percent':float(np.mean([abs(r['direct']*scalar/r['truth']-1)*100 for r in rows])),
         'calibrated_robust_mape_percent':float(np.mean([abs(r['robust']*scalar/r['truth']-1)*100 for r in rows])),
         'weighted_scalar':json.loads((data/'rtmpose-robust-multiview.json').read_text())['ast']['weighted_scalar'],
         'raw_weighted_mape_percent':float(np.mean([abs(r['weighted']/r['truth']-1)*100 for r in rows])),
         'calibrated_weighted_mape_percent':float(np.mean([abs(r['weighted']*json.loads((data/'rtmpose-robust-multiview.json').read_text())['ast']['weighted_scalar']/r['truth']-1)*100 for r in rows])),
         'ensemble_scalar':json.loads((data/'rtmpose-robust-multiview.json').read_text())['ast']['ensemble_scalar'],
         'raw_ensemble_mape_percent':float(np.mean([abs(r['ensemble']/r['truth']-1)*100 for r in rows])),
         'calibrated_ensemble_mape_percent':float(np.mean([abs(r['ensemble']*json.loads((data/'rtmpose-robust-multiview.json').read_text())['ast']['ensemble_scalar']/r['truth']-1)*100 for r in rows]))}
    (capture/'rtmpose-robust-results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
