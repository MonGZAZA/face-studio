"""Compare direct and robust RTMPose four-point triangulation on held-out Multiface."""
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares

from dense_ply_io import read_ply
from ratio_geometry import dlt, project
from ratio_geometry import renderer_cameras
from ratio_rtmpose import FaceLandmarks
from score_eye_width import face_bounds


def measure(points):
    return float(np.linalg.norm(points[0]-points[1]) / np.linalg.norm(points[2]-points[3]))


def robust_point(projections, observations, sizes):
    valid = np.isfinite(observations).all(axis=1)
    p = np.asarray(projections)[valid]; q = np.asarray(observations)[valid]
    initial = dlt(p, q)
    scale = np.array([min(s) for s in np.asarray(sizes)[valid]], dtype=float)
    def residual(x):
        projected = project(p, x[None])[..., 0, :][..., :2]
        return ((projected - q) / scale[:, None] * 512).ravel()
    fit = least_squares(residual, initial, loss='soft_l1', f_scale=2., max_nfev=200)
    return fit.x if fit.success and np.isfinite(fit.x).all() else initial


def weighted_point(projections, observations, sigma):
    valid=np.isfinite(observations).all(axis=1) & np.isfinite(sigma)
    p=np.asarray(projections)[valid]; q=np.asarray(observations)[valid]; s=np.asarray(sigma)[valid]
    initial=dlt(p,q)
    def residual(x):
        projected=project(p,x[None])[...,0,:]
        return ((projected-q)/np.maximum(s[:,None],1e-3)).ravel()
    fit=least_squares(residual,initial,loss='soft_l1',f_scale=2.,max_nfev=200)
    return fit.x if fit.success and np.isfinite(fit.x).all() else initial


def detect_with_uncertainty(detector, frames, bounds):
    points=[]; sigmas=[]
    for frame,box in zip(frames,bounds):
        x,y,origin,scale=detector.distributions(frame,np.asarray(box))
        row=[]; spread=[]
        for keypoint in (55,59,64,68):
            logits=np.stack((x[keypoint],y[keypoint]))
            peak=logits.argmax(axis=1); weights=np.exp(logits-logits.max(axis=1,keepdims=True))
            grid=np.arange(logits.shape[1]); sd=np.sqrt(np.sum(weights*(grid-peak[:,None])**2,axis=1)/np.sum(weights,axis=1))
            row.append(peak/scale+origin); spread.append(float(np.clip(sd.mean(),4,20)/scale))
        points.append(row); sigmas.append(spread)
    return np.asarray(points),np.asarray(sigmas)


def subset_ensemble(projections, observations, sizes):
    values=[]
    for omitted in range(len(projections)):
        keep=np.arange(len(projections)) != omitted
        points=np.asarray([robust_point(np.asarray(projections)[keep], observations[keep,i], np.asarray(sizes)[keep]) for i in range(4)])
        values.append(measure(points))
    return float(np.median(values)), np.asarray(values)


def score(data, dataset):
    root=data/dataset; manifest=json.loads((root/'input-manifest.json').read_text())
    marks=json.loads((root/'reference-marks.json').read_text())
    detector=FaceLandmarks(data/'rtmpose-wflw.onnx')
    rows=[]
    for item in manifest['rows']:
        subject=item['subject']; frames=[cv2.imread(str(root/'captures'/str(subject)/f'{i}.png')) for i in range(5)]
        sizes=[f.shape[1::-1] for f in frames]
        bounds=face_bounds(data/'dense-benchmark/uvfacefusion'/f'{dataset}-all/subjects'/str(subject), sizes)
        detected,sigmas=detect_with_uncertainty(detector,frames,bounds)
        projections=np.asarray([np.asarray(p['intrinsics'])@np.asarray(p['extrinsics']) for p in item['photos']])
        direct=np.asarray([dlt(projections, detected[:,i]) for i in range(4)])
        robust=np.asarray([robust_point(projections, detected[:,i], sizes) for i in range(4)])
        weighted=np.asarray([weighted_point(projections, detected[:,i], sigmas[:,i]) for i in range(4)])
        ensemble,ensemble_views=subset_ensemble(projections,detected,sizes)
        ref=[]
        for camera in item['annotation_photos']:
            mark=marks[item['identity']][camera['camera']]
            ref.append(mark)
        # Reference marks are already triangulated by the frozen evaluator.
        ref_points=[]
        for i in range(4):
            obs=[]; ps=[]
            for camera,mark in zip(item['annotation_photos'],ref):
                if mark.get('visible',[True]*4)[i] is False: continue
                obs.append(mark['pixels'][i]); ps.append(np.asarray(camera['intrinsics'])@np.asarray(camera['extrinsics']))
            ref_points.append(dlt(np.asarray(ps),np.asarray(obs)))
        truth=measure(np.asarray(ref_points)); rows.append({'subject':subject,'truth':truth,
            'direct':measure(direct),'robust':measure(robust),'weighted':measure(weighted),
            'direct_error_percent':abs(measure(direct)/truth-1)*100,
            'robust_error_percent':abs(measure(robust)/truth-1)*100,
            'weighted_error_percent':abs(measure(weighted)/truth-1)*100,
            'ensemble':ensemble,'ensemble_view_ratios':ensemble_views.tolist(),
            'ensemble_error_percent':abs(ensemble/truth-1)*100})
    return rows


def score_ast(data):
    baseline=json.loads((data/'ast-face-five-photo-ratio-baseline.json').read_text())
    labels={str(r['subject']):float(r['reference']['ratio']) for r in baseline['rows']}
    detector=FaceLandmarks(data/'rtmpose-wflw.onnx'); run=data/'dense-benchmark/uvfacefusion/all'
    intrinsics=np.array([[772.548,0,320],[0,772.548,320],[0,0,1.]],float)
    rows=[]
    for item in baseline['rows']:
        subject=item['subject']; frames=[cv2.imread(str(data/'ratio-original-frames'/str(subject)/f'{i}.png')) for i in range(5)]
        sizes=[f.shape[1::-1] for f in frames]
        bounds=face_bounds(run/'subjects'/str(subject), sizes)
        detected,sigmas=detect_with_uncertainty(detector,frames,bounds)
        cameras=renderer_cameras(item['views'],35.)
        projections=np.asarray([intrinsics@e for e in cameras])
        direct=np.asarray([dlt(projections,detected[:,i]) for i in range(4)])
        robust=np.asarray([robust_point(projections,detected[:,i],sizes) for i in range(4)])
        weighted=np.asarray([weighted_point(projections,detected[:,i],sigmas[:,i]) for i in range(4)])
        ensemble,ensemble_views=subset_ensemble(projections,detected,sizes)
        rows.append({'subject':subject,'truth':labels[str(subject)],'direct':measure(direct),'robust':measure(robust),
                     'weighted':measure(weighted),'ensemble':ensemble,'ensemble_view_ratios':ensemble_views.tolist()})
        if len(rows)%20==0: print('AST',len(rows),flush=True)
    return rows


def main(root=Path('research-data')):
    data=Path(root); ast_rows=score_ast(data); cohorts={d:score(data,d) for d in ('multiface-fresh-v2','multiface-expansion')}
    for name,rows in cohorts.items():
        print(name,'direct',np.mean([r['direct_error_percent'] for r in rows]),'robust',np.mean([r['robust_error_percent'] for r in rows]))
    # Leave-one-cohort-out scalar, matching the prior SPIGA protocol.
    calibration={}
    for target, train in (('multiface-fresh-v2','multiface-expansion'),('multiface-expansion','multiface-fresh-v2')):
        train_rows=cohorts[train]; target_rows=cohorts[target]
        scalar=float(np.exp(np.median([np.log(r['truth']/r['robust']) for r in train_rows])))
        robust_mape=float(np.mean([abs(r['robust']*scalar/r['truth']-1)*100 for r in target_rows]))
        direct_mape=float(np.mean([abs(r['direct']*scalar/r['truth']-1)*100 for r in target_rows]))
        calibration[target]={'train_cohort':train,'scalar':scalar,'robust_mape_percent':robust_mape,
                             'direct_mape_percent':direct_mape}
        print('calibrated',target,'scalar',scalar,'robust MAPE',robust_mape,'direct MAPE',direct_mape)
    combined=[r for rows in cohorts.values() for r in rows]
    calibration['combined_robust_mape_percent']=float(np.mean([abs(r['robust']*np.exp(np.median([np.log(x['truth']/x['robust']) for x in cohorts['multiface-expansion']]))/r['truth']-1)*100 for r in cohorts['multiface-fresh-v2']])*.5 +
        np.mean([abs(r['robust']*np.exp(np.median([np.log(x['truth']/x['robust']) for x in cohorts['multiface-fresh-v2']]))/r['truth']-1)*100 for r in cohorts['multiface-expansion']])*.5)
    ast_scalar=float(np.exp(np.median([np.log(r['truth']/r['robust']) for r in ast_rows])))
    ast_weighted_scalar=float(np.exp(np.median([np.log(r['truth']/r['weighted']) for r in ast_rows])))
    ast_ensemble_scalar=float(np.exp(np.median([np.log(r['truth']/r['ensemble']) for r in ast_rows])))
    ast_cv=float(np.mean([abs(r['robust']*ast_scalar/r['truth']-1)*100 for r in ast_rows]))
    ast_external={name:float(np.mean([abs(r['robust']*ast_scalar/r['truth']-1)*100 for r in rows]))
                  for name,rows in cohorts.items()}
    ast_external['combined']=float(np.mean([abs(r['robust']*ast_scalar/r['truth']-1)*100
                                            for rows in cohorts.values() for r in rows]))
    weighted_external={name:float(np.mean([abs(r['weighted']*ast_weighted_scalar/r['truth']-1)*100 for r in rows]))
                       for name,rows in cohorts.items()}
    weighted_external['combined']=float(np.mean([abs(r['weighted']*ast_weighted_scalar/r['truth']-1)*100
                                                 for rows in cohorts.values() for r in rows]))
    ensemble_external={name:float(np.mean([abs(r['ensemble']*ast_ensemble_scalar/r['truth']-1)*100 for r in rows]))
                      for name,rows in cohorts.items()}
    ensemble_external['combined']=float(np.mean([abs(r['ensemble']*ast_ensemble_scalar/r['truth']-1)*100
                                                 for rows in cohorts.values() for r in rows]))
    out={'method':'RTMPose WFLW direct, soft-L1 robust, and uncertainty-weighted five-view triangulation',
         'ast_rows':ast_rows,
         'ast':{'n':len(ast_rows),'raw_direct_mape_percent':float(np.mean([abs(r['direct']/r['truth']-1)*100 for r in ast_rows])),
                'raw_robust_mape_percent':float(np.mean([abs(r['robust']/r['truth']-1)*100 for r in ast_rows])),
                'raw_weighted_mape_percent':float(np.mean([abs(r['weighted']/r['truth']-1)*100 for r in ast_rows])),
                'raw_ensemble_mape_percent':float(np.mean([abs(r['ensemble']/r['truth']-1)*100 for r in ast_rows])),
                'scalar':ast_scalar,'robust_mape_percent':ast_cv,'weighted_scalar':ast_weighted_scalar,'ensemble_scalar':ast_ensemble_scalar,
                'weighted_mape_percent':float(np.mean([abs(r['weighted']*ast_weighted_scalar/r['truth']-1)*100 for r in ast_rows])),
                'ensemble_mape_percent':float(np.mean([abs(r['ensemble']*ast_ensemble_scalar/r['truth']-1)*100 for r in ast_rows])),
                'external_mape_with_ast_scalar_percent':ast_external,
                'weighted_external_mape_with_ast_scalar_percent':weighted_external,
                'ensemble_external_mape_with_ast_scalar_percent':ensemble_external},
         'cohorts':cohorts,'leave_one_cohort_out':calibration}
    (data/'rtmpose-robust-multiview.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__': main()
