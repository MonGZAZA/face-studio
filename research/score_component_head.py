"""Train separate normalized nose/eye correction heads instead of one ratio scalar."""
import json
from pathlib import Path
import cv2
import numpy as np
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors, measure
from score_learned_multiview_correction import extract_case, ast_cases
from score_mixed_domain_correction import weighted_ridge, pred


def fit(rows, lam=10.):
    x=np.asarray([r['feature'] for r in rows]); y=np.asarray([r['target'] for r in rows]); return weighted_ridge(x,y,np.ones(len(rows)),lam=lam)


def predict(model, rows):
    return pred(model,np.asarray([r['feature'] for r in rows]))


def component_rows(data, detector, template, faces, uvs, anchors):
    manifest=json.loads((data/'ast-face-five-photo-ratio-baseline.json').read_text()); refs={r['subject']:r['reference'] for r in manifest['rows']}; run=data/'dense-benchmark/uvfacefusion/all'; out=[]
    for r in manifest['rows']:
        subject=r['subject']; frames=[cv2.imread(str(data/'ratio-original-frames'/str(subject)/f'{i}.png')) for i in range(5)]; raw,feature=extract_case(frames,run/'subjects'/str(subject),template,faces,uvs,anchors,detector); mesh,_=read_ply(run/'subjects'/str(subject)/'result.ply'); _,points=measure(mesh,anchors); widths=np.array([np.linalg.norm(points[0]-points[1]),np.linalg.norm(points[2]-points[3])]); total=widths.sum(); truth=np.array([refs[subject]['noseWidthMm'],refs[subject]['innerEyeDistanceMm']]); truth/=truth.sum(); raw_norm=widths/total; out.append({'subject':subject,'raw':raw,'feature':feature,'target':np.log(truth/raw_norm),'truth_ratio':refs[subject]['ratio']})
    return out


def external_rows(data, dataset, refs, detector, template, faces, uvs, anchors):
    root=data/dataset; manifest=json.loads((root/'input-manifest.json').read_text()); run=data/'dense-benchmark/uvfacefusion'/f'{dataset}-all'; out=[]
    for item in manifest['rows']:
        s=str(item['subject']);
        if s not in refs: continue
        frames=[cv2.imread(str(root/'captures'/s/f'{i}.png')) for i in range(5)]; raw,feature=extract_case(frames,run/'subjects'/s,template,faces,uvs,anchors,detector); out.append({'subject':s,'raw':raw,'feature':feature,'truth_ratio':refs[s]})
    return out


def main(root=Path('research-data')):
    data=Path(root); detector=FaceLandmarks(data/'rtmpose-wflw.onnx'); assets=data/'UVFaceFusion/assets'; template,faces=read_ply(assets/'canonical_mesh_flame.ply'); uvs=np.load(assets/'canonical_mesh_flame_uvs.npy'); anchors=reference_anchors(template,faces,uvs); train=component_rows(data,detector,template,faces,uvs,anchors); folds=json.loads((data/'ratio-comparison-exact/results.json').read_text())['folds']; cv=[]
    for fold in folds:
        tr=[r for r in train if r['subject'] not in fold]; te=[r for r in train if r['subject'] in fold]; model=fit(tr); delta=pred(model,np.asarray([r['feature'] for r in te])); p=np.asarray([r['raw'] for r in te])*np.exp(delta[:,0]-delta[:,1]); cv.extend(abs(p/np.asarray([r['truth_ratio'] for r in te])-1))
    model=fit(train); cross=json.loads((data/'cross-dataset-ratios.json').read_text()); held={s:float(e['reference']['measurements'][2]) for s,e in cross['multiface_heldout_cameras'].items()}; exp={s:float(e['reference']['measurements'][2]) for s,e in cross['multiface_expansion_cameras'].items()}; panroot=data/'pan-shot-final'; refs={str(r['subject']):float(r['truth_ratio']) for r in json.loads((panroot/'contour-results.json').read_text())['rows']}; pan=external_rows(data,'pan-shot-final',refs,detector,template,faces,uvs,anchors); pan_delta=predict(model,pan); pan_pred=np.asarray([r['raw'] for r in pan])*np.exp(pan_delta[:,0]-pan_delta[:,1]); truth=np.asarray([r['truth_ratio'] for r in pan]); out={'ast_component_cv_mape_percent':float(np.mean(cv)*100),'pan_mape_percent':float(np.mean(abs(pan_pred/truth-1))*100),'pan_raw_mape_percent':float(np.mean(abs(np.asarray([r['raw'] for r in pan])/truth-1))*100),'pan_subjects':len(pan)}; (data/'component-head.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))


if __name__=='__main__': main()
