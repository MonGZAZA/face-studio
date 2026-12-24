"""Pixel-Face paper-inspired nose-centered symmetric mesh diagnostic on its public sample.

This is ARMSE-style, not an official benchmark reproduction: only one public
capture is available, and alignment uses the four independently checked
alar/inner-canthal scan points shared with the companion surface diagnostic.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import trimesh
from scipy.io import loadmat
from scipy.spatial import cKDTree
from dense_ply_io import read_ply
from score_cross_dataset_ratios import uv_assets
from score_dense_benchmark import vgg_reference
from score_realdenseface_shape_correction_surface import similarity_transform
from score_pixelface_surface_sample import anchor_points
from score_realdenseface_dense_surface_shape_cues import canonical_fs
from score_eye_width import frozen_hashes

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'research-data'; CAPTURE=DATA/'pixelface-public'; RUNS=DATA/'dense-benchmark'
OUT=CAPTURE/'armse-style-comparison.json'; SAMPLES=80_000; SEED=20261224

def sample_surface(vertices, faces, seed):
    tri=vertices[faces]
    areas=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    rng=np.random.default_rng(seed)
    idx=rng.choice(len(faces),SAMPLES,p=areas/areas.sum())
    uv=rng.random((SAMPLES,2)); flip=uv.sum(1)>1; uv[flip]=1-uv[flip]
    t=tri[idx]
    return t[:,0]+uv[:,:1]*(t[:,1]-t[:,0])+uv[:,1:]*(t[:,2]-t[:,0])

def rms_direction(points,vertices,faces,center,radius_iwd,iwd,k):
    triangles=vertices[faces]
    keep=np.linalg.norm(triangles.mean(axis=1)-center,axis=1)<=radius_iwd*iwd
    triangles=triangles[keep]
    if len(triangles)<k: raise ValueError('Too few target triangles in nose crop')
    tree=cKDTree(triangles.mean(axis=1)); nearest=tree.query(points,k=k,workers=-1)[1]
    d2=[]
    for start in range(0,len(points),3000):
        batch_tri=triangles[nearest[start:start+3000]].reshape(-1,3,3)
        batch_points=np.repeat(points[start:start+3000],k,axis=0)
        closest=trimesh.triangles.closest_point(batch_tri,batch_points)
        dist=np.linalg.norm(closest-batch_points,axis=1).reshape(-1,k).min(axis=1)
        d2.append(dist*dist)
    return float(np.sqrt(np.concatenate(d2).mean())/iwd)

def metrics(pred,gt,pred_vertices,pred_faces,gt_vertices,gt_faces,center,radius,iwd):
    pred=pred[np.linalg.norm(pred-center,axis=1)<=radius*iwd]
    gt=gt[np.linalg.norm(gt-center,axis=1)<=radius*iwd]
    if min(len(pred),len(gt))<100: raise ValueError(f'sparse crop {len(pred)} / {len(gt)}')
    p8=rms_direction(pred,gt_vertices,gt_faces,center,radius,iwd,16)
    p32=rms_direction(pred,gt_vertices,gt_faces,center,radius,iwd,32)
    g8=rms_direction(gt,pred_vertices,pred_faces,center,radius,iwd,16)
    g32=rms_direction(gt,pred_vertices,pred_faces,center,radius,iwd,32)
    p2g,g2p=p32,g32
    return {'predToScanRmsIwd':p2g,'scanToPredRmsIwd':g2p,
            'symmetricArmseStyleIwd':(p2g+g2p)/2,
            'largestK16ToK32ChangeIwd':max(abs(p32-p8),abs(g32-g8)),
            'predictionSamples':int(len(pred)),'scanSamples':int(len(gt))}

def mapped_tip(template,faces,anchors,fs_template):
    canonical_anchors=fs_template[[129,358,133,362]]
    target_anchors=anchor_points(template,anchors)
    rotation,scale,translation=similarity_transform(canonical_anchors,target_anchors)
    query=scale*fs_template[4]@rotation+translation
    surface=trimesh.Trimesh(vertices=template,faces=faces,process=False)
    closest,_,face_id=trimesh.proximity.closest_point_naive(surface,query[None,:])
    tri=template[faces[int(face_id[0])]]
    # Recover barycentric coordinates of the closest point for the deformed mesh.
    a,b,c=tri;v0=b-a;v1=c-a;v2=closest[0]-a
    d00=np.dot(v0,v0);d01=np.dot(v0,v1);d11=np.dot(v1,v1);d20=np.dot(v2,v0);d21=np.dot(v2,v1)
    den=max(d00*d11-d01*d01,1e-15);v=(d11*d20-d01*d21)/den;w=(d00*d21-d01*d20)/den
    return int(face_id[0]),np.asarray([1-v-w,v,w])

def main():
    expected=[p['sha256'] for p in json.loads((CAPTURE/'input-manifest.json').read_text())['rows'][0]['photos']]
    if len(expected)!=3: raise ValueError('Expected three frozen photo hashes')
    raw=loadmat(CAPTURE/'sample/mesh/fusion/gt.mat')['new_kpt_gt_obj'][0,0]
    scan=np.asarray(raw['v'],float); sf=np.asarray(raw['f'],int)-1
    kpts=scan[np.asarray(raw['kpt_ind'],int).ravel()-1]
    target=kpts[[82,83,55,58]]; iwd=float(np.linalg.norm(target[2]-target[3]))
    # Landmark 46 is the central anterior nose-tip point in the released 106-point overlay.
    tip=kpts[46]
    ratio_refs=json.loads((CAPTURE/'ratio-results.json').read_text(encoding='utf-8'))['references_native_units']
    if not (tip[2]>np.quantile(kpts[:,2],.9) and abs(tip[0])<.15):
        raise ValueError(f'Pixel-Face point 46 failed the nose-tip geometry sanity check: {tip}')
    gt=sample_surface(scan,sf,SEED)
    fs_template,fs_faces=canonical_fs()
    uv_template,uv_faces,_,uv_anchors,_,_=uv_assets(DATA)
    vgg_template,vgg_faces,vgg_anchors=vgg_reference(DATA,uv_anchors)
    face_studio=json.loads((CAPTURE/'facestudio-meshes.json').read_text(encoding='utf-8'))
    if face_studio['inputsSha256']!=expected: raise ValueError('Face Studio meshes do not match frozen Pixel-Face photos')
    methods={}
    for label,run,template,faces,anchors in (
      ('UVFaceFusion','uvfacefusion',uv_template,uv_faces,uv_anchors),
      ('VGGTFace','vggtface',vgg_template,vgg_faces,vgg_anchors)):
        run_root=RUNS/run/'pixelface-public-all'
        if frozen_hashes(run_root)[0]!=expected: raise ValueError(f'{label}: mismatched input hashes')
        mesh,topology=read_ply(run_root/'subjects/0/result.ply')
        if not np.array_equal(topology,faces): raise ValueError(f'{label}: topology mismatch')
        source_anchors=anchor_points(mesh,anchors)
        rotation,scale,translation=similarity_transform(source_anchors,target)
        aligned=scale*mesh@rotation+translation
        pred=sample_surface(aligned,faces,SEED+1)
        tip_face,tip_bary=mapped_tip(template,faces,anchors,fs_template)
        tip_pred=tip_bary@aligned[faces[tip_face]]
        crops={str(radius):metrics(pred,gt,aligned,faces,scan,sf,tip,radius,iwd) for radius in (.6,.8,1.0)}
        mesh_ratio=float(np.linalg.norm(source_anchors[0]-source_anchors[1])/np.linalg.norm(source_anchors[2]-source_anchors[3]))
        methods[label]={'meshRatio':mesh_ratio,
          'ratioApePercentVsReleasedNearAla':float(100*abs(mesh_ratio/ratio_refs['released near-alar and inner-eye points (indices 82,83,55,58)'][2]-1)),
          'ratioApePercentVsManualLateralAla':float(100*abs(mesh_ratio/ratio_refs['visually marked lateral ala and released eye points'][2]-1)),
          'predictedTipErrorIwd':float(np.linalg.norm(tip_pred-tip)/iwd),
          'cropRadiiIwd':crops}
    for item in face_studio['outputs']:
        label=item['name']; mesh=np.asarray(item['positionsCm'],dtype=np.float64).reshape(468,3)
        faces=np.asarray(item['triangles'],dtype=np.int64).reshape(-1,3)
        if not np.array_equal(faces,fs_faces): raise ValueError(f'{label}: Face Studio topology mismatch')
        source_anchors=mesh[[129,358,133,362]]
        rotation,scale,translation=similarity_transform(source_anchors,target)
        aligned=scale*mesh@rotation+translation
        pred=sample_surface(aligned,faces,SEED+2)
        tip_pred=aligned[4]
        crops={str(radius):metrics(pred,gt,aligned,faces,scan,sf,tip,radius,iwd) for radius in (.6,.8,1.0)}
        mesh_ratio=float(np.linalg.norm(source_anchors[0]-source_anchors[1])/np.linalg.norm(source_anchors[2]-source_anchors[3]))
        methods[label]={'meshRatio':mesh_ratio,
          'ratioApePercentVsReleasedNearAla':float(100*abs(mesh_ratio/ratio_refs['released near-alar and inner-eye points (indices 82,83,55,58)'][2]-1)),
          'ratioApePercentVsManualLateralAla':float(100*abs(mesh_ratio/ratio_refs['visually marked lateral ala and released eye points'][2]-1)),
          'predictedTipErrorIwd':float(np.linalg.norm(tip_pred-tip)/iwd),'cropRadiiIwd':crops}
    # Frozen RealDenseFace-trained mesh corrections are generated without
    # scan access and scored here under the exact same alignment and surface
    # protocol as the three-view Face Studio, UVFaceFusion and VGGTFace rows.
    transfer_path=CAPTURE/'realdenseface-corrector-transfer.json'
    if transfer_path.is_file():
        transfer=json.loads(transfer_path.read_text(encoding='utf-8'))
        if transfer.get('sameFrozenPhotoHashesAsBaseline')!=expected:
            raise ValueError('RealDenseFace-corrected meshes use different Pixel-Face photos')
        if transfer.get('scanUsedDuringInference') is not False:
            raise ValueError('Transfer record must affirm scan-excluded inference')
        for item in transfer['rows']:
            mesh=np.asarray(item['positionsCm'],dtype=np.float64).reshape(468,3)
            source_anchors=mesh[[129,358,133,362]]
            rotation,scale,translation=similarity_transform(source_anchors,target)
            aligned=scale*mesh@rotation+translation
            pred=sample_surface(aligned,fs_faces,SEED+3)
            tip_pred=aligned[4]
            crops={str(radius):metrics(pred,gt,aligned,fs_faces,scan,sf,tip,radius,iwd) for radius in (.6,.8,1.0)}
            mesh_ratio=float(np.linalg.norm(source_anchors[0]-source_anchors[1])/np.linalg.norm(source_anchors[2]-source_anchors[3]))
            label=f"{item['inputVariant']} + {item['name']}"
            methods[label]={'meshRatio':mesh_ratio,
              'ratioApePercentVsReleasedNearAla':float(100*abs(mesh_ratio/ratio_refs['released near-alar and inner-eye points (indices 82,83,55,58)'][2]-1)),
              'ratioApePercentVsManualLateralAla':float(100*abs(mesh_ratio/ratio_refs['visually marked lateral ala and released eye points'][2]-1)),
              'predictedTipErrorIwd':float(np.linalg.norm(tip_pred-tip)/iwd),'cropRadiiIwd':crops,
              'transferTrainingSubjects':int(transfer['training']['subjects']),
              'scanUsedDuringInference':False}
    surface_transfer_paths=[CAPTURE/'surface-aware-corrector-transfer.json',
                            CAPTURE/'surface-aware-three-view-trained-transfer.json',
                            CAPTURE/'surface-aware-three-view-nose-ring1-transfer.json']
    for surface_transfer_path in surface_transfer_paths:
      if surface_transfer_path.is_file():
        transfer=json.loads(surface_transfer_path.read_text(encoding='utf-8'))
        if transfer.get('sameFrozenPhotoHashesAsBaseline')!=expected:
            raise ValueError('Surface-aware corrected meshes use different Pixel-Face photos')
        if transfer.get('scanUsedDuringInference') is not False or transfer.get('views')!=3:
            raise ValueError('Unexpected surface-aware transfer inference record')
        for item in transfer['rows']:
            mesh=np.asarray(item['positionsCm'],dtype=np.float64).reshape(468,3)
            source_anchors=mesh[[129,358,133,362]]
            rotation,scale,translation=similarity_transform(source_anchors,target)
            aligned=scale*mesh@rotation+translation
            pred=sample_surface(aligned,fs_faces,SEED+4)
            crops={str(radius):metrics(pred,gt,aligned,fs_faces,scan,sf,tip,radius,iwd) for radius in (.6,.8,1.0)}
            mesh_ratio=float(np.linalg.norm(source_anchors[0]-source_anchors[1])/np.linalg.norm(source_anchors[2]-source_anchors[3]))
            label=f"{item['name']} ({transfer.get('modelName','surface-aware DINO')}; 3-view transfer)"
            methods[label]={'meshRatio':mesh_ratio,
              'ratioApePercentVsReleasedNearAla':float(100*abs(mesh_ratio/ratio_refs['released near-alar and inner-eye points (indices 82,83,55,58)'][2]-1)),
              'ratioApePercentVsManualLateralAla':float(100*abs(mesh_ratio/ratio_refs['visually marked lateral ala and released eye points'][2]-1)),
              'predictedTipErrorIwd':float(np.linalg.norm(aligned[4]-tip)/iwd),'cropRadiiIwd':crops,
              'checkpointSha256':transfer.get('checkpointSha256'),'scanUsedDuringInference':False,
              'inputAdaptations':transfer.get('inputAdaptations',[])}
    uv_corrector_paths=[CAPTURE/'uvfacefusion-three-view-0-1-2-corrector-transfer.json',
                        CAPTURE/'uvfacefusion-three-view-local-region-transfer.json']
    for uv_corrector_path in uv_corrector_paths:
      if uv_corrector_path.is_file():
        transfer=json.loads(uv_corrector_path.read_text(encoding='utf-8'))
        if transfer.get('sameFrozenPhotoHashesAsBaseline')!=expected:
            raise ValueError('UVFaceFusion-corrected meshes use different Pixel-Face photos')
        if transfer.get('scanUsedDuringInference') is not False or transfer.get('views')!=3:
            raise ValueError('Unexpected UVFaceFusion correction inference record')
        for item in transfer['rows']:
            mesh=np.asarray(item['positionsCm'],dtype=np.float64).reshape(468,3)
            source_anchors=mesh[[129,358,133,362]]
            rotation,scale,translation=similarity_transform(source_anchors,target)
            aligned=scale*mesh@rotation+translation
            pred=sample_surface(aligned,fs_faces,SEED+6)
            crops={str(radius):metrics(pred,gt,aligned,fs_faces,scan,sf,tip,radius,iwd) for radius in (.6,.8,1.0)}
            mesh_ratio=float(np.linalg.norm(source_anchors[0]-source_anchors[1])/np.linalg.norm(source_anchors[2]-source_anchors[3]))
            method=transfer.get('methodName','global three-view correction')
            label=f"UVFaceFusion {method}: {item['inputVariant']} + {item['name']}"
            methods[label]={'meshRatio':mesh_ratio,
              'ratioApePercentVsReleasedNearAla':float(100*abs(mesh_ratio/ratio_refs['released near-alar and inner-eye points (indices 82,83,55,58)'][2]-1)),
              'ratioApePercentVsManualLateralAla':float(100*abs(mesh_ratio/ratio_refs['visually marked lateral ala and released eye points'][2]-1)),
              'predictedTipErrorIwd':float(np.linalg.norm(aligned[4]-tip)/iwd),'cropRadiiIwd':crops,
              'checkpointSha256':transfer['training']['checkpointSha256'],'scanUsedDuringInference':False,
              'topologyScale':item['topologyScale'],'topologyQuality':item['topologyQuality'],
              'validViewFraction':item['validViewFraction']}
    shape_composition_path=CAPTURE/'3dwf-realdense-composition-transfer.json'
    if shape_composition_path.is_file():
        transfer=json.loads(shape_composition_path.read_text(encoding='utf-8'))
        if transfer.get('inputPhotoSha256')!=expected or transfer.get('scanUsedDuringInference') is not False:
            raise ValueError('3DWF/RealDense composition must use the frozen photos without scan access')
        for item in transfer['rows']:
            mesh=np.asarray(item['positionsCm'],dtype=np.float64).reshape(468,3)
            source_anchors=mesh[[129,358,133,362]]
            rotation,scale,translation=similarity_transform(source_anchors,target)
            aligned=scale*mesh@rotation+translation
            pred=sample_surface(aligned,fs_faces,SEED+5)
            crops={str(radius):metrics(pred,gt,aligned,fs_faces,scan,sf,tip,radius,iwd) for radius in (.6,.8,1.0)}
            mesh_ratio=float(np.linalg.norm(source_anchors[0]-source_anchors[1])/np.linalg.norm(source_anchors[2]-source_anchors[3]))
            methods[item['name']]={'meshRatio':mesh_ratio,
              'ratioApePercentVsReleasedNearAla':float(100*abs(mesh_ratio/ratio_refs['released near-alar and inner-eye points (indices 82,83,55,58)'][2]-1)),
              'ratioApePercentVsManualLateralAla':float(100*abs(mesh_ratio/ratio_refs['visually marked lateral ala and released eye points'][2]-1)),
              'predictedTipErrorIwd':float(np.linalg.norm(aligned[4]-tip)/iwd),'cropRadiiIwd':crops,
              'scanUsedDuringInference':False,'foldConfigurations':transfer['training']['threeDwfFoldConfigurations']}
    result={'dataset':'Pixel-Face public example, one subject, three synchronized real views and registered structured-light scan',
      'subjects':1,'inputViews':3,'alignment':'one global similarity transform from the two checked alar landmarks and two checked medial canthi; no ICP',
      'normalization':'ground-truth inner-canthal distance set to 1 IWD',
      'noseTipGroundTruth':'released scan landmark index 46, checked against frontal overlay and anterior central geometry',
      'ratioGroundTruths':{name:float(values[2]) for name,values in ratio_refs.items()},
      'crop':'retain sampled surface points within radius r of scan nose tip; r in {0.6,0.8,1.0} IWD',
      'distance':'two directional RMS point-to-triangle distances for 80000 area-weighted query samples per surface; nearest target faces are selected by centroid KD-tree search and exact triangle projection is used for the 32 nearest candidates',
      'inputPhotoSha256':expected,'limitations':['This is not an official Pixel-Face benchmark score: n=1, methods differ from paper baselines, and exact official landmark alignment is not reproduced.',
        'The four-point alignment includes both alae; nasal placement is partially conditioned by alignment.',
        'Area-weighted query sampling approximates surface integrals; nearest distances use point-to-triangle projection over 32 centroid-nearest faces, with no K16-to-K32 change in these crops.',
        'Face Studio outputs use its current FaceLandmarker and fuseShape code on three synchronized views; the generic and perspective-aware variants are research baselines, while the thin-profile variant reproduces the photo-source prior branch. This capture protocol is not an ordinary five-photo phone scan.',
        'Pixel-Face uses structured-light scanning; this single example does not establish performance on other scan technologies or ordinary phone captures.'],
      'methods':methods}
    OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
