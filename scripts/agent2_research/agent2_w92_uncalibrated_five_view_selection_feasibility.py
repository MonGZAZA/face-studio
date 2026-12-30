"""W92: external five-view angle-coverage feasibility on RealDenseFace validation.

Selection uses only each image's detected 2D landmarks or an image-content hash.
Camera calibration is joined only after selection for evaluation of circular
azimuth coverage. No target geometry is consumed by a selector.
"""
from __future__ import annotations
import hashlib,importlib,json,math,subprocess,sys,tarfile,time
from pathlib import Path
import cv2,numpy as np,torch
ROOT=Path('/content/workspace')
DATA=ROOT/'data/external_bench/realdenseface_ava256_validation'
PARTS=Path('/content/drive/MyDrive/face-studio-colab/data')
MODEL=PARTS/'agent2_face_landmarker.task'
OUT=ROOT/'artifacts/agent2_colab_explorer'
RESULT=OUT/'agent2_w92_uncalibrated_five_view_selection_feasibility_result.json'
PROGRESS=OUT/'agent2_w92_uncalibrated_five_view_selection_feasibility_progress.json'
SEEDS=tuple(20261292+i for i in range(10))
QUANTILES=np.linspace(.05,.95,5)

def require_l4():
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('W92 requires Colab Pro NVIDIA L4.')
 p=torch.cuda.get_device_properties(0);return {'gpuName':torch.cuda.get_device_name(0),'vramGiB':round(p.total_memory/1024**3,2)}
def load_mp():
 try:mp=importlib.import_module('mediapipe')
 except ModuleNotFoundError:
  subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-input','--retries','1','--timeout','30','mediapipe==1.5.0'],check=True,timeout=180)
  importlib.invalidate_caches();mp=importlib.import_module('mediapipe')
 if not hasattr(mp,'tasks') or not hasattr(mp.tasks.vision,'FaceLandmarker'):raise RuntimeError('MediaPipe Tasks FaceLandmarker API unavailable')
 return mp
def yaw_from_lm(lm,w,h):
 p=lm.copy();p[:,0]*=w;p[:,1]*=h;p[:,2]*=w
 span=max(abs(float(p[263,0]-p[33,0])),1e-5)
 return float(np.clip((float(p[1,0])-(p[33,0]+p[263,0])*.5)/span*105.,-75.,75.))
def yaw_quantile_pick(candidates):
 values=np.asarray([x['yaw'] for x in candidates],dtype=np.float64)
 targets=np.quantile(values,QUANTILES)
 chosen=[];used=set()
 for target in targets:
  i=min((i for i in range(len(candidates)) if i not in used),key=lambda i:(abs(candidates[i]['yaw']-float(target)),candidates[i]['imageHash']))
  used.add(i);chosen.append(i)
 return chosen
def random_picks(candidates):
 ordered=sorted(range(len(candidates)),key=lambda i:candidates[i]['imageHash'])
 for seed in SEEDS:
  rng=np.random.default_rng(seed)
  yield [ordered[int(i)] for i in rng.choice(len(ordered),size=5,replace=False)]
def max_circular_gap_degrees(angles):
 x=np.sort(np.mod(np.asarray(angles,dtype=np.float64),2*np.pi))
 if len(x)!=5:raise ValueError('coverage metric requires exactly five views')
 return float(np.max(np.diff(np.r_[x,x[0]+2*np.pi]))*180/np.pi)
def camera_azimuth(camera,head_center,root_pose):
 # Camera metadata and registered root pose are evaluation-only. FLAME local
 # face axes use +Y up and +Z forward; azimuth is measured in local XZ.
 R=np.asarray(camera['R'],dtype=np.float64);t=np.asarray(camera['t'],dtype=np.float64)
 center=-R.T@t
 root,_=cv2.Rodrigues(np.asarray(root_pose,dtype=np.float64).reshape(3,1))
 local=root.T@(center-head_center)
 return math.atan2(float(local[0]),float(local[2]))
def main():
 started=time.time();OUT.mkdir(parents=True,exist_ok=True)
 PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','stage':'preflight','registeredFrames':0,'framesProcessed':0})+'\n')
 gpu=require_l4()
 if not DATA.exists() or not (DATA/'metadata/cameras.json').exists() or not (DATA/'registrations').exists():raise FileNotFoundError('W91 staged validation cohort is not present in the Colab workspace')
 if not MODEL.is_file():raise FileNotFoundError(f'MediaPipe task model absent: {MODEL}')
 mp=load_mp(); cams=json.loads((DATA/'metadata/cameras.json').read_text())
 subjects=sorted(p.stem for p in (DATA/'registrations').glob('*.npz'))
 if len(subjects)!=13:raise RuntimeError(f'expected 13 validation subjects, found {len(subjects)}')
 detector=mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(
  base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),running_mode=mp.tasks.vision.RunningMode.IMAGE,
  num_faces=1,output_face_blendshapes=False,output_facial_transformation_matrixes=False))
 frame_records=[];subject_stats=[];expected_total=0;decoded_images=0;detected_images=0
 try:
  for si,sid in enumerate(subjects):
   npz=DATA/'registrations'/f'{sid}.npz'; z=np.load(npz,allow_pickle=False)
   frame_ids=[str(x) for x in z['frame_ids']]; frame_to_row={f:i for i,f in enumerate(frame_ids)}
   expected_total+=len(frame_ids)
   decoded_before=decoded_images;detected_before=detected_images
   if sid not in cams:raise RuntimeError(f'missing camera calibration inventory for {sid}')
   tar_path=DATA/'Images'/f'{sid}.tar'
   if not tar_path.is_file():raise FileNotFoundError(tar_path)
   by_frame={}
   with tarfile.open(tar_path,'r:') as tf:
    for member in tf:
     if not member.isfile() or not member.name.lower().endswith('.jpg'):continue
     parts=member.name.split('/')
     if len(parts)!=3 or parts[0]!='images':continue
     frame_id=parts[1];camera_id=Path(parts[2]).stem
     if frame_id not in frame_to_row or camera_id not in cams[sid]:continue
     f=tf.extractfile(member)
     if f is None:continue
     encoded=f.read()
     arr=np.frombuffer(encoded,dtype=np.uint8);bgr=cv2.imdecode(arr,cv2.IMREAD_COLOR)
     if bgr is None:continue
     decoded_images+=1
     rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);h,w=rgb.shape[:2]
     result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
     if not result.face_landmarks:continue
     lm=np.asarray([[v.x,v.y,v.z] for v in result.face_landmarks[0]],dtype=np.float32)[:468]
     if lm.shape!=(468,3) or not np.isfinite(lm).all():continue
     detected_images+=1
     rec={'cameraIdForAuditOnly':camera_id,'yaw':yaw_from_lm(lm,w,h),'imageHash':hashlib.sha256(encoded).hexdigest()}
     by_frame.setdefault(frame_id,[]).append(rec)
   valid_subject=0; frame_count=0
   for frame_id in frame_ids:
    frame_count+=1; candidates=by_frame.get(frame_id,[])
    if len(candidates)<5:continue
    row=frame_to_row[frame_id];head=np.asarray(z['vertices_world'][row],dtype=np.float64).mean(axis=0);root_pose=z['pose'][row,:3]
    qidx=yaw_quantile_pick(candidates)
    qids=[candidates[i]['cameraIdForAuditOnly'] for i in qidx]
    if len(set(qids))!=5:raise RuntimeError(f'{sid}/{frame_id}: yaw selector duplicated a view')
    # Camera metadata is not read until the image-only selection is frozen.
    qgap=max_circular_gap_degrees([camera_azimuth(cams[sid][cid],head,root_pose) for cid in qids])
    rgaps=[]
    for idxs in random_picks(candidates):
     ids=[candidates[i]['cameraIdForAuditOnly'] for i in idxs]
     if len(set(ids))!=5:raise RuntimeError(f'{sid}/{frame_id}: random control duplicated a view')
     rgaps.append(max_circular_gap_degrees([camera_azimuth(cams[sid][cid],head,root_pose) for cid in ids]))
    rmean=float(np.mean(rgaps));valid_subject+=1
    frame_records.append({'subject':sid,'frameId':frame_id,'detectedViews':len(candidates),
      'yawQuantileCameraIdsForAuditOnly':qids,'yawQuantileMaxAzimuthGapDeg':qgap,
      'randomMaxAzimuthGapsDeg':rgaps,'randomMeanMaxGapDeg':rmean,'yawMinusRandomMeanDeg':qgap-rmean})
   subject_stats.append({'subject':sid,'registeredFrames':frame_count,'framesWithAtLeastFiveDetectedViews':valid_subject,
      'validFrameRate':valid_subject/max(frame_count,1),'decodedRgbImages':decoded_images-decoded_before,
      'detectedRgbImages':detected_images-detected_before,'framesWithAtLeastOneDetectedView':len(by_frame)})
   PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','stage':'detect_and_score','subjectsProcessed':si+1,
     'subjectsExpected':13,'decodedImages':decoded_images,'detectedImages':detected_images,
     'registeredFrames':expected_total,'framesWithFiveDetections':len(frame_records)})+'\n')
   print(f'W92 subject {sid}: {valid_subject}/{frame_count} frames with >=5 detected views; decoded={decoded_images}; detections={detected_images}',flush=True)
 finally:detector.close()
 usable=len(frame_records);valid_rate=usable/max(expected_total,1);gate=valid_rate>=.90 and len(subject_stats)==13
 per_subject=[]
 for st in subject_stats:
  rr=[x for x in frame_records if x['subject']==st['subject']]
  per_subject.append({**st,'yawMeanMaxGapDeg':float(np.mean([x['yawQuantileMaxAzimuthGapDeg'] for x in rr])) if rr else None,
   'randomMeanMaxGapDeg':float(np.mean([x['randomMeanMaxGapDeg'] for x in rr])) if rr else None,
   'pairedYawMinusRandomMeanDeg':float(np.mean([x['yawMinusRandomMeanDeg'] for x in rr])) if rr else None})
 valid_subject_deltas=np.asarray([x['pairedYawMinusRandomMeanDeg'] for x in per_subject if x['pairedYawMinusRandomMeanDeg'] is not None],dtype=np.float64)
 comparison=None
 if gate and len(valid_subject_deltas)==13:
  rng=np.random.default_rng(20261292);boot=np.empty(10000,dtype=np.float64)
  for b in range(10000):boot[b]=valid_subject_deltas[rng.integers(0,len(valid_subject_deltas),size=len(valid_subject_deltas))].mean()
  comparison={'estimand':'yaw-quantile minus ten-draw random mean largest circular azimuth gap; negative favors yaw coverage','meanDeg':float(valid_subject_deltas.mean()),'ci95Deg':[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))],'subjects':13,'bootstrapResamples':10000}
 result={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w92_uncalibrated_five_view_selection_feasibility',
  'status':'coverage_audit_complete' if gate else 'coverage_gate_failed','gpu':gpu,'runtimeSec':round(time.time()-started,3),
  'dataset':'RealDenseFace-Ava256 validation','subjects':13,'registeredFrames':expected_total,'framesWithAtLeastFiveDetectedViews':usable,
  'validFrameRate':valid_rate,'gate90PercentPass':gate,'decodedRgbImages':decoded_images,'detectedRgbImages':detected_images,
  'selector':'five 2D-landmark yaw quantiles at [0.05,0.275,0.5,0.725,0.95], unique images, tie by SHA-256 of RGB bytes; no camera IDs or calibration used',
  'randomControl':{'draws':10,'seeds':list(SEEDS),'withoutReplacement':True},
  'evaluationOnly':'camera centers from extrinsics after selection; horizontal circular azimuth gap around registered frame head center; smaller is better',
  'pairedComparison':comparison,'perSubject':per_subject,'perFrame':frame_records,
  'claimBoundary':'Angle coverage only on a fixed synchronized multi-camera rig. No reconstruction accuracy or physical-scan claim. Calibration used only after selection for coverage evaluation.'}
 RESULT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':13,'registeredFrames':expected_total,
  'framesWithAtLeastFiveDetectedViews':usable,'validFrameRate':valid_rate,'gate90PercentPass':gate})+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='perFrame'},indent=2,allow_nan=False),flush=True)
if __name__=='__main__':main()
