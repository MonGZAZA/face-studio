"""Replay correction on RDF-232 five views and gate scoring on cached B0 parity."""
import json,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path('/content/workspace');OUT=ROOT/'artifacts/agent2_colab_explorer';sys.path[:0]=[str(ROOT/'research'),str(ROOT/'scripts/agent2_colab')]
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24
def main():
 t=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('requires L4')
 info=wave17.load_cohorts();c=info['rdf232'];d=np.load(ROOT/'research-data/cgf-geometric-cache.npz',allow_pickle=False);ids=d['tr_b_subject'].astype(int)
 if list(c['identity'])!=[f'rdf232_{s:03d}' for s in ids]:raise RuntimeError('identity order mismatch')
 rows=[];chunks=[];offset=0
 for i,sid in enumerate(c['identity']):
  view=np.asarray(c['raw'][i],dtype='<f4');block=view.tobytes();chunks.append(block)
  rows.append({'cohort':'3dwf','subject':str(sid),'policy':'fixed5','offsetBytes':offset,'nViews':5,'landmarkCount':view.shape[1],'sizes':np.asarray(c['sizes'][i],int).tolist()});offset+=len(block)
 meta=OUT/'agent2_wave56_views.json';payload=OUT/'agent2_wave56_views.f32';meta.write_text(json.dumps(rows));payload.write_bytes(b''.join(chunks))
 pairs,timing=wave24.run_fusion(payload,meta,rows);ref=d['tr_b_m_full'].astype(np.float32);diff=np.abs(pairs[:,0]-ref);maxdiff=float(diff.max()); per=np.max(diff,axis=(1,2))
 result={'experiment':'agent2_wave56_common_view_replay','subjects':len(ids),'protocol':'replay default five-view fusion and Wave24 correction using cached RDF232 raw_l4 landmarks; check perspective-off B0 parity with geometric-cache fold inputs before any paired accuracy claim','baselineParity':{'maxAbs':maxdiff,'meanAbs':float(diff.mean()),'subjectsOver1e-4':int((per>1e-4).sum()),'threshold':1e-4},'timing':timing,'gpuName':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-t,3)}
 if maxdiff>1e-4:
  result['status']='PARITY_FAILED_NO_ACCURACY_COMPARISON';result['scopeCaveat']='The replay and fold cache have different B0 meshes; no common-input paired accuracy conclusion is made.'
 else:
  z=np.load(OUT/'agent2_wave55_v112_folds/agent2_wave55_guarded_oof.npz',allow_pickle=False)
  if not np.array_equal(z['subjects'].astype(int),ids):raise RuntimeError('OOF identity mismatch')
  rows=[dict(r,cohort='rdf232') for r in rows];info['rdf232']['b0']=ref
  guarded,top=wave24.guard(pairs,rows,info)
  if any(top['rdf232']['retainedFlips'].values()):raise RuntimeError('guard retained flips')
  oof=np.asarray(z['prediction']);oofpairs=np.stack((ref,oof),axis=1);ov=wave24.metrics_for('rdf232',rows,oofpairs,info);cv=wave24.metrics_for('rdf232',rows,guarded,info);metrics={}
  for j,name in enumerate(('whole','nose','exactScanMm','refRatioApe','baryRefApe','tgtRatio')):
   metrics[name]=wave24.paired([cv[i]['candidate'][name] for i in range(len(ids))],[ov[i]['candidate'][name] for i in range(len(ids))],205600+j)
  result.update({'status':'COMPARISON_COMPLETE','correctionMinusOofV112':metrics,'correctionTopology':top['rdf232'],'scopeCaveat':'Fold reruns are not deployed full-data binary; original five still photos, not real phone sweep. 10000 paired subject bootstrap.'})
 result['runtimeSec']=round(time.time()-t,3);(OUT/'agent2_wave56_common_view_replay_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
