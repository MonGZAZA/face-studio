"""W139 metadata-only inventory of staged RDF-232 fusion/support JSON fields."""
from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np

ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'
FILES={'w124Fusion':OUT/'agent2_w124_soft_ratio_anchor_fuse_output.json','w78Support':OUT/'agent2_w78_ratio_anchor_holdout_result.json'}
RESULT=OUT/'agent2_w139_fusion_input_signal_inventory_result.json'; PROGRESS=OUT/'agent2_w139_fusion_input_signal_inventory_progress.json'
MESH_WORDS=('mesh','vertices','faces','scan','target','ratio')
def describe(v):
 if isinstance(v,(list,tuple)):
  a=np.asarray(v)
  if a.dtype.kind in 'fiu' and a.size:
   finite=np.isfinite(a); x=a[finite];
   return {'type':'numericArray','shape':list(a.shape),'finiteValues':int(finite.sum()),'totalValues':int(a.size),'min':float(x.min()) if x.size else None,'median':float(np.median(x)) if x.size else None,'max':float(x.max()) if x.size else None}
  return {'type':'list','length':len(v),'elementType':type(v[0]).__name__ if v else None}
 if isinstance(v,dict): return {'type':'dict','keys':sorted(map(str,v.keys()))[:80],'keyCount':len(v)}
 if isinstance(v,(bool,int,float,str)) or v is None: return {'type':type(v).__name__,'value':v if isinstance(v,(bool,int,float)) or v is None else v[:160]}
 return {'type':type(v).__name__}
def main():
 start=time.time(); inventory={}
 for label,path in FILES.items():
  if not path.is_file(): raise FileNotFoundError(str(path))
  obj=json.loads(path.read_text()); rows=obj if isinstance(obj,list) else obj.get('perSubjectMetrics',[])
  if not rows: raise RuntimeError(f'{label} has no row collection')
  if label=='w78Support': rows=rows
  keys=sorted(set().union(*(set(r.keys()) for r in rows)))
  features={}; mesh_fields=[]
  for key in keys:
   values=[r[key] for r in rows if key in r]; low=key.lower()
   if any(word in low for word in MESH_WORDS): mesh_fields.append(key); continue
   features[key]={'presentRows':len(values),'rowExample':describe(values[0]) if values else None,'distinctTypeCount':len({type(v).__name__ for v in values})}
  inventory[label]={'rows':len(rows),'keys':keys,'nonMeshFields':features,'excludedMeshOrTargetFieldNames':mesh_fields}
  PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','filesProcessed':len(inventory)})+'\n')
 out={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w139_fusion_input_signal_inventory','status':'diagnostic_complete','gpu':'metadata-only on Colab Pro NVIDIA L4','runtimeSec':round(time.time()-start,3),'inventories':inventory,'claimBoundary':'schema inventory only. No scan/target reads, model fitting, feature selection, locked/external access, or production claim.'}
 RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n'); PROGRESS.write_text(json.dumps({'status':'COMPLETE','filesProcessed':len(inventory)})+'\n'); print(json.dumps(out,indent=2,allow_nan=False),flush=True)
if __name__=='__main__': main()
