"""W105: L4-only metadata scout; never downloads datasets or weights."""
from __future__ import annotations
import csv,io,json,time,urllib.request,urllib.error
from pathlib import Path
import torch

REPOS={
 'hsrd100':('datasets','digitalrealitylab/HSRD-100'),
 'multi4d':('datasets','Ubisoft/ubisoft-laforge-multi4D'),
 'realdenseface':('datasets','LinzhouLi/RealDenseFace-Ava256'),
 'pixel3dmm':('models','SimonGiebenhain/Pixel3dmm'),
}
OUT=Path('/content/workspace/artifacts/agent2_colab_explorer/agent2_w105_public_face_dataset_scout_result.json')

def get(url):
 req=urllib.request.Request(url,headers={'User-Agent':'FaceStudio-Agent2-research/1.0'})
 with urllib.request.urlopen(req,timeout=60) as r:return json.loads(r.read())

def get_text(url):
 req=urllib.request.Request(url,headers={'User-Agent':'FaceStudio-Agent2-research/1.0'})
 with urllib.request.urlopen(req,timeout=60) as r:return r.read().decode('utf-8')

def main():
 started=time.monotonic()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('W105 requires Colab Pro NVIDIA L4')
 out={}
 for key,(kind,repo) in REPOS.items():
  base=f'https://huggingface.co/api/{kind}/{repo}'
  try:
   info=get(base)
   tree=get(base+'/tree/main?recursive=true&expand=true')
  except (urllib.error.HTTPError,urllib.error.URLError,TimeoutError) as e:
   code=getattr(e,'code',None)
   out[key]={'repo':repo,'accessStatus':'metadata_api_unavailable','httpStatus':code,
    'error':str(e),'downloadedBytes':0}
   print(f'W105 metadata unavailable for {repo}: {e}',flush=True)
   continue
  if not isinstance(tree,list):raise RuntimeError(f'Unexpected Hub tree response for {repo}')
  type_counts={}
  for row in tree:type_counts[row.get('type','<missing>')]=type_counts.get(row.get('type','<missing>'),0)+1
  files=[]
  for row in tree:
   if row.get('type') not in ('file','blob'):continue
   lfs=row.get('lfs') or {}; size=row.get('size',lfs.get('size'))
   files.append({'path':row.get('path'),'sizeBytes':int(size) if size is not None else None})
  out[key]={'repo':repo,'private':bool(info.get('private')),'gated':info.get('gated',False),
   'license':(info.get('cardData') or {}).get('license'),'fileCount':len(files),
   'treeEntryTypeCounts':type_counts,'treeSamples':[{'type':r.get('type'),'path':r.get('path'),'size':r.get('size')} for r in tree[:6]],
   'totalKnownBytes':sum(f['sizeBytes'] or 0 for f in files),'unknownSizeCount':sum(f['sizeBytes'] is None for f in files),
   'files':files}
  if key=='pixel3dmm':out[key]['weights']=[f for f in files if f['path'] and f['path'].endswith('.ckpt')]
  if key=='hsrd100':
   # Read only the small public manifest into memory; never stage dataset payloads.
   try:
    manifest=get_text('https://huggingface.co/datasets/digitalrealitylab/HSRD-100/raw/main/manifest/files.csv')
    parsed=list(csv.DictReader(io.StringIO(manifest)))
    out[key]['manifest']={'path':'manifest/files.csv','bytesRead':len(manifest.encode()),
     'columns':list(parsed[0]) if parsed else [],'rowCount':len(parsed),
     'sampleRows':parsed[:5]}
   except (urllib.error.HTTPError,urllib.error.URLError,TimeoutError) as e:
    out[key]['manifest']={'accessStatus':'unavailable','error':str(e)}
   for typ,needle in [('raw_scan','-Scan.zip'),('lod0','-Scan-LOD0.zip'),('lod1','-Scan-LOD1.zip'),('lod2','-Scan-LOD2.zip'),('photos','-Photos.zip'),('realitycapture','-RealityCapture.zip')]:
    group=[f for f in files if f['path'] and needle in f['path']]
    out[key].setdefault('artifactKinds',{})[typ]={'count':len(group),'totalBytes':sum(f['sizeBytes'] or 0 for f in group),
     'minBytes':min((f['sizeBytes'] for f in group if f['sizeBytes'] is not None),default=None),
     'maxBytes':max((f['sizeBytes'] for f in group if f['sizeBytes'] is not None),default=None)}
   out[key]['onePosePerPersonExample']=[f['path'] for f in files if f['path'] and ('-Scan-LOD2.zip' in f['path'] or '-Photos.zip' in f['path'])][:8]
 result={'status':'COMPLETE','experiment':'agent2_w105_public_face_dataset_scout','gpu':{'name':torch.cuda.get_device_name(0),'vramGiB':torch.cuda.get_device_properties(0).total_memory/1024**3},'downloadedBytes':0,'repos':out,'runtimeSec':round(time.monotonic()-started,2),
  'claimBoundary':'Hub metadata only; no datasets or model weights downloaded; no model accuracy claim.'}
 OUT.parent.mkdir(parents=True,exist_ok=True);tmp=OUT.with_suffix('.json.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');tmp.replace(OUT)
 print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
