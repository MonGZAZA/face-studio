"""W91: stage the 13-subject RealDenseFace-Ava256 validation slice.

Only the public, ungated CC BY-NC validation cohort is downloaded. Files are
kept under data/external_bench and SHA-256 checked against the publisher's
checksums.sha256. No train-subject imagery is fetched.
"""
from __future__ import annotations
import hashlib,json,urllib.request
from pathlib import Path
import torch
ROOT=Path('/content/workspace')
REL=Path('data/external_bench/realdenseface_ava256_validation')
OUT=ROOT/REL
ART=ROOT/'artifacts/agent2_colab_explorer'
RESULT=ART/'agent2_w91_realdenseface_validation_ingest_result.json'
PROGRESS=ART/'agent2_w91_realdenseface_validation_ingest_progress.json'
REPO='LinzhouLi/RealDenseFace-Ava256'
BASE=f'https://huggingface.co/datasets/{REPO}/resolve/main/'
EXPECTED={
'20230303--1634--ZKN852','20230703--0826--ZWG600','20230915--1145--ZEM686',
'20230607--1652--ZUE409','20230421--1716--ZWR419','20230320--0810--ZJN985',
'20230324--1118--ZZS850','20220310--1128--ZSC414','20220216--1324--ZSE894',
'20220831--1047--ZUS575','20230512--1009--ZEL435','20230718--1434--YYA788',
'20230323--1348--ZQK191'}

def get_json(url):
 req=urllib.request.Request(url,headers={'User-Agent':'FaceStudio-research-audit/1.0'})
 with urllib.request.urlopen(req,timeout=60) as r:return json.loads(r.read())
def sha256(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  while b:=f.read(8*1024*1024):h.update(b)
 return h.hexdigest()
def download(rel):
 dst=OUT/rel; dst.parent.mkdir(parents=True,exist_ok=True)
 if dst.exists():return dst
 tmp=dst.with_suffix(dst.suffix+'.partial')
 req=urllib.request.Request(BASE+rel,headers={'User-Agent':'FaceStudio-research-audit/1.0'})
 with urllib.request.urlopen(req,timeout=120) as r,tmp.open('wb') as f:
  while True:
   b=r.read(8*1024*1024)
   if not b:break
   f.write(b)
 tmp.replace(dst); return dst
def main():
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('W91 requires Colab Pro NVIDIA L4.')
 ART.mkdir(parents=True,exist_ok=True); PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','stage':'verify public split and download validation only'}))
 info=get_json('https://huggingface.co/api/datasets/'+REPO)
 if info.get('private') or info.get('gated') not in (False,None):raise RuntimeError('dataset is no longer public and ungated')
 if info.get('cardData',{}).get('license')!='cc-by-nc-4.0':raise RuntimeError('unexpected dataset license')
 stat=get_json('https://datasets-server.huggingface.co/statistics?dataset='+REPO+'&config=observations&split=validation')
 subject_col=next(x for x in stat['statistics'] if x['column_name']=='subject_id')
 subjects=set(subject_col['column_statistics']['frequencies'])
 if subjects!=EXPECTED:raise RuntimeError(f'validation subject inventory changed: {sorted(subjects)}')
 integrity=download('checksums.sha256')
 checks={}
 for line in integrity.read_text().splitlines():
  parts=line.strip().split(None,1)
  if len(parts)==2:checks[parts[1].lstrip('*')]=parts[0]
 files=[]
 rels=['LICENSE','THIRD_PARTY_NOTICES.md','schema.json','metadata/cameras.json','metadata/frames.parquet','metadata/images.parquet','splits/validation_subjects.txt','checksums.sha256']
 for sid in sorted(subjects):rels.extend([f'Images/{sid}.tar',f'registrations/{sid}.npz',f'metadata/subjects/{sid}.parquet'])
 for i,rel in enumerate(rels,1):
  dst=download(rel); actual=sha256(dst); expected=checks.get(rel)
  if expected is None and rel!='checksums.sha256':raise RuntimeError(f'no publisher checksum for {rel}')
  if expected is not None and actual!=expected:raise RuntimeError(f'SHA-256 mismatch for {rel}: expected {expected}, got {actual}')
  files.append({'path':str(REL/rel),'bytes':dst.stat().st_size,'sha256':actual})
  if i%5==0 or i==len(rels):
   PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','stage':'download_and_sha256','filesVerified':i,'filesExpected':len(rels),'bytesVerified':sum(x['bytes'] for x in files)}))
 result={'experiment':'agent2_w91_realdenseface_validation_ingest','status':'complete','gpu':torch.cuda.get_device_name(0),'repo':REPO,'public':True,'gated':False,'license':'CC BY-NC 4.0','split':'validation','subjects':len(subjects),'observationRows':int(stat['num_examples']),'filesVerified':len(files),'bytesVerified':sum(x['bytes'] for x in files),'subjectsList':sorted(subjects),'files':files,'claimBoundary':'Staged validation-only RGB, per-frame registered FLAME vertex targets and metadata. No training split downloaded. Registered target is a fitted FLAME surface, not a physical scan; separate FLAME topology/model license may be needed for triangle-surface metrics.'}
 RESULT.write_text(json.dumps(result,indent=2)+'\n'); PROGRESS.write_text(json.dumps({'status':'COMPLETE','filesVerified':len(files),'subjects':len(subjects),'bytesVerified':result['bytesVerified']})+'\n');print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2),flush=True)
if __name__=='__main__':main()
