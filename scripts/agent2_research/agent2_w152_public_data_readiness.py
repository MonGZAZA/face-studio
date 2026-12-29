"""W152: metadata-only Hub and Colab raw-image readiness audit."""
from __future__ import annotations

import json
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT=Path('/content/workspace')
OUT=ROOT/'artifacts/agent2_colab_explorer'
RESULT=OUT/'agent2_w152_public_data_readiness_result.json'
REPOS=(
    'SoroushMehraban/TopoRig_Dataset',
    'digitalrealitylab/HSRD-100',
    'LinzhouLi/RealDenseFace-Ava256',
    'Ubisoft/ubisoft-laforge-multi4D',
)
IMAGE_EXTS={'.jpg','.jpeg','.png','.webp','.bmp'}


def request_json(url):
    req=urllib.request.Request(url,headers={'User-Agent':'FaceStudio-Agent2-research-metadata-audit/1.0'})
    with urllib.request.urlopen(req,timeout=45) as res:
        return json.loads(res.read().decode('utf-8'))


def audit_repo(repo):
    url='https://huggingface.co/api/datasets/'+repo
    try:
        data=request_json(url)
    except urllib.error.HTTPError as e:
        return {'repo':repo,'metadataHttpStatus':int(e.code),'gated':None,'private':None}
    except Exception as e:
        return {'repo':repo,'metadataError':type(e).__name__,'gated':None,'private':None}
    gated=data.get('gated',False)
    row={'repo':repo,'private':bool(data.get('private',False)),'gated':gated,
         'license':(data.get('cardData') or {}).get('license'),
         'tags':data.get('tags',[]),'lastModified':data.get('lastModified'),
         'siblingCount':len(data.get('siblings',[]))}
    # Do not query a gated repository's tree or files.
    if gated not in (False,None,'false'):
        row['fileDetailsSkipped']='repo marked gated'
        return row
    siblings=data.get('siblings',[])
    sized=[int(s['size']) for s in siblings if isinstance(s.get('size'),(int,float))]
    row['fileSizesAvailableInApi']=bool(sized)
    if sized:
        row['sumListedBytes']=sum(sized)
        row['largestListedFiles']=sorted(
            [{'path':s.get('rfilename'),'bytes':int(s['size'])} for s in siblings if isinstance(s.get('size'),(int,float))],
            key=lambda x:x['bytes'],reverse=True)[:8]
    row['metadataFileNames']=[s.get('rfilename') for s in siblings
        if s.get('rfilename','').startswith('metadata/')][:40]
    return row


def inventory(root):
    path=ROOT/root
    result={'root':str(root),'exists':path.exists(),'looseImageFileCount':0,'looseImageBytes':0,
            'archiveCount':0,'archiveBytes':0,'archivedImageMemberCount':0,'archivedImageDeclaredBytes':0,
            'archiveScanErrors':0}
    if not path.exists(): return result
    for base,dirs,files in __import__('os').walk(path):
        # Ignore cache/build internals that cannot be source RGB inputs.
        dirs[:]=[d for d in dirs if d not in {'.git','node_modules','__pycache__','.cache'}]
        for name in files:
            p=Path(base)/name
            try:
                suffix=Path(name).suffix.lower()
                if suffix in IMAGE_EXTS:
                    result['looseImageFileCount']+=1
                    result['looseImageBytes']+=p.stat().st_size
                elif suffix in {'.tar','.tgz','.gz','.zip'}:
                    result['archiveCount']+=1
                    result['archiveBytes']+=p.stat().st_size
                    try:
                        if suffix=='.zip':
                            with zipfile.ZipFile(p) as archive:
                                for item in archive.infolist():
                                    if Path(item.filename).suffix.lower() in IMAGE_EXTS:
                                        result['archivedImageMemberCount']+=1
                                        result['archivedImageDeclaredBytes']+=int(item.file_size)
                        else:
                            with tarfile.open(p,'r:*') as archive:
                                for item in archive:
                                    if item.isfile() and Path(item.name).suffix.lower() in IMAGE_EXTS:
                                        result['archivedImageMemberCount']+=1
                                        result['archivedImageDeclaredBytes']+=int(item.size)
                    except Exception:
                        result['archiveScanErrors']+=1
            except OSError:
                pass
    return result


def main():
    started=time.time()
    import torch
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W152 metadata audit must use the active Colab Pro NVIDIA L4 worker')
    repos=[audit_repo(r) for r in REPOS]
    images=[inventory(p) for p in ('research-data','data','artifacts/agent2_colab_explorer')]
    result={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w152_public_data_readiness',
            'status':'audit_complete','gpu':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-started,3),
            'hubMetadataOnly':True,'datasetPayloadDownloaded':False,'modelWeightsDownloaded':False,
            'hubRepositories':repos,'workspaceImageInventory':images,
            'claimBoundary':'Public metadata and archive-directory inventory only; no archive member content extracted, no dataset or model content fetched, no accuracy experiment, no locked or external cohort opened.'}
    RESULT.parent.mkdir(parents=True,exist_ok=True)
    RESULT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


if __name__=='__main__': main()
