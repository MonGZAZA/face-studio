from html import unescape
from hashlib import sha256
import json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'research-data/pixelface-public/facestudio-runner-dom.html'
match=re.search(r'<pre id="status">(.*?)</pre>',source.read_text(encoding='utf-8'),re.S)
if not match: raise SystemExit('Face Studio runner did not write a result payload')
result=json.loads(unescape(match.group(1)))
if len(result.get('inputsSha256',[]))!=3 or len(result.get('outputs',[]))!=3: raise SystemExit('Unexpected Face Studio runner output shape')
out=ROOT/'research-data/pixelface-public/facestudio-meshes.json'
result['provenance']={
    'faceLandmarkerTaskSha256':sha256((ROOT/'public/models/face_landmarker.task').read_bytes()).hexdigest(),
    'runnerHtmlSha256':sha256((ROOT/'research/pixelface-face-studio-runner.html').read_bytes()).hexdigest(),
    'fusionSourceSha256':sha256((ROOT/'src/reconstruct/fusion.ts').read_bytes()).hexdigest(),
    'canonicalMeshSourceSha256':sha256((ROOT/'src/data/canonicalFace.ts').read_bytes()).hexdigest(),
    'reconstructionSource':'src/reconstruct/fusion.ts; direct three-view fuseShape call; scan excluded from inference',
}
out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'output':str(out),'inputsSha256':result['inputsSha256'],'variants':[{'name':x['name'],'ratio':x['measurements']['alarWidthOverInnerCanthal'],'yawDeg':x['yawDeg'],'meanResidualCm':x['meanResidualCm']} for x in result['outputs']]},indent=2))
