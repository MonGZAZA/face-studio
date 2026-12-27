"""Stage RDF-11 TTA landmarks and read-only production fuseShape sources."""
from __future__ import annotations
import hashlib,json,shutil,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/"artifacts/agent2_colab_explorer"
BRIDGE=Path(r"G:\My Drive\face-studio-colab")
NAME="agent2_wave1_rdf11_fuseshape_payload.zip"
INPUT=ART/"agent2_wave1_flip_tta_rdf11_landmarks.npz"
SOURCES=("src/reconstruct/fusion.ts","src/reconstruct/align.ts","src/reconstruct/math.ts","src/reconstruct/mesh.ts","src/cameraModel.ts","src/core/landmarks.ts","src/data/canonicalFace.ts")

def sha(path:Path)->str:
 h=hashlib.sha256()
 with path.open("rb") as stream:
  for block in iter(lambda:stream.read(1<<20),b""):h.update(block)
 return h.hexdigest()

def main()->None:
 if not INPUT.is_file():raise FileNotFoundError(INPUT)
 payload=ART/NAME
 with zipfile.ZipFile(payload,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
  archive.write(INPUT,"artifacts/agent2_colab_explorer/agent2_wave1_flip_tta_rdf11_landmarks.npz")
  for rel in SOURCES:archive.write(ROOT/rel,rel)
 drive=BRIDGE/"data"/NAME;shutil.copy2(payload,drive)
 if sha(payload)!=sha(drive):raise IOError("RDF-11 fuseShape payload hash mismatch")
 item={"name":NAME,"bytes":payload.stat().st_size,"sha256":sha(payload),"localPath":str(payload),"drivePath":str(drive)}
 local=ART/"agent2_wave1_rdf11_fuseshape_payload_manifest.json"
 local.write_text(json.dumps({"experiment":"agent2_w1_tta_fuseshape_rdf11","packages":[item]},indent=2)+"\n",encoding="utf-8")
 remote=BRIDGE/"data"/local.name;shutil.copy2(local,remote)
 if sha(local)!=sha(remote):raise IOError("RDF-11 fuseShape manifest hash mismatch")
 print(json.dumps(item,indent=2))

if __name__=="__main__":main()
