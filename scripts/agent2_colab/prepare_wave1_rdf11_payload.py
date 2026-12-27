"""Stage only the 11 locked RDF identities and five full-resolution images each."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/"research-data/realdenseface-av256-validation"
SCAN=ROOT/"artifacts/v9_campaign/rdf_5023_scan_cache.npz"
DATA_ROOT=ROOT/"data/external_bench/agent2_rdf11"
OUT=ROOT/"artifacts/agent2_colab_explorer"
BRIDGE=Path(r"G:\My Drive\face-studio-colab")
PAYLOAD="agent2_wave1_rdf11_tta_payload.zip"


def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1<<20),b""):h.update(block)
    return h.hexdigest()


def main()->None:
    source_manifest=json.loads((SOURCE/"input-manifest.json").read_text(encoding="utf-8"))
    with np.load(SCAN,allow_pickle=False) as cache:
        scan_ids=cache["va_sids"].astype(int).tolist()
    rows={int(row["subject"]):row for row in source_manifest["rows"]}
    if len(scan_ids)!=11 or not set(scan_ids).issubset(rows):
        raise ValueError("The locked scan subjects do not map to exactly 11 validation RGB rows")
    manifest={"dataset":"RDF-11","split":"locked evaluation only","evaluationOnly":True,
              "clinicalAnchorsAvailable":True,"registered5023VertexTopologyAvailable":True,
              "subjects":len(scan_ids),"viewCount":5,"rows":[]}
    image_paths=[]
    for sid in scan_ids:
        source_row=rows[sid]
        if len(source_row["photos"])!=5:raise ValueError(f"Expected five raw photos for RDF subject {sid}")
        views=[]
        for view_index,photo in enumerate(source_row["photos"]):
            filename=f"{view_index}.png"
            path=SOURCE/"captures"/str(sid)/filename
            if not path.is_file():raise FileNotFoundError(path)
            relative=f"rgb/subject_{sid:03d}/{filename}"
            image_paths.append((path,relative))
            views.append({"rgb":relative,"viewIndex":view_index})
        manifest["rows"].append({"identity":f"rdf11_{sid:03d}","subject":sid,"views":views})

    canonical=(ROOT/"src/data/canonicalFace.ts").read_text(encoding="utf-8")
    match=re.search(r"MIRROR_MAP = new Uint16Array\(\[(.*?)\]\);",canonical,re.S)
    if not match:raise ValueError("Canonical mirror map missing")
    mirror=[int(x) for x in re.findall(r"\d+",match.group(1))]
    if len(mirror)!=468 or any(mirror[mirror[i]]!=i for i in range(468)):
        raise ValueError("Canonical mirror map must be an involutive 468-point permutation")
    DATA_ROOT.mkdir(parents=True,exist_ok=True)
    manifest_path=DATA_ROOT/"input_manifest.json"
    manifest_path.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    mirror_path=DATA_ROOT/"mirror_map_468.json"
    mirror_path.write_text(json.dumps({"source":"src/data/canonicalFace.ts MIRROR_MAP","indices":mirror}),encoding="utf-8")
    payload=OUT/PAYLOAD
    with zipfile.ZipFile(payload,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
        archive.write(manifest_path,"data/external_bench/agent2_rdf11/input_manifest.json")
        archive.write(mirror_path,"data/external_bench/agent2_rdf11/mirror_map_468.json")
        archive.write(ROOT/"public/models/face_landmarker.task","public/models/face_landmarker.task")
        for source,dest in image_paths:
            archive.write(source,(Path("data/external_bench/agent2_rdf11")/dest).as_posix())
    remote=BRIDGE/"data"/PAYLOAD
    shutil.copy2(payload,remote)
    if sha256(payload)!=sha256(remote):raise IOError("RDF-11 payload hash mismatch after Drive copy")
    record={"name":PAYLOAD,"bytes":payload.stat().st_size,"sha256":sha256(payload),"localPath":str(payload),"drivePath":str(remote)}
    local_manifest=OUT/"agent2_wave1_rdf11_tta_payload_manifest.json"
    local_manifest.write_text(json.dumps({"dataset":"RDF-11","evaluationOnly":True,"subjects":11,"viewsPerSubject":5,"packages":[record]},indent=2)+"\n",encoding="utf-8")
    remote_manifest=BRIDGE/"data"/local_manifest.name
    shutil.copy2(local_manifest,remote_manifest)
    if sha256(local_manifest)!=sha256(remote_manifest):raise IOError("RDF-11 manifest hash mismatch after Drive copy")
    print(json.dumps(record,indent=2))


if __name__=="__main__":main()
