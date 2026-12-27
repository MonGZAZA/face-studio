"""Replay raw and flip-TTA landmarks through production fuseShape on Colab L4."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/content/workspace")
BRIDGE = Path("/content/drive/MyDrive/face-studio-colab")
ARTIFACTS = ROOT / "artifacts/agent2_colab_explorer"
NODE_HOOK = ("data:text/javascript,import{registerHooks}from'node:module';"
             "registerHooks({resolve(s,c,n){try{return n(s,c)}catch(e){"
             "if(e.code==='ERR_MODULE_NOT_FOUND'&&s.startsWith('.'))return n(s+'.ts',c);throw e}}})")
NODE_RUNNER = r"""
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
const root=process.argv[2], temp=process.argv[3];
const {fuseShape}=await import(pathToFileURL(path.join(root,'src/reconstruct/fusion.ts')).href);
const {CANONICAL_POSITIONS,CANONICAL_TRIANGLES}=await import(pathToFileURL(path.join(root,'src/data/canonicalFace.ts')).href);
const meta=JSON.parse(fs.readFileSync(path.join(temp,'meta.json'),'utf8'));
const count=meta.subjects*5*478*3;
const rb=fs.readFileSync(path.join(temp,'raw.f32')), tb=fs.readFileSync(path.join(temp,'tta.f32'));
if(rb.length!==count*4||tb.length!==count*4)throw new Error('Bad landmark buffer length');
const raw=new Float32Array(rb.buffer,rb.byteOffset,count), tta=new Float32Array(tb.buffer,tb.byteOffset,count);
const out=new Float32Array(meta.subjects*2*6*468*3);
function flips(mesh,ref){let total=0;for(let k=0;k<CANONICAL_TRIANGLES.length;k+=3){const a=CANONICAL_TRIANGLES[k],b=CANONICAL_TRIANGLES[k+1],c=CANONICAL_TRIANGLES[k+2];const cross=(v)=>{const ux=v[3*b]-v[3*a],uy=v[3*b+1]-v[3*a+1],uz=v[3*b+2]-v[3*a+2],wx=v[3*c]-v[3*a],wy=v[3*c+1]-v[3*a+1],wz=v[3*c+2]-v[3*a+2];return [uy*wz-uz*wy,uz*wx-ux*wz,ux*wy-uy*wx]};const x=cross(ref),y=cross(mesh);if(x[0]*y[0]+x[1]*y[1]+x[2]*y[2]<=0)total++}return total}
const rows=[];
for(let s=0;s<meta.subjects;s++){
 const views=(source)=>Array.from({length:5},(_,v)=>{const i=(s*5+v)*478*3;return {landmarks:source.subarray(i,i+478*3),width:meta.sizes[s][v][0],height:meta.sizes[s][v][1]}});
 for(let variant=0;variant<2;variant++){
  const source=variant?tta:raw, full=fuseShape(views(source),{perspective:false}).positions;
  out.set(full,((s*2+variant)*6)*468*3);
  for(let drop=0;drop<5;drop++){
   const subset=views(source).filter((_,i)=>i!==drop);
   const mesh=fuseShape(subset,{perspective:false}).positions;
   out.set(mesh,((s*2+variant)*6+drop+1)*468*3);
  }
  if(variant===0)rows.push({identity:meta.ids[s],rawCanonicalFlips:flips(full,CANONICAL_POSITIONS)});
  else{rows[s].ttaCanonicalFlips=flips(full,CANONICAL_POSITIONS);rows[s].ttaVsRawFlips=flips(full, new Float32Array(out.subarray((s*2)*6*468*3,(s*2+1)*6*468*3)))}
 }
 if((s+1)%20===0)console.log(`production fuseShape ${s+1}/${meta.subjects}`);
}
fs.writeFileSync(path.join(temp,'predictions.f32'),Buffer.from(out.buffer));
fs.writeFileSync(path.join(temp,'topology.json'),JSON.stringify({faces:CANONICAL_TRIANGLES.length/3,triangles:Array.from(CANONICAL_TRIANGLES),rows}));
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def require_l4() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("Production fusion replay requires the Colab NVIDIA L4 worker")
    prop = torch.cuda.get_device_properties(0)
    result = {"name":torch.cuda.get_device_name(0),"vramGiB":prop.total_memory/1024**3}
    if "L4" not in result["name"] or result["vramGiB"] < 20:
        raise RuntimeError(f"Expected NVIDIA L4, got {result}")
    return result


def unpack_verified(manifest_name: str, payload_name: str) -> None:
    manifest = json.loads((BRIDGE / "data" / manifest_name).read_text(encoding="utf-8"))
    item = next(row for row in manifest["packages"] if row["name"] == payload_name)
    path = BRIDGE / "data" / payload_name
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if path.is_file() and sha256(path) == item["sha256"]:
            break
        print(f"Waiting for Drive SHA-256 sync: {payload_name}", flush=True)
        time.sleep(5)
    else:
        raise RuntimeError(f"Drive SHA-256 mismatch for {payload_name}")
    with zipfile.ZipFile(path) as archive:
        archive.extractall(ROOT)
    print(f"Verified and unpacked {payload_name}", flush=True)


def main() -> int:
    gpu = require_l4()
    unpack_verified("agent2_3dwf_payload_manifest.json", "agent2_3dwf_payload.zip")
    mode = sys.argv[1] if len(sys.argv)>1 else "3dwf"
    if mode=="3dwf":
        payload_manifest="agent2_wave1_fuseshape_payload_manifest.json";payload_name="agent2_wave1_fuseshape_payload.zip"
        input_name="agent2_wave1_flip_tta_3dwf_landmarks.npz";prefix="agent2_wave1_flip_tta_3dwf"
    elif mode=="rdf11":
        payload_manifest="agent2_wave1_rdf11_fuseshape_payload_manifest.json";payload_name="agent2_wave1_rdf11_fuseshape_payload.zip"
        input_name="agent2_wave1_flip_tta_rdf11_landmarks.npz";prefix="agent2_wave1_flip_tta_rdf11"
    elif mode=="rdf232":
        payload_manifest="agent2_wave1_rdf232_fuseshape_payload_manifest.json";payload_name="agent2_wave1_rdf232_fuseshape_payload.zip"
        input_name="agent2_wave1_flip_tta_rdf232_landmarks.npz";prefix="agent2_wave1_flip_tta_rdf232"
    elif mode=="rank4":
        payload_manifest="agent2_wave1_rdf232_fuseshape_payload_manifest.json";payload_name="agent2_wave1_rdf232_fuseshape_payload.zip"
        input_name="agent2_wave1_rdf232_rank4_landmarks.npz";prefix="agent2_wave1_rdf232_rank4"
    elif mode=="rank4_lts":
        payload_manifest="agent2_wave1_rdf232_fuseshape_payload_manifest.json";payload_name="agent2_wave1_rdf232_fuseshape_payload.zip"
        input_name="agent2_wave1_rdf232_rank4_lts_landmarks.npz";prefix="agent2_wave1_rdf232_rank4_lts"
    elif mode=="fan":
        payload_manifest="agent2_wave1_rdf232_fuseshape_payload_manifest.json";payload_name="agent2_wave1_rdf232_fuseshape_payload.zip"
        input_name="agent2_wave1_rdf232_2dfan_landmarks.npz";prefix="agent2_wave1_rdf232_fan"
    elif mode=="spiga":
        payload_manifest="agent2_wave1_rdf232_fuseshape_payload_manifest.json";payload_name="agent2_wave1_rdf232_fuseshape_payload.zip"
        input_name="agent2_wave1_rdf232_spiga_landmarks.npz";prefix="agent2_wave1_rdf232_spiga"
    else: raise ValueError(f"Unknown Wave 1 fusion mode: {mode}")
    unpack_verified(payload_manifest,payload_name)
    in_path = ARTIFACTS / input_name
    with np.load(in_path, allow_pickle=False) as data:
        ids = data["identity"].astype(str).tolist()
        raw = data["raw_l4"].astype(np.float32)
        if mode in ("rank4", "rank4_lts"):
            tta = data["rank4_l4"].astype(np.float32)
        elif mode=="fan":
            tta = data["fan_l4"].astype(np.float32)
        elif mode=="spiga":
            tta = data["spiga_l4"].astype(np.float32)
        else:
            tta = data["tta"].astype(np.float32)
        sizes = data["view_sizes"].astype(np.int32)
    n=len(ids)
    if raw.shape != (n,5,478,3) or not np.isfinite(raw).all() or not np.isfinite(tta).all():
        raise ValueError("Expected finite all-view raw and TTA landmarks")
    with tempfile.TemporaryDirectory(prefix="agent2_wave1_fuseshape_") as tmp_name:
        temp=Path(tmp_name)
        raw.tofile(temp/"raw.f32");tta.tofile(temp/"tta.f32")
        (temp/"meta.json").write_text(json.dumps({"subjects":n,"ids":ids,"sizes":sizes.tolist()}),encoding="utf-8")
        (temp/"runner.mjs").write_text(NODE_RUNNER,encoding="utf-8")
        done=subprocess.run(["node","--experimental-strip-types","--import",NODE_HOOK,
                             str(temp/"runner.mjs"),str(ROOT),str(temp)],cwd=ROOT,
                            text=True,capture_output=True,check=False)
        print(done.stdout,end="",flush=True)
        if done.returncode:
            raise RuntimeError(f"Node fuseShape failed: {done.stderr[-5000:]}")
        predicted=np.fromfile(temp/"predictions.f32",dtype=np.float32).reshape(n,2,6,468,3)
        topology=json.loads((temp/"topology.json").read_text(encoding="utf-8"))
    if not np.isfinite(predicted).all():
        raise ValueError("Production fusion produced nonfinite vertices")
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    output=ARTIFACTS/f"{prefix}_fuseshape.npz";result_path=ARTIFACTS/f"{prefix}_fuseshape_result.json"
    with output.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream,identity=np.asarray(ids),raw_b0=predicted[:,0,0],raw_loo=predicted[:,0,1:],
                            tta_b0=predicted[:,1,0],tta_loo=predicted[:,1,1:],
                            triangles=np.asarray(topology["triangles"],dtype=np.int32).reshape(-1,3),image_sizes=sizes)
    output.with_suffix(".partial").replace(output)
    result={"status":"COMPLETE","experiment":prefix,"subjects":n,"viewsPerSubject":5,
            "model":"exact src/reconstruct/fusion.ts::fuseShape, perspective=false",
            "fuseShapeCalls":n*2*6,"gpu":gpu,"rows":topology["rows"],
            "rawCanonicalFlips":sum(row["rawCanonicalFlips"] for row in topology["rows"]),
            "ttaCanonicalFlips":sum(row["ttaCanonicalFlips"] for row in topology["rows"]),
            "ttaVsRawFlips":sum(row["ttaVsRawFlips"] for row in topology["rows"]),
            "retainedFlipsAfterGuard":None,"note":"Per-subject topology guard and point-cloud scoring run in the next L4 stage."}
    result_path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("status","subjects","fuseShapeCalls","rawCanonicalFlips","ttaCanonicalFlips","ttaVsRawFlips","gpu")},indent=2),flush=True)
    print(output,flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
