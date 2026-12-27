"""Build exact production B0 and leave-one-view-out inputs for 3DWF on CPU."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/external_bench/3dwf"
OUT = ROOT / "artifacts/agent2_colab_explorer/agent2_3dwf_fuseshape_inputs.npz"
NODE_HOOK = ("data:text/javascript,import{registerHooks}from'node:module';"
             "registerHooks({resolve(s,c,n){try{return n(s,c)}catch(e){"
             "if(e.code==='ERR_MODULE_NOT_FOUND'&&s.startsWith('.'))return n(s+'.ts',c);throw e}}})")
NODE_RUNNER = r"""
import fs from 'node:fs';
const {fuseShape}=await import('./src/reconstruct/fusion.ts');
const rows=JSON.parse(fs.readFileSync(0,'utf8'));
const result=[];
for(const row of rows){
  const views=row.views.map(v=>({landmarks:Float32Array.from(v.landmarks.flat()),width:v.width,height:v.height}));
  const full=Array.from(fuseShape(views,{perspective:false}).positions);
  const loo=views.map((_,drop)=>Array.from(fuseShape(views.filter((__,i)=>i!==drop),{perspective:false}).positions));
  result.push({identity:row.identity,full,loo});
}
process.stdout.write(JSON.stringify(result));
"""


def main() -> None:
    manifest = json.loads((DATA / "five_view_auxiliary_manifest.json").read_text(encoding="utf-8"))
    with np.load(DATA / "five_view_auxiliary_478.npz", allow_pickle=False) as cohort:
        identities = cohort["identity"].astype(str).tolist()
        landmarks = cohort["landmarks"].astype(np.float32)
        image_wh = cohort["image_wh"].astype(np.int32)
    if len(identities) != 92 or landmarks.shape != (92, 5, 478, 3):
        raise ValueError(f"Unexpected detector cohort shape: {identities.__len__()}, {landmarks.shape}")
    if image_wh.shape != (92, 5, 2) or not np.isfinite(landmarks).all():
        raise ValueError("Invalid image dimensions or non-finite detector points")
    if [row["identity"] for row in manifest["rows"]] != identities:
        raise ValueError("Manifest identities do not match the detector cohort")
    rows = [{"identity": identity, "views": [
        {"landmarks": landmarks[i, v].tolist(), "width": int(image_wh[i, v, 0]),
         "height": int(image_wh[i, v, 1])} for v in range(5)]}
        for i, identity in enumerate(identities)]
    done = subprocess.run(
        ["node", "--experimental-strip-types", "--input-type=module", "--import", NODE_HOOK,
         "-e", NODE_RUNNER], cwd=ROOT,
        input=json.dumps(rows, separators=(",", ":")), text=True, capture_output=True, check=True,
    )
    output = json.loads(done.stdout)
    if [row["identity"] for row in output] != identities:
        raise ValueError("Production fuseShape returned mismatched identities")
    full = np.asarray([row["full"] for row in output], dtype=np.float32).reshape(92, 468, 3)
    loo = np.asarray([row["loo"] for row in output], dtype=np.float32).reshape(92, 5, 468, 3)
    if not np.isfinite(full).all() or not np.isfinite(loo).all():
        raise ValueError("Production fuseShape returned non-finite vertices")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, identity=np.asarray(identities), b0=full, b0_loo=loo,
                            image_wh=image_wh)
    OUT.with_suffix(".partial").replace(OUT)
    print(f"{OUT} B0={full.shape} LOO={loo.shape}")


if __name__ == "__main__":
    main()
