"""Replay L4 Wave 1 landmarks through the exact production fuseShape operator."""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts/agent2_colab_explorer"
LANDMARKS = ARTIFACTS / "agent2_wave1_flip_tta_3dwf_landmarks.npz"
MANIFEST = ROOT / "data/external_bench/3dwf/five_view_auxiliary_manifest.json"
OUTPUT = ARTIFACTS / "agent2_wave1_flip_tta_3dwf_fuseshape.npz"
NODE_HOOK = ("data:text/javascript,import{registerHooks}from'node:module';"
             "registerHooks({resolve(s,c,n){try{return n(s,c)}catch(e){"
             "if(e.code==='ERR_MODULE_NOT_FOUND'&&s.startsWith('.'))return n(s+'.ts',c);throw e}}})")

NODE_RUNNER = r"""
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
const root = process.argv[2];
const tmp = process.argv[3];
const { fuseShape } = await import(pathToFileURL(path.join(root, 'src/reconstruct/fusion.ts')).href);
const { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } = await import(pathToFileURL(path.join(root, 'src/data/canonicalFace.ts')).href);
const meta = JSON.parse(fs.readFileSync(path.join(tmp, 'meta.json'), 'utf8'));
const count = meta.subjects * 5 * 478 * 3;
const rawBuffer = fs.readFileSync(path.join(tmp, 'raw.f32'));
const ttaBuffer = fs.readFileSync(path.join(tmp, 'tta.f32'));
if (rawBuffer.byteLength !== count * 4 || ttaBuffer.byteLength !== count * 4) throw new Error('Bad landmark buffer size');
const raw = new Float32Array(rawBuffer.buffer, rawBuffer.byteOffset, count);
const tta = new Float32Array(ttaBuffer.buffer, ttaBuffer.byteOffset, count);
const predictions = new Float32Array(meta.subjects * 2 * 468 * 3);
function flips(candidate, reference) {
  let total = 0;
  for (let f = 0; f < CANONICAL_TRIANGLES.length; f += 3) {
    const a=CANONICAL_TRIANGLES[f], b=CANONICAL_TRIANGLES[f+1], c=CANONICAL_TRIANGLES[f+2];
    const ab=[reference[3*b]-reference[3*a],reference[3*b+1]-reference[3*a+1],reference[3*b+2]-reference[3*a+2]];
    const ac=[reference[3*c]-reference[3*a],reference[3*c+1]-reference[3*a+1],reference[3*c+2]-reference[3*a+2]];
    const rb=[candidate[3*b]-candidate[3*a],candidate[3*b+1]-candidate[3*a+1],candidate[3*b+2]-candidate[3*a+2]];
    const rc=[candidate[3*c]-candidate[3*a],candidate[3*c+1]-candidate[3*a+1],candidate[3*c+2]-candidate[3*a+2]];
    const r0=ab[1]*ac[2]-ab[2]*ac[1], r1=ab[2]*ac[0]-ab[0]*ac[2], r2=ab[0]*ac[1]-ab[1]*ac[0];
    const q0=rb[1]*rc[2]-rb[2]*rc[1], q1=rb[2]*rc[0]-rb[0]*rc[2], q2=rb[0]*rc[1]-rb[1]*rc[0];
    if (r0*q0+r1*q1+r2*q2 <= 0) total++;
  }
  return total;
}
const face = new Int32Array(CANONICAL_TRIANGLES);
const result = [];
for (let subject=0; subject<meta.subjects; subject++) {
  const base = subject * 5 * 478 * 3;
  const viewsFor = (source) => Array.from({length:5}, (_, view) => {
    const start = base + view * 478 * 3;
    return {landmarks: source.subarray(start, start + 478*3), width:meta.widths[subject][view][0], height:meta.widths[subject][view][1]};
  });
  const m0 = fuseShape(viewsFor(raw), {perspective:false}).positions;
  const m1 = fuseShape(viewsFor(tta), {perspective:false}).positions;
  if (m0.length !== 468*3 || m1.length !== 468*3 || !m0.every(Number.isFinite) || !m1.every(Number.isFinite)) throw new Error(`Nonfinite production fusion at subject ${subject}`);
  predictions.set(m0, subject*2*468*3);
  predictions.set(m1, (subject*2+1)*468*3);
  result.push({identity:meta.identities[subject], rawCanonicalFlips:flips(m0,CANONICAL_POSITIONS),
               ttaCanonicalFlips:flips(m1,CANONICAL_POSITIONS), ttaVsRawFlips:flips(m1,m0)});
  if ((subject+1)%20===0) console.log(`fuseShape replay ${subject+1}/${meta.subjects}`);
}
fs.writeFileSync(path.join(tmp, 'predictions.f32'), Buffer.from(predictions.buffer));
fs.writeFileSync(path.join(tmp, 'topology.json'), JSON.stringify({faces:face.length/3,triangles:Array.from(face),rows:result}));
"""


def main() -> None:
    with np.load(LANDMARKS, allow_pickle=False) as data:
        identities = data["identity"].astype(str).tolist()
        raw = data["raw_l4"].astype(np.float32)
        tta = data["tta"].astype(np.float32)
        sizes = data["view_sizes"].astype(np.int32)
    if raw.shape != (92, 5, 478, 3) or tta.shape != raw.shape or not np.isfinite(raw).all() or not np.isfinite(tta).all():
        raise ValueError(f"Expected finite all-view L4 landmarks; got {raw.shape}, {tta.shape}")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if identities != [row["identity"] for row in manifest["rows"]]:
        raise ValueError("TTA rows do not match 3DWF manifest identity order")

    with tempfile.TemporaryDirectory(prefix="agent2_w1_fuseshape_") as temp:
        tmp = Path(temp)
        raw.tofile(tmp / "raw.f32")
        tta.tofile(tmp / "tta.f32")
        (tmp / "meta.json").write_text(json.dumps({"subjects":len(identities),"identities":identities,
                                                      "widths":sizes.tolist()}),encoding="utf-8")
        (tmp / "runner.mjs").write_text(NODE_RUNNER, encoding="utf-8")
        completed = subprocess.run(
            ["node", "--experimental-strip-types", "--import", NODE_HOOK,
             str(tmp / "runner.mjs"), str(ROOT), str(tmp)],
            cwd=ROOT, text=True, capture_output=True, check=False,
        )
        if completed.returncode:
            raise RuntimeError(f"Node fuseShape replay failed ({completed.returncode}): {completed.stderr[-4000:]}")
        print(completed.stdout, end="")
        predictions = np.fromfile(tmp / "predictions.f32", dtype=np.float32).reshape(92, 2, 468, 3)
        topology = json.loads((tmp / "topology.json").read_text(encoding="utf-8"))
    if not np.isfinite(predictions).all() or len(topology["rows"]) != 92:
        raise ValueError("Invalid exact production fuseShape output")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with OUTPUT.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, identity=np.asarray(identities), raw_b0=predictions[:,0],
                            tta_b0=predictions[:,1], triangles=np.asarray(topology["triangles"], dtype=np.int32).reshape(-1,3),
                            image_sizes=sizes)
    OUTPUT.with_suffix(".partial").replace(OUTPUT)
    topology_path = ARTIFACTS / "agent2_wave1_flip_tta_3dwf_fuseshape_topology.json"
    topology_path.write_text(json.dumps({"method":"exact production fuseShape; perspective=false",
                                         "faceCount":topology["faces"],"rows":topology["rows"]},indent=2)+"\n",
                             encoding="utf-8")
    print(f"Saved {OUTPUT}; raw canonical flips={sum(r['rawCanonicalFlips'] for r in topology['rows'])}; "
          f"TTA canonical flips={sum(r['ttaCanonicalFlips'] for r in topology['rows'])}; "
          f"TTA-vs-raw flips={sum(r['ttaVsRawFlips'] for r in topology['rows'])}")


if __name__ == "__main__":
    main()
