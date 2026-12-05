/**
 * RESEARCH ONLY. The Lee Perry-Smith head scan (Infinite / triplegangers.com, CC BY 3.0, from the three.js examples): registers the
 * generic face onto it and prints the depth and width ratios (to the outer eye-corner distance), the same ones research-detector.html
 * prints for the detector's landmarks on a textured render of the same scan (`?lee=1`).
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { registerCanonical } from './register';

const FILE = path.resolve(__dirname, '../../research-data/lee/LeePerrySmith.glb');
const have = fs.existsSync(FILE);
/** Centimetres per model unit: the head model is about 7.9 units tall; a head (vertex to chin) is about 23 cm. */
const CM_PER_UNIT = 23 / 7.95;

function parseGlb(buf: Buffer): { positions: Float64Array; triangles: Uint32Array } {
  const jl = buf.readUInt32LE(12);
  const json = JSON.parse(buf.slice(20, 20 + jl).toString());
  const binStart = 20 + jl + 8;
  const bin = buf.slice(binStart);
  const view = (acc: number): { off: number; count: number } => {
    const a = json.accessors[acc], bv = json.bufferViews[a.bufferView];
    return { off: (bv.byteOffset ?? 0) + (a.byteOffset ?? 0), count: a.count };
  };
  const prim = json.meshes[0].primitives[0];
  const pa = view(prim.attributes.POSITION), ia = view(prim.indices);
  const positions = new Float64Array(pa.count * 3);
  for (let i = 0; i < pa.count * 3; i++) positions[i] = bin.readFloatLE(pa.off + i * 4) * CM_PER_UNIT;
  const triangles = new Uint32Array(ia.count);
  const comp = json.accessors[prim.indices].componentType;
  for (let i = 0; i < ia.count; i++) triangles[i] = comp === 5125 ? bin.readUInt32LE(ia.off + i * 4) : bin.readUInt16LE(ia.off + i * 2);
  return { positions, triangles };
}

const eyeW = (p: ArrayLike<number>): number => Math.hypot(p[33 * 3] - p[263 * 3], p[33 * 3 + 1] - p[263 * 3 + 1], p[33 * 3 + 2] - p[263 * 3 + 2]);
const d2 = (p: ArrayLike<number>, a: number, b: number): number => Math.hypot(p[a * 3] - p[b * 3], p[a * 3 + 1] - p[b * 3 + 1]);
export const leeRatios = (p: ArrayLike<number>) => {
  const e = eyeW(p), alarZ = (p[129 * 3 + 2] + p[358 * 3 + 2]) / 2;
  return { nose: (p[4 * 3 + 2] - alarZ) / e, chin: (p[152 * 3 + 2] - p[17 * 3 + 2]) / e, lip: (p[17 * 3 + 2] - p[2 * 3 + 2]) / e, noseW: d2(p, 129, 358) / e, mouthW: d2(p, 61, 291) / e, faceW: d2(p, 234, 454) / e };
};

describe.skipIf(!have)('research: generic face registered onto the Lee Perry-Smith scan', () => {
  it('prints the true ratios', () => {
    const scan = parseGlb(fs.readFileSync(FILE));
    const r = registerCanonical(scan, { iterations: 40 });
    const ratios = leeRatios(r.positions);
    console.info(`[lee] matched ${r.matched}/468, eye width ${(eyeW(r.positions)).toFixed(2)} cm, ratios ${JSON.stringify(Object.fromEntries(Object.entries(ratios).map(([k, v]) => [k, +v.toFixed(3)])))}`);
    fs.writeFileSync(path.resolve(__dirname, '../../research-data/lee/registered.json'), JSON.stringify({ ratios, eyeWidthCm: eyeW(r.positions) }));
    expect(r.matched).toBeGreaterThan(300);
  });
});
