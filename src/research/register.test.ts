import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES, VERTEX_COUNT } from '../data/canonicalFace';
import { trueFace } from '../review/reconstructionSynth';
import { parseObj, parsePly, scaleToCm, type ScanMesh } from './meshIo';
import { registerCanonical } from './register';

const N = VERTEX_COUNT;

function transform(p: Float64Array, yawDeg: number, t: [number, number, number]): Float64Array {
  const a = (yawDeg * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
  const o = new Float64Array(p.length);
  for (let i = 0; i < N; i++) {
    const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
    o[i * 3] = c * x + s * z + t[0]; o[i * 3 + 1] = y + t[1]; o[i * 3 + 2] = -s * x + c * z + t[2];
  }
  return o;
}
const err = (a: ArrayLike<number>, b: ArrayLike<number>, idx?: number[]): number => {
  const ids = idx ?? Array.from({ length: N }, (_, i) => i);
  let s = 0;
  for (const i of ids) s += Math.hypot(a[i * 3] - b[i * 3], a[i * 3 + 1] - b[i * 3 + 1], a[i * 3 + 2] - b[i * 3 + 2]);
  return s / ids.length;
};

describe('research: registering the canonical face onto a dense scan', () => {
  // A "scan" of the known true face, shifted by 1.2 cm and turned 5 degrees.
  const truth = trueFace();
  const scanned = transform(truth, 5, [0.8, -0.6, 0.7]);
  const scan: ScanMesh = { positions: scanned, triangles: Uint32Array.from(CANONICAL_TRIANGLES) };
  const start = transform(Float64Array.from(CANONICAL_POSITIONS), 0, [0, 0, 0]);

  it('moves the generic face onto the scan, nose and all, to about a millimetre or two, with no landmarks (the rest is sliding along the surface)', () => {
    const r = registerCanonical(scan);
    const nose = [1, 4, 5, 6, 168, 195, 197, 98, 327, 129, 358];
    const before = err(start, scanned), after = err(r.positions, scanned);
    const noseAfter = err(r.positions, scanned, nose);
    console.info(`[register] mean vertex error ${(before * 10).toFixed(2)} -> ${(after * 10).toFixed(2)} mm, nose ${(noseAfter * 10).toFixed(2)} mm, matched ${r.matched}/${N}`);
    expect(after).toBeLessThan(before * 0.15);
    expect(after).toBeLessThan(0.2); // < 2 mm
    expect(noseAfter).toBeLessThan(0.25);
  });

  it('reads OBJ and ASCII / binary PLY, and guesses the unit', () => {
    const obj = parseObj('v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n');
    expect(obj.positions.length).toBe(12);
    expect(obj.triangles.length).toBe(6);
    const asc = new TextEncoder().encode('ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n');
    expect(parsePly(asc.buffer as ArrayBuffer).triangles.length).toBe(3);
    const head = 'ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n';
    const hb = new TextEncoder().encode(head);
    const body = new DataView(new ArrayBuffer(36 + 1 + 12));
    [0, 0, 0, 2, 0, 0, 0, 3, 0].forEach((v, i) => body.setFloat32(i * 4, v, true));
    body.setUint8(36, 3); [0, 1, 2].forEach((v, i) => body.setInt32(37 + i * 4, v, true));
    const all = new Uint8Array(hb.length + 49); all.set(hb); all.set(new Uint8Array(body.buffer), hb.length);
    const m = parsePly(all.buffer);
    expect(Array.from(m.positions.slice(3, 6))).toEqual([2, 0, 0]);
    expect(Array.from(m.triangles)).toEqual([0, 1, 2]);
    expect(scaleToCm(Float64Array.from([0, 0, 0, 0, 220, 0]))).toBe(0.1);   // millimetres
    expect(scaleToCm(Float64Array.from([0, 0, 0, 0, 22, 0]))).toBe(1);      // centimetres
    expect(scaleToCm(Float64Array.from([0, 0, 0, 0, 0.22, 0]))).toBe(100);  // metres
  });
});
