/**
 * RESEARCH BRANCH ONLY (research/accuracy-noncommercial). Not imported by the app.
 *
 * Minimal OBJ and PLY readers for dense face scans (TrueDepth app exports, clinic 3D photography, research
 * datasets). Units are whatever the file has; `scaleToCm` guesses mm vs m vs cm from the head size.
 */
export interface ScanMesh {
  /** xyz per vertex. */
  positions: Float64Array;
  /** Triangle indices (quads are split); may be empty for point clouds. */
  triangles: Uint32Array;
}

export function parseObj(text: string): ScanMesh {
  const pos: number[] = [], tri: number[] = [];
  for (const raw of text.split(/\r?\n/)) {
    if (raw.charCodeAt(0) === 118 && raw.charCodeAt(1) === 32) { // "v "
      const p = raw.trim().split(/\s+/);
      pos.push(+p[1], +p[2], +p[3]);
    } else if (raw.charCodeAt(0) === 102 && raw.charCodeAt(1) === 32) { // "f "
      const idx = raw.trim().split(/\s+/).slice(1).map((s) => {
        const k = parseInt(s.split('/')[0], 10);
        return k < 0 ? pos.length / 3 + k : k - 1;
      });
      for (let i = 1; i + 1 < idx.length; i++) tri.push(idx[0], idx[i], idx[i + 1]);
    }
  }
  return { positions: Float64Array.from(pos), triangles: Uint32Array.from(tri) };
}

/** ASCII or binary little-endian PLY with float/double x y z and list faces. */
export function parsePly(data: ArrayBuffer): ScanMesh {
  const bytes = new Uint8Array(data);
  const headEnd = findHeaderEnd(bytes);
  const head = new TextDecoder().decode(bytes.subarray(0, headEnd)).split(/\r?\n/);
  let format = 'ascii', nVert = 0, nFace = 0;
  const vprops: { name: string; type: string }[] = [];
  let section = '';
  let faceCountType = 'uchar', faceIdxType = 'int';
  for (const line of head) {
    const t = line.trim().split(/\s+/);
    if (t[0] === 'format') format = t[1];
    else if (t[0] === 'element') { section = t[1]; if (t[1] === 'vertex') nVert = +t[2]; else if (t[1] === 'face') nFace = +t[2]; }
    else if (t[0] === 'property') {
      if (section === 'vertex') vprops.push({ name: t[2], type: t[1] });
      else if (section === 'face' && t[1] === 'list') { faceCountType = t[2]; faceIdxType = t[3]; }
    }
  }
  const positions = new Float64Array(nVert * 3);
  const tri: number[] = [];
  if (format === 'ascii') {
    const lines = new TextDecoder().decode(bytes.subarray(headEnd)).split(/\r?\n/);
    const ix = vprops.findIndex((p) => p.name === 'x'), iy = vprops.findIndex((p) => p.name === 'y'), iz = vprops.findIndex((p) => p.name === 'z');
    for (let i = 0; i < nVert; i++) { const t = lines[i].trim().split(/\s+/); positions[i * 3] = +t[ix]; positions[i * 3 + 1] = +t[iy]; positions[i * 3 + 2] = +t[iz]; }
    for (let f = 0; f < nFace; f++) {
      const t = lines[nVert + f].trim().split(/\s+/).map(Number);
      for (let i = 2; i < t[0]; i++) tri.push(t[1], t[i], t[i + 1]);
    }
  } else if (format === 'binary_little_endian') {
    const dv = new DataView(data, headEnd);
    const size = (ty: string): number => ({ char: 1, uchar: 1, int8: 1, uint8: 1, short: 2, ushort: 2, int16: 2, uint16: 2, int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8 } as Record<string, number>)[ty] ?? 4;
    const read = (ty: string, o: number): number => {
      switch (ty) {
        case 'char': case 'int8': return dv.getInt8(o);
        case 'uchar': case 'uint8': return dv.getUint8(o);
        case 'short': case 'int16': return dv.getInt16(o, true);
        case 'ushort': case 'uint16': return dv.getUint16(o, true);
        case 'int': case 'int32': return dv.getInt32(o, true);
        case 'uint': case 'uint32': return dv.getUint32(o, true);
        case 'double': case 'float64': return dv.getFloat64(o, true);
        default: return dv.getFloat32(o, true);
      }
    };
    let off = 0;
    const offs: number[] = [];
    let stride = 0;
    for (const p of vprops) { offs.push(stride); stride += size(p.type); }
    const ix = vprops.findIndex((p) => p.name === 'x'), iy = vprops.findIndex((p) => p.name === 'y'), iz = vprops.findIndex((p) => p.name === 'z');
    for (let i = 0; i < nVert; i++) {
      positions[i * 3] = read(vprops[ix].type, off + offs[ix]);
      positions[i * 3 + 1] = read(vprops[iy].type, off + offs[iy]);
      positions[i * 3 + 2] = read(vprops[iz].type, off + offs[iz]);
      off += stride;
    }
    for (let f = 0; f < nFace; f++) {
      const n = read(faceCountType, off); off += size(faceCountType);
      const idx: number[] = [];
      for (let k = 0; k < n; k++) { idx.push(read(faceIdxType, off)); off += size(faceIdxType); }
      for (let i = 1; i + 1 < n; i++) tri.push(idx[0], idx[i], idx[i + 1]);
    }
  } else throw new Error(`parsePly: unsupported format ${format}`);
  return { positions, triangles: Uint32Array.from(tri) };
}

function findHeaderEnd(b: Uint8Array): number {
  const key = 'end_header';
  for (let i = 0; i < Math.min(b.length, 4096); i++) {
    let ok = true;
    for (let k = 0; k < key.length; k++) if (b[i + k] !== key.charCodeAt(k)) { ok = false; break; }
    if (ok) { let j = i + key.length; while (b[j] === 13) j++; if (b[j] === 10) j++; return j; }
  }
  throw new Error('parsePly: no end_header');
}

/** Multiplier that converts the mesh to centimetres, guessed from the bounding-box height (a head is 18-30 cm tall). */
export function scaleToCm(positions: ArrayLike<number>): number {
  let lo = Infinity, hi = -Infinity;
  for (let i = 1; i < positions.length; i += 3) { lo = Math.min(lo, positions[i]); hi = Math.max(hi, positions[i]); }
  const h = hi - lo;
  if (h > 1000) return 0.1 / 1; // micrometres unlikely; treat > 1000 as mm*10
  if (h > 100) return 0.1;       // millimetres
  if (h > 8) return 1;           // centimetres
  return 100;                    // metres
}
