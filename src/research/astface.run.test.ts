/**
 * RESEARCH ONLY. Registers the canonical face onto the AST-Face public neutral scans (98 East Asian adults,
 * downloaded by hand into research-data/, CC BY-NC-ND, never committed) and reports how far real faces sit
 * from the generic face in the depth the app struggles with. Skipped when the data is absent.
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { parseObj } from './meshIo';
import { distanceToScan, registerCanonical } from './register';
import { applySim, hornSimilarity } from '../reconstruct/align';
import { LM } from '../core/landmarks';

const ROOT = path.resolve(__dirname, '../../research-data/ast-face/neutral/ASTFace_Public');
const have = fs.existsSync(ROOT);
const mean = (a: number[]): number => a.reduce((s, x) => s + x, 0) / a.length;
const sd = (a: number[]): number => { const m = mean(a); return Math.sqrt(mean(a.map((x) => (x - m) ** 2))); };

const NOSE = [1, 4, 5, 6, 168, 195, 197, 98, 327, 129, 358, 2, 94, 19];
const widthOf = (p: ArrayLike<number>): number => Math.hypot(p[33 * 3] - p[263 * 3], p[33 * 3 + 1] - p[263 * 3 + 1], p[33 * 3 + 2] - p[263 * 3 + 2]); // outer eye corners: on every scan, unlike the ears
const alarZ = (p: ArrayLike<number>): number => (p[129 * 3 + 2] + p[358 * 3 + 2]) / 2;

describe.skipIf(!have)('research: canonical face registered onto AST-Face neutral scans', () => {
  it('fits real faces and measures their spread in nose / lip / chin depth', () => {
    const ids = fs.readdirSync(ROOT).filter((d) => /^ast\d+$/.test(d)).sort().slice(0, Number(process.env.AST_N ?? 98));
    const canonW = widthOf(CANONICAL_POSITIONS);
    const aligned: number[] = [];
    const rows: { id: string; fit: number; noseFit: number; nose: number; chin: number; lip: number; ratio: number }[] = [];
    for (const id of ids) {
      const file = path.join(ROOT, id, 'Standardized Meshes', `${id}_au0.obj`);
      if (!fs.existsSync(file)) continue;
      const scan = parseObj(fs.readFileSync(file, 'utf8'));
      for (let i = 0; i < scan.positions.length; i++) scan.positions[i] *= 10; // unit is about a decimetre; the similarity step fixes the rest
      const r = registerCanonical(scan, { iterations: 40 });
      const d = distanceToScan(r.positions, scan);
      const k = canonW / widthOf(r.positions); // normalise to the canonical face width (so numbers are in canonical-cm)
      const z = (i: number): number => r.positions[i * 3 + 2] * k;
      const y = (i: number): number => r.positions[i * 3 + 1] * k;
      { // keep the registered face in the generic face's own frame and size (rigid landmarks, similarity) for later experiments
        const w = new Float64Array(468); for (const i of LM.rigid) w[i] = 1;
        const sim = hornSimilarity(r.positions, CANONICAL_POSITIONS, w);
        const kk = canonW / widthOf(r.positions);
        for (let i = 0; i < 468; i++) { const p = applySim(sim, r.positions, i); aligned.push(p[0], p[1], p[2]); }
        void kk;
      }
      rows.push({
        id, fit: mean(Array.from(d)) * k, noseFit: mean(NOSE.map((i) => d[i])) * k,
        nose: z(4) - alarZ(r.positions) * k, chin: z(152) - z(17), lip: z(17) - z(2), ratio: (y(168) - y(4)) / (y(168) - y(152)),
      });
    }
    expect(rows.length).toBeGreaterThan(5);
    const c = CANONICAL_POSITIONS;
    const canon = { nose: c[4 * 3 + 2] - alarZ(c), chin: c[152 * 3 + 2] - c[17 * 3 + 2], lip: c[17 * 3 + 2] - c[2 * 3 + 2] };
    const f = (a: number[]): string => `${(mean(a) * 10).toFixed(2)} +- ${(sd(a) * 10).toFixed(2)} mm`;
    const bad = rows.filter((r) => r.fit > 0.3).map((r) => r.id);
    console.info(`[ast] ${rows.length} faces. Surface distance after registration: all vertices ${f(rows.map((r) => r.fit))}, nose ${f(rows.map((r) => r.noseFit))}; poor fits (>3 mm): ${bad.join(',') || 'none'}`);
    console.info(`[ast] depth, eye width normalised (mm): nose tip ahead of the alar base ${f(rows.map((r) => r.nose))} (generic face ${(canon.nose * 10).toFixed(2)}), chin ahead of the lower lip ${f(rows.map((r) => r.chin))} (generic ${(canon.chin * 10).toFixed(2)}), lower lip ahead of the nose base ${f(rows.map((r) => r.lip))} (generic ${(canon.lip * 10).toFixed(2)})`);
    fs.writeFileSync(path.resolve(__dirname, '../../research-data/ast-face/registered.f32'), Buffer.from(Float32Array.from(aligned).buffer));
    fs.writeFileSync(path.resolve(__dirname, '../../research-data/ast-face/registration.json'), JSON.stringify({ canon, rows }, null, 1));
  }, 600_000);
});
