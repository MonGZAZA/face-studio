/**
 * RESEARCH ONLY. The app's profile metrics (calibrated so the generic face sits at the middle of each reference range)
 * computed on the 98 registered East Asian scans: how many typical people would be flagged "outside the typical range"?
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { computeMetrics, metricStatus } from '../analysis/metrics';

const FILE = path.resolve(__dirname, '../../research-data/ast-face/registered.f32');
const have = fs.existsSync(FILE);
const N3 = 468 * 3;
const mean = (a: number[]): number => a.reduce((s, x) => s + x, 0) / a.length;
const sd = (a: number[]): number => { const m = mean(a); return Math.sqrt(mean(a.map((x) => (x - m) ** 2))); };

describe.skipIf(!have)('research: app metrics on real East Asian faces', () => {
  it('reports mean, spread and the share outside the typical range', () => {
    const buf = fs.readFileSync(FILE);
    const all = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
    const count = all.length / N3;
    const per: Record<string, { v: number[]; low: number; high: number; range: [number, number]; unit: string }> = {};
    for (let j = 0; j < count; j++) {
      for (const m of computeMetrics(all.subarray(j * N3, (j + 1) * N3))) {
        const e = (per[m.id] ??= { v: [], low: 0, high: 0, range: m.range, unit: m.unit });
        e.v.push(m.value);
        const s = metricStatus(m); if (s === 'low') e.low++; else if (s === 'high') e.high++;
      }
    }
    const lines = Object.entries(per).map(([id, e]) => `${id.padEnd(12)} mean ${mean(e.v).toFixed(2)} sd ${sd(e.v).toFixed(2)} ${e.unit} | range ${e.range[0]}-${e.range[1]} | below ${Math.round((100 * e.low) / count)}% above ${Math.round((100 * e.high) / count)}%`);
    console.info(`[metrics] ${count} real faces\n${lines.join('\n')}`);
    expect(lines.length).toBeGreaterThan(5);
  });
});
