/** Cross-style transfer: train on the original AST detector style, test on shifted styles. */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { applySim, hornSimilarity } from '../reconstruct/align';
import { similarityError } from '../review/reconstructionSynth';
import { correctSingleImage, trainSingleImageCorrection } from './singleImageCorrection';

const DIR = path.resolve(__dirname, '../../research-data'), N = 468, N3 = N * 3, FOLDS = 7;
const truthFile = path.join(DIR, 'ast-face/registered.f32'), trainFile = path.join(DIR, 'detector_samples_0_98.f32'), trainMetaFile = path.join(DIR, 'detector_meta_0_98.json');
const have = [truthFile, trainFile, trainMetaFile].every(fs.existsSync);
const mean = (a: number[]): number => a.reduce((s, x) => s + x, 0) / a.length;
const quantile = (a: number[], q: number): number => { const x = [...a].sort((u, v) => u - v); return x[Math.floor(q * (x.length - 1))]; };
function read(file: string): Float32Array { const b = fs.readFileSync(file); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); }
function alignDetector(det: ArrayLike<number>): Float64Array { const w = new Float64Array(N); for (const i of LM.rigid) w[i] = 1; const sim = hornSimilarity(det, CANONICAL_POSITIONS, w), out = new Float64Array(N3); for (let i = 0; i < N; i++) out.set(applySim(sim, det, i), i * 3); return out; }

describe.skipIf(!have)('research: shifted-style transfer', () => {
  it('keeps the original-style training fold frozen', () => {
    const truthAll = read(truthFile), trainDet = read(trainFile), trainMeta: { face: number }[] = JSON.parse(fs.readFileSync(trainMetaFile, 'utf8'));
    const count = truthAll.length / N3, trainByFace = Array.from({ length: count }, () => [] as number[]); trainMeta.forEach((m, i) => trainByFace[m.face].push(i));
    const styles = ['shift', 'shift2'], outputs: Record<string, { baseline: number[]; learned: number[] }> = {};
    for (const style of styles) {
      const detFile = path.join(DIR, `detector_samples_${style}_0_98.f32`), metaFile = path.join(DIR, `detector_meta_${style}_0_98.json`);
      if (!fs.existsSync(detFile) || !fs.existsSync(metaFile)) continue;
      const det = read(detFile), meta: { face: number }[] = JSON.parse(fs.readFileSync(metaFile, 'utf8')), out: { baseline: number[]; learned: number[] } = outputs[style] = { baseline: [], learned: [] };
      for (let fold = 0; fold < FOLDS; fold++) {
        const trainX: Float64Array[] = [], trainY: Float64Array[] = [];
        for (let j = 0; j < count; j++) if (j % FOLDS !== fold) { const y = Float64Array.from(truthAll.subarray(j * N3, (j + 1) * N3)); for (const s of trainByFace[j]) { trainX.push(alignDetector(trainDet.subarray(s * N3, (s + 1) * N3))); trainY.push(y); } }
        const model = trainSingleImageCorrection(trainX, trainY, 30, 1);
        for (let s = 0; s < meta.length; s++) { const j = meta[s].face; if (j % FOLDS !== fold) continue; const truth = truthAll.subarray(j * N3, (j + 1) * N3), x = alignDetector(det.subarray(s * N3, (s + 1) * N3)); out.baseline.push(similarityError(x, truth).mean * 10); out.learned.push(similarityError(correctSingleImage(model, x), truth).mean * 10); }
      }
    }
    const summary = Object.fromEntries(Object.entries(outputs).map(([style, a]) => [style, { images: a.learned.length, baselineMeanMm: mean(a.baseline), learnedMeanMm: mean(a.learned), baselineP90Mm: quantile(a.baseline, .9), learnedP90Mm: quantile(a.learned, .9), improvementPct: 100 * (mean(a.baseline) - mean(a.learned)) / mean(a.baseline) }]));
    const out = { dataset: 'AST-Face registered meshes', protocol: 'train original detector style only; subject-held-out folds; shifted styles tested without retraining', summary };
    fs.mkdirSync(path.join(DIR, 'single-image'), { recursive: true }); fs.writeFileSync(path.join(DIR, 'single-image', 'shifted-transfer.json'), JSON.stringify(out, null, 2));
    console.info(`[shifted-transfer] ${JSON.stringify(out)}`);
    expect(Object.keys(summary).length).toBe(2);
  }, 900_000);
});
