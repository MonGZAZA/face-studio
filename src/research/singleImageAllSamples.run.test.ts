/** All-five-samples robustness check for the single-image correction. */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { applySim, hornSimilarity } from '../reconstruct/align';
import { similarityError } from '../review/reconstructionSynth';
import { correctSingleImage, trainSingleImageCorrection } from './singleImageCorrection';

const DIR = path.resolve(__dirname, '../../research-data');
const N = 468, N3 = N * 3, FOLDS = 7;
const truthFile = path.join(DIR, 'ast-face/registered.f32'), detFile = path.join(DIR, 'detector_samples_0_98.f32'), metaFile = path.join(DIR, 'detector_meta_0_98.json');
const have = [truthFile, detFile, metaFile].every(fs.existsSync);
const mean = (a: number[]): number => a.reduce((s, x) => s + x, 0) / a.length;
const quantile = (a: number[], q: number): number => { const x = [...a].sort((u, v) => u - v); return x[Math.floor(q * (x.length - 1))]; };
function alignDetector(det: ArrayLike<number>): Float64Array {
  const w = new Float64Array(N); for (const i of LM.rigid) w[i] = 1;
  const sim = hornSimilarity(det, CANONICAL_POSITIONS, w), out = new Float64Array(N3);
  for (let i = 0; i < N; i++) out.set(applySim(sim, det, i), i * 3);
  return out;
}

describe.skipIf(!have)('research: all detector samples held-out robustness', () => {
  it('evaluates every detector image for each held-out identity', () => {
    const tb = fs.readFileSync(truthFile), db = fs.readFileSync(detFile);
    const truthAll = new Float32Array(tb.buffer, tb.byteOffset, tb.byteLength / 4), detAll = new Float32Array(db.buffer, db.byteOffset, db.byteLength / 4);
    const meta: { face: number }[] = JSON.parse(fs.readFileSync(metaFile, 'utf8')), count = truthAll.length / N3;
    const byFace = Array.from({ length: count }, () => [] as number[]); meta.forEach((m, i) => byFace[m.face].push(i));
    const base: number[] = [], learned: number[] = [];
    for (let fold = 0; fold < FOLDS; fold++) {
      const trainFaces = Array.from({ length: count }, (_, j) => j).filter((j) => j % FOLDS !== fold);
      const trainX: Float64Array[] = [], trainY: Float64Array[] = [];
      for (const j of trainFaces) {
        const y = Float64Array.from(truthAll.subarray(j * N3, (j + 1) * N3));
        for (const s of byFace[j]) { trainX.push(alignDetector(detAll.subarray(s * N3, (s + 1) * N3))); trainY.push(y); }
      }
      const model = trainSingleImageCorrection(trainX, trainY, 30, 1);
      for (let j = 0; j < count; j++) {
        if (j % FOLDS !== fold) continue;
        const truth = truthAll.subarray(j * N3, (j + 1) * N3);
        for (const s of byFace[j]) {
          const x = alignDetector(detAll.subarray(s * N3, (s + 1) * N3));
          base.push(similarityError(x, truth).mean * 10); learned.push(similarityError(correctSingleImage(model, x), truth).mean * 10);
        }
      }
    }
    const out = { dataset: 'AST-Face registered meshes', protocol: 'all five detector samples per held-out subject; seven subject folds', images: learned.length,
      baseline: { meanMm: mean(base), medianMm: quantile(base, .5), p90Mm: quantile(base, .9) },
      learned: { meanMm: mean(learned), medianMm: quantile(learned, .5), p90Mm: quantile(learned, .9) },
      meanImprovementPct: 100 * (mean(base) - mean(learned)) / mean(base) };
    fs.mkdirSync(path.join(DIR, 'single-image'), { recursive: true }); fs.writeFileSync(path.join(DIR, 'single-image', 'all-samples.json'), JSON.stringify(out, null, 2));
    console.info(`[all-samples] ${JSON.stringify(out)}`);
    expect(learned).toHaveLength(490);
  }, 900_000);
});
