/** RESEARCH RUNNER: transfer the frozen graph checkpoint to the staged 4DMaja five-view case. */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { fuseShape } from '../reconstruct/fusion';
import { LM } from '../core/landmarks';
import { applyCounterfactualGraphRefinerToMesh } from './counterfactualGraphRefiner';
import { counterfactualGraphRefinerModel } from './counterfactualGraphRefinerModel';

const enabled = process.env.FOUR_DMAJA_GRAPH_BENCHMARK === '1';
const DATA = path.resolve(__dirname, '../../research-data/4dmaja-real');
function ratio(mesh: ArrayLike<number>): number {
  const d = (a: number, b: number) => Math.hypot(mesh[a * 3] - mesh[b * 3], mesh[a * 3 + 1] - mesh[b * 3 + 1], mesh[a * 3 + 2] - mesh[b * 3 + 2]);
  return d(LM.alaRight, LM.alaLeft) / d(LM.eyeInnerRight, LM.eyeInnerLeft);
}

describe.skipIf(!enabled)('4DMaja graph transfer', () => {
  it('scores the frozen RealDenseFace graph model on five real views', () => {
    const replay = JSON.parse(fs.readFileSync(path.join(DATA, 'face-studio-replay.json'), 'utf8')) as { rows: Array<{ landmarks: number[][] }> };
    const row = replay.rows[0];
    const observations = row.landmarks.map((landmarks) => ({ landmarks: Float32Array.from(landmarks), width: 1280, height: 720 }));
    const raw = fuseShape(observations).positions;
    const refined = applyCounterfactualGraphRefinerToMesh(raw, counterfactualGraphRefinerModel);
    const reference = JSON.parse(fs.readFileSync(path.join(DATA, 'ratio-results.json'), 'utf8')).subjects['0'].reference.ratio as number;
    const result = { dataset: '4DMaja real', subjects: 1, referenceRatio: reference, rawRatio: ratio(raw), graphRatio: ratio(refined), rawApePercent: Math.abs(ratio(raw) / reference - 1) * 100, graphApePercent: Math.abs(ratio(refined) / reference - 1) * 100, checkpoint: 'RealDenseFace frozen graph refiner', warning: 'single subject; diagnostic only' };
    fs.writeFileSync(path.join(DATA, 'graph-refiner-transfer.json'), JSON.stringify(result, null, 2) + '\n');
    console.info(JSON.stringify(result, null, 2));
    expect(Number.isFinite(result.graphRatio)).toBe(true);
  });
});
