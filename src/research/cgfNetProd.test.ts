import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  parseCgfBinaryModel,
  runCgfNetProd,
  type CgfBinaryMetaDoc,
  type CgfProdExport,
  type CgfProdInput,
} from './cgfNetProd';

const dataDir = resolve('research-data');
const v11_2ModelPath = resolve(dataDir, 'cgf-v11-2-model-export.json');
const v11_2FixturePath = resolve(dataDir, 'cgf-v11-2-ts-fixture.json');
const v11_3ModelPath = resolve(dataDir, 'cgf-v11-3-model-export.json');
const v11_3FixturePath = resolve(dataDir, 'cgf-v11-3-ts-fixture.json');

interface ParityFixture {
  subjects: (CgfProdInput & {
    subjectIndex: number;
    hp_crops: number[][][];
    expected: {
      cleanMask: number[];
      gWild: number;
      alphaWild: number;
      alphaGauge: number;
      alphaStudio: number;
      x_safe_can: number[][];
      flips_can: number;
      x_safe_rdf: number[][];
      flips_rdf: number;
    };
  })[];
}

function assertStrictParity(model: CgfProdExport, fxDoc: ParityFixture, label: string) {
  for (const s of fxDoc.subjects) {
    const t0 = performance.now();
    const outRgb = runCgfNetProd({ ...s, hpCrops: s.hp_crops, domain: 'canonical' }, model);
    const ms = performance.now() - t0;
    const outLm = runCgfNetProd({ ...s, hpCrops: undefined, domain: 'canonical' }, model);
    const outRdf = runCgfNetProd({ ...s, hpCrops: undefined, domain: 'rdf' }, model);

    expect(ms, `${label} latency`).toBeLessThan(150);
    expect(outRgb.flips).toBe(0);
    expect(outLm.flips).toBe(0);
    expect(outRdf.flips).toBe(0);
    expect(outRgb.usedRgbDistiller).toBe(true);
    expect(outLm.usedRgbDistiller).toBe(false);
    expect(outRgb.cleanMask).toEqual(s.expected.cleanMask);
    expect(Math.abs(outRgb.gWild - s.expected.gWild)).toBeLessThan(5e-2);
    expect(Math.abs(outRgb.alphaWild - s.expected.alphaWild)).toBeLessThan(5e-2);
    expect(Math.abs(outRgb.alphaGauge - s.expected.alphaGauge)).toBeLessThan(5e-2);
    expect(Math.abs(outRgb.alphaNull - s.expected.alphaStudio), `${label} subj ${s.subjectIndex} alphaStudio=${outRgb.alphaNull} exp=${s.expected.alphaStudio} gW=${outRgb.gWild} aG=${outRgb.alphaGauge} maxPos=${Math.max(...outRgb.xStage1.flat().map((v, i) => Math.abs(v - s.expected.x_safe_can[Math.floor(i/3)][i%3])))}`).toBeLessThan(5e-2);

    // Exact 0.000 mm RGB vs LM 3D mesh diff
    let maxRgbLm = 0;
    let maxCan = 0;
    let maxRdf = 0;
    for (let i = 0; i < outRgb.positions.length; i++) {
      for (let c = 0; c < 3; c++) {
        maxRgbLm = Math.max(maxRgbLm, Math.abs(outRgb.positions[i][c] - outLm.positions[i][c]));
        maxCan = Math.max(maxCan, Math.abs(outLm.positions[i][c] - s.expected.x_safe_can[i][c]));
        maxRdf = Math.max(maxRdf, Math.abs(outRdf.positions[i][c] - s.expected.x_safe_rdf[i][c]));
      }
    }
    expect(maxRgbLm).toBe(0);
    expect(maxCan, `${label} subj ${s.subjectIndex} maxCan`).toBeLessThan(5e-3);
    expect(maxRdf, `${label} subj ${s.subjectIndex} maxRdf`).toBeLessThan(5e-3);
    expect(Number.isFinite(outRgb.clinical.tipProjectionMm)).toBe(true);
  }
}

describe('cgfNetProd — lean zero-dependency production runtime', () => {
  it.skipIf(!existsSync(v11_2ModelPath) || !existsSync(v11_2FixturePath))(
    'matches PyTorch v11.2 vertex-for-vertex (<5e-3 cm) with 0 flips and 0.000 mm RGB/LM diff',
    () => {
      const model = JSON.parse(readFileSync(v11_2ModelPath, 'utf-8')) as CgfProdExport;
      const fxDoc = JSON.parse(readFileSync(v11_2FixturePath, 'utf-8')) as ParityFixture;
      assertStrictParity(model, fxDoc, 'v11.2-json');
    },
  );

  it.skipIf(!existsSync(v11_3ModelPath) || !existsSync(v11_3FixturePath))(
    'matches PyTorch v11.3 vertex-for-vertex (<5e-3 cm) with 0 flips and 0.000 mm RGB/LM diff',
    () => {
      const model = JSON.parse(readFileSync(v11_3ModelPath, 'utf-8')) as CgfProdExport;
      const fxDoc = JSON.parse(readFileSync(v11_3FixturePath, 'utf-8')) as ParityFixture;
      assertStrictParity(model, fxDoc, 'v11.3-json');
    },
  );

  const binMetaPath = existsSync(resolve('public/models/cgf-net-v11.3.meta.json'))
    ? resolve('public/models/cgf-net-v11.3.meta.json')
    : resolve('public/models/cgf-net-v11.2.meta.json');
  const binFxPath = binMetaPath.includes('v11.3') ? v11_3FixturePath : v11_2FixturePath;

  it.skipIf(!existsSync(binMetaPath) || !existsSync(binFxPath))(
    'rehydrates Float16 binary weights with <5e-3 cm PyTorch parity and 0 flips',
    () => {
      const meta = JSON.parse(readFileSync(binMetaPath, 'utf-8')) as CgfBinaryMetaDoc;
      const binBuf = readFileSync(resolve('public/models', meta.weightsFile));
      const ab = binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength);
      const model = parseCgfBinaryModel(meta, ab);
      const fxDoc = JSON.parse(readFileSync(binFxPath, 'utf-8')) as ParityFixture;
      assertStrictParity(model, fxDoc, 'prod-f16-bin');
    },
  );
});
