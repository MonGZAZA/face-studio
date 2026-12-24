import { describe, expect, it } from 'vitest';
import { faceMeasurementsJson, faceMeshPly } from './meshExport';

describe('mesh and measurement exports', () => {
  it('writes a valid indexed ASCII PLY with centimetre coordinates', () => {
    expect(faceMeshPly(new Float32Array([0, 1, 2, 3, 4, 5, 6, 7, 8]), new Uint16Array([0, 1, 2])))
      .toContain('comment Face Studio mesh; xyz units are centimetres\nelement vertex 3');
    expect(faceMeshPly(new Float32Array([0, 1, 2, 3, 4, 5, 6, 7, 8]), new Uint16Array([0, 1, 2])))
      .toContain('3 0 1 2\n');
    expect(() => faceMeshPly(new Float32Array([0, 1, 2]), new Uint16Array([0, 1, 2]))).toThrow(/out of bounds/);
  });

  it('exports the supplied ratio metrics alongside geometry provenance', () => {
    const result = JSON.parse(faceMeasurementsJson({
      positions: new Float32Array(6), triangles: new Uint16Array(3), source: 'photo',
    } as never, [{ id: 'nose-icd', en: 'Nose width ÷ inner-eye distance', th: '', value: 1.02, unit: '', range: [0.9, 1.15], noteEn: '', noteTh: '' }]));
    expect(result.geometry).toEqual({ vertices: 2, triangles: 1, coordinateUnit: 'cm' });
    expect(result.measurements[0]).toMatchObject({ id: 'nose-icd', value: 1.02, unit: '' });
  });
});
