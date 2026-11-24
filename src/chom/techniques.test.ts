import { describe, expect, it } from 'vitest';
import { PLANNER } from './techniques';
import { PROCEDURES } from './procedures';
import { CONTROL_SPECS } from '../edit/controls';
import { createEditEngine } from '../edit';
import { createSampleFace } from '../reconstruct';

describe('procedure planner', () => {
  const ids = new Set(CONTROL_SPECS.map((c) => c.id));
  const engine = createEditEngine(createSampleFace());

  it('every technique uses real controls, links to a known procedure and has Thai text', () => {
    for (const p of PLANNER) {
      expect(p.th.length).toBeGreaterThan(0);
      for (const t of p.techniques) {
        expect(PROCEDURES[t.procedureId], t.id).toBeDefined();
        for (const k of Object.keys(t.params)) expect(ids.has(k), `${t.id}: ${k}`).toBe(true);
        for (const s of [t.th, t.downtimeTh, t.lastsTh, t.noteTh]) expect(s.length, t.id).toBeGreaterThan(0);
      }
    }
  });

  it('every technique looks natural and changes the face', () => {
    for (const p of PLANNER) for (const t of p.techniques) {
      const r = engine.apply(t.params);
      expect(r.naturalness, t.id).toBeGreaterThan(70);
      // Crease-led techniques change mostly the texture (the painted fold), not the mesh.
      const visibleOnly = 'eyes.crease' in t.params;
      if (!visibleOnly) {
        let mx = 0;
        const base = createSampleFace().positions;
        for (let k = 0; k < base.length; k++) mx = Math.max(mx, Math.abs(r.positions[k] - base[k]));
        expect(mx, t.id).toBeGreaterThan(0.01);
      }
    }
  });
});
