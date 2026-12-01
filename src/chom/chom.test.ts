import { describe, expect, it } from 'vitest';
import { LocalLooksStore, MAX_LOOKS, type KeyValue, type SavedLook } from './looksStore';
import { CONTROL_PROCEDURES, matchProcedures, PROCEDURES } from './procedures';
import { CONTROL_SPECS } from '../edit/controls';

describe('matchProcedures', () => {
  it('links nose edits to rhinoplasty and ignores tiny edits', () => {
    const r = matchProcedures({ 'nose.bridge': 0.6, 'nose.width': -0.4, 'lips.upper': 0.05 });
    expect(r.matches[0].procedure.id).toBe('rhino-open');
    expect(r.matches[0].controls).toEqual(expect.arrayContaining(['nose.bridge', 'nose.width']));
    expect(r.matches.find((m) => m.procedure.id === 'lip-contour')).toBeUndefined();
  });

  it('ranks the strongest edit first and reports changes no procedure can make', () => {
    const r = matchProcedures({ 'chin.projection': 0.9, 'lips.upper': 0.3, 'eyes.spacing': 0.5 });
    expect(r.matches[0].procedure.id).toBe('chin-implant');
    expect(r.notAchievable).toEqual(['eyes.spacing']);
  });

  it('only references procedures that exist in the catalogue', () => {
    const all = matchProcedures(Object.fromEntries(
      ['nose.bridge', 'eyes.size', 'brows.height', 'lips.upper', 'chin.length', 'jaw.width', 'face.vline', 'face.cheekbones'].map((k) => [k, 1]),
    ));
    for (const m of all.matches) expect(PROCEDURES[m.procedure.id]).toBeDefined();
  });

  it('every editor control has a procedure mapping (possibly "not achievable")', () => {
    for (const c of CONTROL_SPECS) expect(CONTROL_PROCEDURES[c.id], c.id).toBeDefined();
    for (const list of Object.values(CONTROL_PROCEDURES)) for (const id of list) expect(PROCEDURES[id], id).toBeDefined();
  });

  it('double eyelid links to eyelid surgery only when a crease is added', () => {
    expect(matchProcedures({ 'eyes.crease': 0.6 }).matches[0].procedure.id).toBe('eye-subbrow');
    expect(matchProcedures({ 'eyes.crease': -0.6 }).matches).toEqual([]);
  });

  it('nothing edited -> no matches', () => {
    expect(matchProcedures({}).matches).toEqual([]);
  });
});

class MemKV implements KeyValue {
  data = new Map<string, string>();
  limit = Infinity;
  getItem(k: string) { return this.data.get(k) ?? null; }
  setItem(k: string, v: string) { if (v.length > this.limit) throw new Error('QuotaExceeded'); this.data.set(k, v); }
}

const look = (i: number): SavedLook => ({
  id: `l${i}`, name: `Look ${i}`, createdAt: '2026-11-20T00:00:00Z', params: { 'nose.bridge': 0.1 * i },
  skin: { clearBlemishes: 0, smooth: 0, evenTone: 0, healCount: 0 }, naturalness: 90, thumbnail: 'data:image/jpeg;base64,AAAA', source: 'sample',
});

describe('LocalLooksStore', () => {
  it('saves newest first, replaces by id, removes', async () => {
    const s = new LocalLooksStore(new MemKV());
    await s.save(look(1)); await s.save(look(2));
    expect((await s.list()).map((l) => l.id)).toEqual(['l2', 'l1']);
    await s.save({ ...look(1), name: 'Renamed' });
    expect((await s.list()).map((l) => l.name)).toEqual(['Renamed', 'Look 2']);
    await s.remove('l2');
    expect((await s.list()).map((l) => l.id)).toEqual(['l1']);
  });

  it(`keeps at most ${MAX_LOOKS} looks and drops the oldest when storage is full`, async () => {
    const kv = new MemKV();
    const s = new LocalLooksStore(kv);
    for (let i = 0; i < MAX_LOOKS + 3; i++) await s.save(look(i));
    expect((await s.list()).length).toBe(MAX_LOOKS);
    kv.limit = kv.getItem('chom.looks.v1')!.length; // full: next save must evict instead of failing
    await s.save(look(99));
    const ids = (await s.list()).map((l) => l.id);
    expect(ids[0]).toBe('l99');
    expect(ids).not.toContain('l3');
  });

  it('says how many looks it had to drop, and ignores malformed stored entries', async () => {
    const kv = new MemKV();
    const s = new LocalLooksStore(kv);
    for (let i = 0; i < MAX_LOOKS; i++) expect(await s.save(look(i))).toBe(0);
    expect(await s.save(look(50))).toBe(1); // over the cap: the oldest went
    kv.data.set('chom.looks.v1', JSON.stringify([null, 5, { id: 'x' }, look(7)])); // one bad record must not break saving
    expect(await s.save(look(8))).toBe(0);
    expect((await s.list()).map((l) => l.id)).toEqual(['l8', 'l7']);
  });

  it('survives corrupt storage', async () => {
    const kv = new MemKV();
    kv.data.set('chom.looks.v1', '{not json');
    expect(await new LocalLooksStore(kv).list()).toEqual([]);
  });
});
