import { describe, expect, it } from 'vitest';
import { CHOM_ORIGIN, buildLookMessage, chomPlanUrl } from './bridge';
import { PROCEDURES } from './procedures';

describe('CHOM website bridge (contract v1)', () => {
  it('builds a valid message with consent and limits', () => {
    const controls: Record<string, number> = { 'nose.bridge': 0.5, 'jaw.width': -1.7, 'bad key': 1, 'lips.upper': NaN, 'eyes.size': 0.001 };
    const m = buildLookMessage({ procedures: ['rhino-open', 'rhino-open', 'chin-implant'], controls, thumbnail: 'data:image/jpeg;base64,AAAA', note: 'x'.repeat(300), lookId: 'l1' })!;
    expect(m.type).toBe('chom:look');
    expect(m.version).toBe(1);
    expect(m.consent).toBe(true);
    expect(m.procedures).toEqual(['rhino-open', 'chin-implant']);
    expect(m.controls).toEqual({ 'nose.bridge': 0.5, 'jaw.width': -1 });
    expect(m.thumbnail).toBe('data:image/jpeg;base64,AAAA');
    expect(m.note!.length).toBe(200);
    expect(m.lookId).toBe('l1');
  });

  it('drops unsafe or oversized thumbnails and refuses an empty look', () => {
    expect(buildLookMessage({ procedures: ['rhino-open'], controls: {}, thumbnail: 'data:image/svg+xml;base64,AAAA' })!.thumbnail).toBeUndefined();
    expect(buildLookMessage({ procedures: ['rhino-open'], controls: {}, thumbnail: 'data:image/png;base64,' + 'A'.repeat(700_000) })!.thumbnail).toBeUndefined();
    expect(buildLookMessage({ procedures: [], controls: { 'nose.bridge': 0.5 } })).toBeNull();
  });

  it('standalone plan link carries only procedure ids, at most 8', () => {
    const ids = Object.keys(PROCEDURES).slice(0, 10);
    const url = new URL(chomPlanUrl(ids));
    expect(url.origin).toBe(CHOM_ORIGIN);
    expect(url.pathname).toBe('/plan');
    expect(url.searchParams.get('from')).toBe('studio');
    expect(url.searchParams.get('procedures')!.split(',')).toHaveLength(8);
    expect([...url.searchParams.keys()].sort()).toEqual(['from', 'procedures']);
  });
});
