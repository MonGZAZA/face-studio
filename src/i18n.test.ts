import { afterAll, describe, expect, it } from 'vitest';
import { setLang, tr, trDescriptor } from './i18n';
import { CONTROL_SPECS, NOSE_SHAPES, PRESETS } from './edit/controls';

describe('Thai localisation', () => {
  afterAll(() => setLang('en'));

  it('English mode returns the source text', () => {
    setLang('en');
    expect(tr('Compare')).toBe('Compare');
    expect(tr('Nose limited to keep proportions natural')).toBe('Nose limited to keep proportions natural');
  });

  it('translates fixed strings and dynamic messages', () => {
    setLang('th');
    expect(tr('Compare')).toBe('เปรียบเทียบ');
    expect(tr('Nose limited to keep proportions natural')).toBe('จมูก ถูกจำกัดเพื่อรักษาสัดส่วนให้เป็นธรรมชาติ');
    expect(tr('Fuller lips applied')).toBe('ใช้ "ปากอวบอิ่ม" แล้ว');
    expect(tr('3 spots cleared')).toBe('ลบแล้ว 3 จุด');
    expect(tr('More options ({n})', { n: 5 })).toBe('ตัวเลือกเพิ่มเติม (5)');
    expect(trDescriptor('Wider', 0.3)).toBe('กว้างขึ้นเล็กน้อย');
    expect(tr('Some brand new sentence')).toBe('Some brand new sentence'); // falls back to English
  });

  it('every control label, hint and look has a Thai translation', () => {
    setLang('th');
    for (const c of CONTROL_SPECS) {
      expect(tr(c.label), c.id).not.toBe(c.label);
      expect(tr(c.hint), c.id).not.toBe(c.hint);
    }
    for (const p of [...PRESETS, ...NOSE_SHAPES]) {
      expect(tr(p.label), p.id).not.toBe(p.label);
      expect(tr(p.description), p.id).not.toBe(p.description);
    }
  });
});
