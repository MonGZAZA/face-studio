import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';

describe('clinical report footnote', () => {
  it('says profile values such as nose projection are indicative, not measured (EN and TH)', () => {
    const src = fs.readFileSync(path.resolve(__dirname, 'clinicalReport.ts'), 'utf8');
    expect(src).toMatch(/indicative, not measured/);
    expect(src).toMatch(/ข้อบ่งชี้ ไม่ใช่ค่าที่วัดได้/);
  });
});
