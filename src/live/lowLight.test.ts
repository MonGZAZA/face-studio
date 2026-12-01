import { describe, expect, it } from 'vitest';
import { DENOISE_OFF_ABOVE, DENOISE_ON_BELOW, denoiseWanted } from './lowLight';

describe('low-light denoising switch', () => {
  it('turns on only when the skin is dark, off only when it is clearly bright again', () => {
    expect(denoiseWanted(0.5, false)).toBe(false);
    expect(denoiseWanted(DENOISE_ON_BELOW + 0.01, false)).toBe(false);
    expect(denoiseWanted(DENOISE_ON_BELOW - 0.01, false)).toBe(true);
    expect(denoiseWanted(DENOISE_OFF_ABOVE - 0.01, true)).toBe(true);   // still on between the two limits (no flicker)
    expect(denoiseWanted(DENOISE_OFF_ABOVE + 0.01, true)).toBe(false);
  });
  it('keeps its state when the brightness is unknown', () => {
    expect(denoiseWanted(NaN, true)).toBe(true);
    expect(denoiseWanted(NaN, false)).toBe(false);
  });
});
