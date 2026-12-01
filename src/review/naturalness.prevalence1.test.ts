/** Power-user sessions 1-2 of 6 (see naturalnessSweep.ts): no slider may pop, reverse, or yank another feature. Measured over all six: 324 sweeps, 13 pops before the fix. */
import { expect, it } from 'vitest';
import { prevalence } from './naturalnessSweep';

it('BUG: prevalence, sessions 1-2: no slider may pop, reverse, or yank another feature', () => {
  expect(prevalence(0, 2)).toMatchObject({ pops: 0, reversals: 0, yanks: 0 });
}, 180_000);
