/**
 * UX review: undo semantics the user sees, driven through the real studio history reducer with the
 * same action sequences StudioScreen dispatches.
 */
import { describe, expect, it } from 'vitest';
import { canUndo, currentDoc, emptyDoc, historyReducer, initHistory, type StudioDoc } from '../studio/history';

const doc = (params: Record<string, number>): StudioDoc => ({ params, skin: emptyDoc().skin });

describe('review: undo while a change is still animating', () => {
  it('BUG: Undo tapped during a 400 ms Looks tween skips back past the previous look', () => {
    // User picks look A (tween finishes -> commit), then taps look B. StudioScreen.applyPreset drives
    // B with dispatch({type:'preview'}) for 400 ms. Tapping Undo mid-tween calls cancelTween() and
    // dispatch({type:'undo'}) (StudioScreen.tsx undo callback).
    const A = doc({ 'nose.width': -0.4 });
    let s = initHistory();
    s = historyReducer(s, { type: 'commit', doc: A });
    s = historyReducer(s, { type: 'preview', doc: doc({ 'nose.width': -0.2, 'lips.upper': 0.2 }) });
    s = historyReducer(s, { type: 'undo' });
    // The user only wanted to abandon B; they expect to be looking at A again.
    expect(currentDoc(s).params).toEqual(A.params);
  });

  it('Reset all is a single undoable step (so no confirm dialog is strictly required)', () => {
    let s = initHistory();
    s = historyReducer(s, { type: 'commit', doc: doc({ 'nose.width': -0.4, 'eyes.size': 0.3 }) });
    s = historyReducer(s, { type: 'commit', doc: emptyDoc() });
    expect(canUndo(s)).toBe(true);
    s = historyReducer(s, { type: 'undo' });
    expect(currentDoc(s).params).toEqual({ 'nose.width': -0.4, 'eyes.size': 0.3 });
  });
});
