/**
 * Short audio cues for the scan (browser only), so the user knows when to look back at the screen
 * while turning their head. iOS Safari has no vibration API, so sound is the only feedback there.
 *
 *  - tick: an angle was captured
 *  - cue:  a new instruction (turn the other way, chin up, ...)
 *  - done: the scan is complete
 * The AudioContext must be created from a user gesture (call unlockScanSounds() from the Start tap).
 */
let ctx: AudioContext | null = null;
let muted = false;

export function unlockScanSounds(): void {
  try {
    const AC = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AC) return;
    ctx ??= new AC();
    if (ctx.state === 'suspended') void ctx.resume();
  } catch { /* no audio */ }
}

export function setScanSoundsMuted(m: boolean): void { muted = m; }
export function scanSoundsMuted(): boolean { return muted; }

function tone(freq: number, start: number, dur: number, gain = 0.18, type: OscillatorType = 'sine'): void {
  if (!ctx || muted) return;
  const t0 = ctx.currentTime + start;
  const osc = ctx.createOscillator(), g = ctx.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(freq, t0);
  g.gain.setValueAtTime(0.0001, t0);
  g.gain.exponentialRampToValueAtTime(gain, t0 + 0.012);
  g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
  osc.connect(g).connect(ctx.destination);
  osc.start(t0);
  osc.stop(t0 + dur + 0.02);
}

/** An angle was captured: a short high blip. */
export function playTick(): void { tone(1320, 0, 0.07, 0.14); }

/** New instruction: three rising notes, clearly louder than the tick ("look at the screen now"). */
export function playCue(): void { tone(660, 0, 0.12, 0.28); tone(880, 0.12, 0.12, 0.28); tone(1175, 0.24, 0.2, 0.3); }

/** Scan complete: a bright three-note chime. */
export function playDone(): void { tone(784, 0, 0.18); tone(988, 0.12, 0.18); tone(1319, 0.24, 0.32, 0.2); }

/** A problem appeared (too dark, too far, ...): two low falling notes, easy to tell from the rising cue. */
export function playProblem(): void { tone(420, 0, 0.16, 0.26, 'triangle'); tone(300, 0.17, 0.22, 0.26, 'triangle'); }

let voiceOn = true;
export function setScanVoice(on: boolean): void { voiceOn = on; if (!on) stopSpeaking(); }
export function scanVoiceOn(): boolean { return voiceOn; }
export function stopSpeaking(): void { try { window.speechSynthesis?.cancel(); } catch { /* none */ } }

/** Speaks an instruction aloud (the device's own voice, nothing is sent anywhere), so the user can follow it without looking at the screen. */
export function speak(text: string, lang: 'en' | 'th'): void {
  if (!voiceOn || muted) return;
  try {
    const s = window.speechSynthesis;
    if (!s || typeof SpeechSynthesisUtterance === 'undefined') return;
    s.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = lang === 'th' ? 'th-TH' : 'en-US';
    u.rate = 1.02; u.volume = 1;
    s.speak(u);
  } catch { /* no speech */ }
}
