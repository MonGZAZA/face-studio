/**
 * Virtual-head scan test: runs the REAL scan flow end to end on a PC with no phone.
 *
 * It renders the person's scanned 3D face on a canvas, turns it like a person following the scan prompts
 * (frontal hold, left, right, chin up, chin down, "Too fast" -> pause) and feeds that canvas to the app as the
 * camera. MediaPipe then tracks a genuinely turning head, so the capture controller, reconstruction, profile
 * fit and studio all run for real. Measured mapping: tracker yaw = -0.8 x viewer yaw, tracker pitch = -0.85 x
 * viewer pitch (the tracker reads the CG head slightly smaller and mirrored).
 *
 * Use (dev server running, a model captured by `npm run dev:phone` in .dev-captures):
 *   1. Open http://127.0.0.1:5174/ in a browser (the Claude browser pane works).
 *   2. Paste this whole file into the console (or run it with the browser tool), wait ~30 s.
 *   3. The scan completes by itself; afterwards `window.__model` is the rebuilt face and `window.__log` holds
 *      the prompts with timestamps. A "Preparing face tracking..." line in the log means tracking stalled.
 */
(async () => {
  window.requestAnimationFrame = (cb) => setTimeout(() => cb(performance.now()), 16); // a hidden pane pauses rAF
  window.cancelAnimationFrame = (id) => clearTimeout(id);
  // The model to turn: window.__model when the studio is open with a sample face (nothing leaves the page), else the last dev capture.
  let model = window.__model;
  if (!model) {
    history.replaceState(null, '', '/?devModel=latest');
    const { loadDevModel } = await import('/src/devCapture.ts');
    model = await loadDevModel();
  }
  const { FaceViewer } = await import('/src/studio/FaceViewer.ts');
  const host = document.createElement('div');
  Object.assign(host.style, { position: 'fixed', left: '-9999px', top: '0', width: '720px', height: '960px' });
  document.body.appendChild(host);
  const v = new FaceViewer(host, { reducedMotion: true });
  v.setModel(model); v.setHeadVisible(true); v.turntable = false;
  window.__cam = v;

  const T0 = performance.now();
  const S = { yawT: 0, pitchT: 0, goalYaw: 0, goalPitch: 0, speedYaw: 10, speedPitch: 8, hold: 0 };
  window.__person = S; window.__log = [];
  let lastPrompt = '';
  const promptNow = () => (document.querySelector('.scan-prompt__text')?.textContent || '').trim();
  const decide = (p) => {
    if (/too fast/i.test(p)) { S.hold = performance.now() + 1500; return; }
    if (/Fit your face|Center your face|Move back|We can.t see|Only one face/i.test(p)) return;
    if (/Look straight|Face the camera|Keep your head upright|Keep your chin level/i.test(p)) { S.goalYaw = 0; S.goalPitch = 0; return; }
    if (/Tilt your chin up|Not quite so far down/i.test(p)) { S.goalYaw = 0; S.goalPitch = 16; return; }
    if (/chin down|Not quite so far up/i.test(p)) { S.goalYaw = 0; S.goalPitch = -16; return; }
    if (/left/i.test(p)) { S.goalYaw = 62; S.goalPitch = 0; return; }
    if (/right/i.test(p)) { S.goalYaw = -62; S.goalPitch = 0; }
  };
  let last = performance.now();
  window.__personTimer = setInterval(() => {
    const now = performance.now(), dt = Math.min(0.1, (now - last) / 1000); last = now;
    const p = promptNow();
    if (p !== lastPrompt) { lastPrompt = p; window.__log.push(`${((now - T0) / 1000).toFixed(1)}s ${p}`); }
    if (p) decide(p);
    if (now >= S.hold) {
      const mv = (c, g, sp) => c + Math.max(-sp * dt, Math.min(sp * dt, g - c));
      S.yawT = mv(S.yawT, S.goalYaw, S.speedYaw); S.pitchT = mv(S.pitchT, S.goalPitch, S.speedPitch);
    }
    v.yaw = v.tYaw = -S.yawT / 0.8; v.pitch = v.tPitch = -S.pitchT / 0.85; v.zoom = v.tZoom = 1;
    v.renderFrame?.();
  }, 33);
  navigator.mediaDevices.getUserMedia = async () => v.canvas.captureStream(30);

  const btn = (re) => [...document.querySelectorAll('button')].find((b) => re.test(b.textContent.trim()));
  btn(/^Scan my face$/)?.click();
  await new Promise((r) => setTimeout(r, 500));
  btn(/^Start scan$/)?.click();
})();
