/**
 * Live mirror: the front camera with the planned edits applied to the live face (a camera filter
 * made from the person's own plan). Tracking = the scan's MediaPipe face landmarker in VIDEO mode;
 * the warp = computeLiveWarp; drawing = a tiny WebGL program (the frame as a full quad, then the warp
 * mesh sampling the same frame). Nothing is recorded or uploaded.
 */
import { useEffect, useRef, useState } from 'react';
import { acquireVideo, detectVideoFrame, unpackResult } from '../scan/detector';
import { tr } from '../i18n';
import { computeLiveWarp } from './liveWarp';
import { IconClose } from '../ui/icons';
import './live.css';

interface Props {
  base: Float32Array;
  edited: Float32Array;
  triangles: Uint16Array | Uint32Array;
  onClose: () => void;
}

type Stage = 'starting' | 'loading' | 'live' | 'noface' | 'error';

const VS = `#version 300 es
in vec2 aDst; in vec2 aSrc; uniform vec2 uSize; out vec2 vUv;
void main() { vUv = aSrc / uSize; vec2 p = aDst / uSize * 2.0 - 1.0; gl_Position = vec4(p.x, -p.y, 0.0, 1.0); }`;
const FS = `#version 300 es
precision mediump float; in vec2 vUv; uniform sampler2D uTex; out vec4 o;
void main() { o = texture(uTex, vUv); }`;

function makeGl(canvas: HTMLCanvasElement) {
  const gl = canvas.getContext('webgl2', { premultipliedAlpha: false, preserveDrawingBuffer: import.meta.env.DEV });
  if (!gl) return null;
  const sh = (type: number, src: string) => {
    const s = gl.createShader(type)!; gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? 'shader');
    return s;
  };
  const prog = gl.createProgram()!;
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog) ?? 'link');
  const tex = gl.createTexture()!;
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const dstBuf = gl.createBuffer()!, srcBuf = gl.createBuffer()!, idxBuf = gl.createBuffer()!;
  const aDst = gl.getAttribLocation(prog, 'aDst'), aSrc = gl.getAttribLocation(prog, 'aSrc');
  const uSize = gl.getUniformLocation(prog, 'uSize');
  const vao = gl.createVertexArray()!;
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, dstBuf); gl.enableVertexAttribArray(aDst); gl.vertexAttribPointer(aDst, 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, srcBuf); gl.enableVertexAttribArray(aSrc); gl.vertexAttribPointer(aSrc, 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);

  let dst = new Float32Array(0), src = new Float32Array(0);
  return {
    draw(video: HTMLVideoElement, w: number, h: number, warp: { vertexCount: number; srcX: Float64Array; srcY: Float64Array; dstX: Float64Array; dstY: Float64Array; tris: Uint32Array } | null) {
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      gl.viewport(0, 0, w, h);
      gl.useProgram(prog); gl.bindVertexArray(vao);
      gl.uniform2f(uSize, w, h);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
      // Full frame quad (+ warp mesh) in one vertex buffer.
      const V = warp ? warp.vertexCount : 0;
      const total = 4 + V;
      if (dst.length < total * 2) { dst = new Float32Array(total * 2); src = new Float32Array(total * 2); }
      const quad = [0, 0, w, 0, w, h, 0, h];
      for (let i = 0; i < 8; i++) { dst[i] = quad[i]; src[i] = quad[i]; }
      for (let i = 0; i < V; i++) {
        dst[8 + i * 2] = warp!.dstX[i]; dst[8 + i * 2 + 1] = warp!.dstY[i];
        src[8 + i * 2] = warp!.srcX[i]; src[8 + i * 2 + 1] = warp!.srcY[i];
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, dstBuf); gl.bufferData(gl.ARRAY_BUFFER, dst.subarray(0, total * 2), gl.STREAM_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, srcBuf); gl.bufferData(gl.ARRAY_BUFFER, src.subarray(0, total * 2), gl.STREAM_DRAW);
      const nT = warp ? warp.tris.length : 0;
      const idx = new Uint32Array(6 + nT);
      idx.set([0, 1, 2, 0, 2, 3]);
      if (warp) for (let i = 0; i < nT; i++) idx[6 + i] = warp.tris[i] + 4;
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STREAM_DRAW);
      gl.drawElements(gl.TRIANGLES, idx.length, gl.UNSIGNED_INT, 0);
    },
    dispose() { gl.deleteTexture(tex); gl.deleteProgram(prog); gl.getExtension('WEBGL_lose_context')?.loseContext(); },
  };
}

export function LiveMirror({ base, edited, triangles, onClose }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [stage, setStage] = useState<Stage>('starting');
  const [showBefore, setShowBefore] = useState(false);
  const beforeRef = useRef(false);
  beforeRef.current = showBefore;
  const editedRef = useRef(edited);
  editedRef.current = edited;

  useEffect(() => {
    let stream: MediaStream | null = null;
    let raf = 0, alive = true;
    let gl: ReturnType<typeof makeGl> = null;
    let smooth: Float32Array | null = null;
    let strength = 1; // eased toward 0 / 1 for hold-to-compare
    let missed = 0;
    (async () => {
      try {
        const model = acquireVideo();
        stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } } });
        if (!alive) return;
        const video = videoRef.current!;
        video.srcObject = stream;
        await video.play();
        setStage('loading');
        await model;
        if (!alive) return;
        gl = makeGl(canvasRef.current!);
        if (!gl) { setStage('error'); return; }
        setStage('live');
        const tick = () => {
          if (!alive) return;
          raf = requestAnimationFrame(tick);
          const w = video.videoWidth, h = video.videoHeight;
          if (!w || !h || video.readyState < 2) return;
          const { landmarks } = unpackResult(detectVideoFrame(video, performance.now()));
          let warp = null;
          if (landmarks && landmarks.length >= 468 * 3) {
            missed = 0;
            // Adaptive smoothing: steady when still (no shimmer), immediate when moving (no lag).
            if (!smooth || smooth.length !== landmarks.length) smooth = Float32Array.from(landmarks);
            else {
              let motion = 0;
              for (let i = 0; i < 468; i++) motion += Math.hypot((landmarks[i * 3] - smooth[i * 3]) * w, (landmarks[i * 3 + 1] - smooth[i * 3 + 1]) * h);
              motion /= 468;
              const a = Math.min(1, Math.max(0.35, motion / 4));
              for (let i = 0; i < landmarks.length; i++) smooth[i] += (landmarks[i] - smooth[i]) * a;
            }
            strength += ((beforeRef.current ? 0 : 1) - strength) * 0.25;
            warp = computeLiveWarp(base, editedRef.current, smooth, w, h, triangles, strength);
            if (import.meta.env.DEV) (window as unknown as { __live?: unknown }).__live = { maxShiftPx: warp.maxShiftPx, rmsPx: warp.rmsPx, strength, w, h };
            setStage((s) => (s === 'noface' ? 'live' : s));
          } else if (++missed > 15) setStage((s) => (s === 'live' ? 'noface' : s));
          gl!.draw(video, w, h, warp);
        };
        tick();
      } catch (err) {
        console.error('[live] camera', err);
        if (alive) setStage('error');
      }
    })();
    return () => {
      alive = false;
      cancelAnimationFrame(raf);
      stream?.getTracks().forEach((t) => t.stop());
      gl?.dispose();
    };
  }, [base, triangles]);

  const hint = stage === 'starting' ? tr('Starting camera…')
    : stage === 'loading' ? tr('Loading face tracking…')
    : stage === 'noface' ? tr('Look at the camera')
    : stage === 'error' ? tr('Camera unavailable')
    : showBefore ? tr('Before') : tr('Your plan, live');

  return (
    <div className="live-mirror" role="dialog" aria-label={tr('Live mirror')}>
      <video ref={videoRef} className="live-mirror__video" playsInline muted />
      <canvas ref={canvasRef} className="live-mirror__canvas" />
      <div className="live-mirror__top">
        <span className="live-mirror__hint" aria-live="polite">{hint}</span>
        <button type="button" className="icon-btn" onClick={onClose} aria-label={tr('Close')}><IconClose /></button>
      </div>
      {(stage === 'live' || stage === 'noface') && (
        <div className="live-mirror__bottom">
          <button type="button" className="btn btn-secondary live-mirror__hold"
            onPointerDown={() => setShowBefore(true)} onPointerUp={() => setShowBefore(false)}
            onPointerLeave={() => setShowBefore(false)} onPointerCancel={() => setShowBefore(false)}
            onContextMenu={(e) => e.preventDefault()}>
            {tr('Hold to see before')}
          </button>
        </div>
      )}
    </div>
  );
}
