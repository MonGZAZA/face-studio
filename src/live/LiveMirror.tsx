/**
 * Live mirror: the front camera with the planned edits applied to the live face (a camera filter
 * made from the person's own plan). Tracking = the scan's MediaPipe face landmarker in VIDEO mode,
 * smoothed with a One Euro filter; the warp = computeLiveWarp (rigid-point pose fit, perspective,
 * shading from the 3D model); drawing = a tiny WebGL program (the frame as a full quad, then the warp
 * mesh sampling the same frame, multiplied by the shading ratio, with hands / hair / glasses left
 * unwarped via a segmentation mask). Nothing is recorded or uploaded.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { acquireVideo, detectVideoFrame, unpackResult } from '../scan/detector';
import { tr } from '../i18n';
import { computeLiveWarp } from './liveWarp';
import { OneEuroVector } from './oneEuro';
import { OcclusionTracker } from './occlusion';
import { vertexNormals, type Light } from './shading';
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
in vec2 aDst; in vec2 aSrc; in float aShade; in float aFace;
uniform vec2 uSize; out vec2 vUv; out vec2 vDstUv; out float vShade; out float vFace;
void main() {
  vUv = aSrc / uSize; vDstUv = aDst / uSize; vShade = aShade; vFace = aFace;
  vec2 p = aDst / uSize * 2.0 - 1.0; gl_Position = vec4(p.x, -p.y, 0.0, 1.0);
}`;
// Warped colour x shading ratio; where the occlusion mask says a hand / hair / glasses covers the
// face, show the frame unwarped and unshaded instead (only inside the face: vFace).
const FS = `#version 300 es
precision mediump float;
in vec2 vUv; in vec2 vDstUv; in float vShade; in float vFace;
uniform sampler2D uTex; uniform sampler2D uMask; uniform float uUseMask; out vec4 o;
void main() {
  vec3 warped = texture(uTex, vUv).rgb * vShade;
  float occ = uUseMask * vFace * smoothstep(0.35, 0.75, texture(uMask, vDstUv).r);
  vec3 orig = texture(uTex, vDstUv).rgb;
  o = vec4(mix(warped, orig, occ), 1.0);
}`;

interface DrawWarp {
  vertexCount: number; srcX: Float64Array; srcY: Float64Array; dstX: Float64Array; dstY: Float64Array;
  bandTris: Uint32Array; faceTris: Uint32Array; shade: Float32Array; faceWeight: Float32Array;
}
interface Mask { data: Uint8Array; width: number; height: number }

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
  const mkTex = () => {
    const t = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  };
  const tex = mkTex(), maskTex = mkTex();
  const bufs = { dst: gl.createBuffer()!, src: gl.createBuffer()!, shade: gl.createBuffer()!, face: gl.createBuffer()! };
  const idxBuf = gl.createBuffer()!;
  const vao = gl.createVertexArray()!;
  gl.bindVertexArray(vao);
  const attr = (b: WebGLBuffer, name: string, size: number) => {
    const l = gl.getAttribLocation(prog, name);
    if (l < 0) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, size, gl.FLOAT, false, 0, 0);
  };
  attr(bufs.dst, 'aDst', 2); attr(bufs.src, 'aSrc', 2); attr(bufs.shade, 'aShade', 1); attr(bufs.face, 'aFace', 1);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
  const uSize = gl.getUniformLocation(prog, 'uSize'), uTex = gl.getUniformLocation(prog, 'uTex');
  const uMask = gl.getUniformLocation(prog, 'uMask'), uUseMask = gl.getUniformLocation(prog, 'uUseMask');
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

  let dst = new Float32Array(0), src = new Float32Array(0), shade = new Float32Array(0), face = new Float32Array(0);
  let maskSize = '';
  return {
    draw(video: HTMLVideoElement, w: number, h: number, warp: DrawWarp | null, mask: Mask | null) {
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      gl.viewport(0, 0, w, h);
      gl.useProgram(prog); gl.bindVertexArray(vao);
      gl.uniform2f(uSize, w, h);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
      gl.uniform1i(uTex, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, maskTex);
      if (mask) {
        const size = `${mask.width}x${mask.height}`;
        if (size !== maskSize) { gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, mask.width, mask.height, 0, gl.RED, gl.UNSIGNED_BYTE, mask.data); maskSize = size; }
        else gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, mask.width, mask.height, gl.RED, gl.UNSIGNED_BYTE, mask.data);
      }
      gl.uniform1i(uMask, 1);
      gl.uniform1f(uUseMask, mask ? 1 : 0);
      // Full frame quad (+ warp mesh) in one vertex buffer.
      const V = warp ? warp.vertexCount : 0;
      const total = 4 + V;
      if (dst.length < total * 2) { dst = new Float32Array(total * 2); src = new Float32Array(total * 2); shade = new Float32Array(total); face = new Float32Array(total); }
      const quad = [0, 0, w, 0, w, h, 0, h];
      for (let i = 0; i < 8; i++) { dst[i] = quad[i]; src[i] = quad[i]; }
      for (let i = 0; i < 4; i++) { shade[i] = 1; face[i] = 0; }
      for (let i = 0; i < V; i++) {
        dst[8 + i * 2] = warp!.dstX[i]; dst[8 + i * 2 + 1] = warp!.dstY[i];
        src[8 + i * 2] = warp!.srcX[i]; src[8 + i * 2 + 1] = warp!.srcY[i];
        shade[4 + i] = warp!.shade[i]; face[4 + i] = warp!.faceWeight[i];
      }
      const up = (b: WebGLBuffer, a: Float32Array, n: number) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, a.subarray(0, n), gl.STREAM_DRAW); };
      up(bufs.dst, dst, total * 2); up(bufs.src, src, total * 2); up(bufs.shade, shade, total); up(bufs.face, face, total);
      const nB = warp ? warp.bandTris.length : 0, nF = warp ? warp.faceTris.length : 0;
      const idx = new Uint32Array(6 + nB + nF);
      idx.set([0, 1, 2, 0, 2, 3]);
      if (warp) {
        for (let i = 0; i < nB; i++) idx[6 + i] = warp.bandTris[i] + 4;
        for (let i = 0; i < nF; i++) idx[6 + nB + i] = warp.faceTris[i] + 4;
      }
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STREAM_DRAW);
      gl.drawElements(gl.TRIANGLES, idx.length, gl.UNSIGNED_INT, 0);
    },
    dispose() { gl.deleteTexture(tex); gl.deleteTexture(maskTex); gl.deleteProgram(prog); gl.getExtension('WEBGL_lose_context')?.loseContext(); },
  };
}

/** Small CPU copy of the frame for reading skin brightness (shading light fit). */
function makeLumSampler() {
  const c = document.createElement('canvas');
  const ctx = c.getContext('2d', { willReadFrequently: true });
  let data: Uint8ClampedArray | null = null, sw = 0, sh = 0, scale = 1;
  return {
    update(video: HTMLVideoElement, w: number, h: number) {
      if (!ctx) return;
      sw = 192; sh = Math.max(2, Math.round((192 * h) / w)); scale = sw / w;
      if (c.width !== sw || c.height !== sh) { c.width = sw; c.height = sh; }
      ctx.drawImage(video, 0, 0, sw, sh);
      data = ctx.getImageData(0, 0, sw, sh).data;
    },
    /** Mean luma (0..1) of a 3x3 patch at frame pixel (x, y). */
    sample(x: number, y: number): number {
      if (!data) return 0;
      const cx = Math.round(x * scale), cy = Math.round(y * scale);
      let s = 0, n = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const px = Math.min(sw - 1, Math.max(0, cx + dx)), py = Math.min(sh - 1, Math.max(0, cy + dy));
        const i = (py * sw + px) * 4;
        s += 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]; n++;
      }
      return s / n / 255;
    },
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
  const nBase = useMemo(() => vertexNormals(base, triangles, 468), [base, triangles]);
  const nEdit = useMemo(() => vertexNormals(edited, triangles, 468), [edited, triangles]);
  const nEditRef = useRef(nEdit);
  nEditRef.current = nEdit;

  useEffect(() => {
    let stream: MediaStream | null = null;
    let raf = 0, alive = true;
    let gl: ReturnType<typeof makeGl> = null;
    const euro = new OneEuroVector(1.2, 0.02);
    const lum = makeLumSampler();
    const occ = new OcclusionTracker();
    let light: Light | null = null;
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
        void occ.load(); // the hands / hair mask arrives a moment later; the mirror works without it
        const tick = () => {
          if (!alive) return;
          raf = requestAnimationFrame(tick);
          const w = video.videoWidth, h = video.videoHeight;
          if (!w || !h || video.readyState < 2) return;
          const now = performance.now();
          const { landmarks } = unpackResult(detectVideoFrame(video, now));
          let warp = null;
          if (landmarks && landmarks.length >= 468 * 3) {
            if (missed > 5) euro.reset(); // the face came back: do not glide in from where it was
            missed = 0;
            const smooth = euro.filter(landmarks, now, w);
            strength += ((beforeRef.current ? 0 : 1) - strength) * 0.25;
            lum.update(video, w, h);
            occ.update(video, now);
            warp = computeLiveWarp(base, editedRef.current, smooth, w, h, triangles, {
              strength,
              shading: { nBase, nEdit: nEditRef.current, sampleLum: lum.sample, prevLight: light },
            });
            light = warp.light;
            if (import.meta.env.DEV) {
              let maxShade = 0;
              for (const v of warp.shade) maxShade = Math.max(maxShade, Math.abs(v - 1));
              (window as unknown as { __live?: unknown }).__live = { maxShiftPx: warp.maxShiftPx, rmsPx: warp.rmsPx, strength, w, h, light, maxShade, mask: !!occ.mask, maskFailed: occ.failed };
            }
            setStage((s) => (s === 'noface' ? 'live' : s));
          } else if (++missed > 15) setStage((s) => (s === 'live' ? 'noface' : s));
          gl!.draw(video, w, h, warp, warp ? occ.mask : null);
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
      occ.dispose();
    };
  }, [base, triangles, nBase]);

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
