/**
 * Animated canonical face-mesh wireframe on a 2D canvas (processing / loading visual).
 * Slow head sway + a gold scan line that lights up the edges it passes. Cheap: ~1.4k lines
 * stroked in a handful of batched paths per frame.
 */
import { useEffect, useRef } from 'react';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES, VERTEX_COUNT } from '../data/canonicalFace';
import { useReducedMotion } from './hooks';

let edgeCache: Uint16Array | null = null;
function uniqueEdges(): Uint16Array {
  if (edgeCache) return edgeCache;
  const seen = new Set<number>();
  const out: number[] = [];
  const add = (a: number, b: number) => {
    const k = a < b ? a * VERTEX_COUNT + b : b * VERTEX_COUNT + a;
    if (!seen.has(k)) { seen.add(k); out.push(a, b); }
  };
  for (let t = 0; t < CANONICAL_TRIANGLES.length; t += 3) {
    const a = CANONICAL_TRIANGLES[t], b = CANONICAL_TRIANGLES[t + 1], c = CANONICAL_TRIANGLES[t + 2];
    add(a, b); add(b, c); add(c, a);
  }
  edgeCache = Uint16Array.from(out);
  return edgeCache;
}

export function MeshWireframe({ size = 240, progress }: { size?: number; progress?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const reduced = useReducedMotion();
  const progressRef = useRef(progress ?? 0);
  useEffect(() => { progressRef.current = progress ?? 0; }, [progress]);

  useEffect(() => {
    const canvas = ref.current!;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(size * dpr);
    canvas.height = Math.round(size * 1.15 * dpr);
    const W = canvas.width, H = canvas.height;
    const edges = uniqueEdges();
    const n = VERTEX_COUNT;
    const sx = new Float32Array(n), sy = new Float32Array(n), sz = new Float32Array(n);
    const scale = (H / 20.5);
    let raf = 0;
    const t0 = performance.now();

    const draw = (now: number) => {
      const t = (now - t0) / 1000;
      const yaw = reduced ? 0.35 : Math.sin(t * 0.7) * 0.55;
      const pitch = reduced ? 0 : Math.sin(t * 0.43) * 0.08;
      const cy = Math.cos(yaw), syw = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
      for (let i = 0; i < n; i++) {
        const x = CANONICAL_POSITIONS[i * 3], y = CANONICAL_POSITIONS[i * 3 + 1] + 0.3, z = CANONICAL_POSITIONS[i * 3 + 2];
        // Yaw about Y then pitch about X; weak perspective so it reads as 3D.
        const x1 = x * cy + z * syw, z1 = -x * syw + z * cy;
        const y2 = y * cp - z1 * sp, z2 = y * sp + z1 * cp;
        const persp = 30 / (30 - z2);
        sx[i] = W / 2 + x1 * scale * persp;
        sy[i] = H / 2 - y2 * scale * persp;
        sz[i] = z2;
      }
      ctx.clearRect(0, 0, W, H);
      // Scan line sweeps top -> bottom; progress nudges the glow intensity.
      const scanY = reduced ? -1 : ((t * 0.42) % 1.25) * H * 1.0 - H * 0.1;
      const glow = H * 0.07;
      const buckets: Path2D[] = [new Path2D(), new Path2D(), new Path2D()];
      const hot = new Path2D();
      for (let e = 0; e < edges.length; e += 2) {
        const a = edges[e], b = edges[e + 1];
        const z = (sz[a] + sz[b]) / 2;
        const my = (sy[a] + sy[b]) / 2;
        const p = Math.abs(my - scanY) < glow ? hot : buckets[z > 3.5 ? 2 : z > 0 ? 1 : 0];
        p.moveTo(sx[a], sy[a]);
        p.lineTo(sx[b], sy[b]);
      }
      ctx.lineWidth = 1 * dpr;
      ctx.strokeStyle = 'rgba(210,146,138,0.14)'; ctx.stroke(buckets[0]);
      ctx.strokeStyle = 'rgba(210,146,138,0.30)'; ctx.stroke(buckets[1]);
      ctx.strokeStyle = 'rgba(228,186,181,0.55)'; ctx.stroke(buckets[2]);
      ctx.lineWidth = 1.4 * dpr;
      ctx.strokeStyle = `rgba(236,210,160,${0.75 + 0.25 * progressRef.current})`;
      ctx.stroke(hot);
      if (!reduced) {
        const g = ctx.createLinearGradient(0, scanY - glow, 0, scanY + glow);
        g.addColorStop(0, 'rgba(225,188,115,0)');
        g.addColorStop(0.5, 'rgba(225,188,115,0.16)');
        g.addColorStop(1, 'rgba(225,188,115,0)');
        ctx.fillStyle = g;
        ctx.fillRect(0, scanY - glow, W, glow * 2);
        raf = requestAnimationFrame(draw);
      }
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [size, reduced]);

  return <canvas ref={ref} className="mesh-wireframe" style={{ width: size, height: size * 1.15 }} aria-hidden="true" />;
}
