/**
 * Brand-new gallery-lit 3D Sculpture Stage built from scratch with Three.js.
 * - Edge-to-edge warm bone/limestone canvas (no dark box).
 * - Smooth face-only mesh (zero procedural hair).
 * - Flattering 3-point museum lighting + soft Plaster / True Photo / Wire modes.
 * - Damped orbit + animated camera glides + projected on-model pins + live caliper overlay.
 */
import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import type { FaceModel } from '../core/types';
import {
  MEASUREMENT_PINS,
  type CaliperSpan,
  type CameraPreset,
  type ExploreTabId,
} from './measurements';

export type SurfaceMode = 'plaster' | 'photo' | 'wire';

interface ProjectedPin {
  id: Exclude<ExploreTabId, 'quality'>;
  x: number;
  y: number;
  visible: boolean;
  badge: string;
  label: string;
}

interface ProjectedLine {
  x1: number; y1: number;
  x2: number; y2: number;
  mx: number; my: number;
  label: string;
  visible: boolean;
}

const PRESET_ANGLES: Record<CameraPreset, { yaw: number; pitch: number; distMul: number }> = {
  front: { yaw: 0, pitch: 0.03, distMul: 1.0 },
  left: { yaw: 0.56, pitch: 0.04, distMul: 1.02 },
  right: { yaw: -0.56, pitch: 0.04, distMul: 1.02 },
  profile: { yaw: 1.24, pitch: 0.02, distMul: 0.96 },
  profileRight: { yaw: -1.24, pitch: 0.02, distMul: 0.96 },
  base: { yaw: 0, pitch: -0.78, distMul: 1.05 },
};

function createTextureFromImage(model: FaceModel): THREE.DataTexture {
  const { width, height, data } = model.texture;
  const tex = new THREE.DataTexture(new Uint8Array(data), width, height, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.flipY = true;
  tex.needsUpdate = true;
  return tex;
}

function projectPoint(
  positions: Float32Array,
  idx: number,
  camera: THREE.PerspectiveCamera,
  w: number,
  h: number,
  out: THREE.Vector3,
): { x: number; y: number; visible: boolean } {
  out.set(positions[idx * 3], positions[idx * 3 + 1], positions[idx * 3 + 2]);
  out.project(camera);
  return {
    x: (out.x * 0.5 + 0.5) * w,
    y: (-out.y * 0.5 + 0.5) * h,
    visible: out.z >= -1 && out.z <= 1,
  };
}

export function SculptureStage({
  model,
  surface,
  cameraPreset,
  activeTab,
  caliper,
  th,
  onSelectPin,
}: {
  model: FaceModel;
  surface: SurfaceMode;
  cameraPreset: CameraPreset;
  activeTab: ExploreTabId;
  caliper: CaliperSpan | null;
  th: boolean;
  onSelectPin(id: Exclude<ExploreTabId, 'quality'>): void;
}) {
  const hostRef = useRef<HTMLDivElement>(null);
  const [pins, setPins] = useState<ProjectedPin[]>([]);
  const [lines, setLines] = useState<ProjectedLine[]>([]);
  const [hintVisible, setHintVisible] = useState(true);
  const [webglError, setWebglError] = useState(false);

  const targetRef = useRef({ yaw: 0, pitch: 0.03, dist: 34 });
  const currentRef = useRef({ yaw: 0, pitch: 0.03, dist: 34 });
  const baseDistRef = useRef(34);
  const surfaceRef = useRef(surface);
  surfaceRef.current = surface;
  const caliperRef = useRef(caliper);
  caliperRef.current = caliper;
  const thRef = useRef(th);
  thRef.current = th;
  const interactedRef = useRef(false);

  // Smooth camera glide when the selected preset changes.
  useEffect(() => {
    const p = PRESET_ANGLES[cameraPreset];
    targetRef.current = {
      yaw: p.yaw,
      pitch: p.pitch,
      dist: baseDistRef.current * p.distMul,
    };
  }, [cameraPreset]);

  useEffect(() => {
    const container = hostRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
    } catch {
      setWebglError(true);
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x000000, 0);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.06;
    renderer.domElement.className = 'sculpture-canvas';
    renderer.domElement.setAttribute('aria-label', thRef.current ? 'โมเดลใบหน้า 3 มิติ' : 'Interactive 3D portrait');
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(32, 1, 0.5, 200);

    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTarget = pmrem.fromScene(new RoomEnvironment(), 0.05);
    scene.environment = envTarget.texture;
    scene.environmentIntensity = 0.38;

    // Sculptural warm museum gallery 3-point lighting with richer key-to-fill relief.
    const hemi = new THREE.HemisphereLight(0xfffdf8, 0xc8bfb0, 0.78);
    const key = new THREE.DirectionalLight(0xfff7ea, 1.78);
    key.position.set(-40, 44, 34);
    const fill = new THREE.DirectionalLight(0xefe9dd, 0.42);
    fill.position.set(42, 8, 28);
    const rim = new THREE.DirectionalLight(0xf5f0e6, 0.96);
    rim.position.set(18, 28, -44);
    scene.add(hemi, key, fill, rim);

    // Build face geometry (clean face only — zero hair/skull shell).
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(model.positions), 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(model.uvs), 2));
    geo.setIndex(new THREE.BufferAttribute(new Uint32Array(model.triangles), 1));
    geo.computeVertexNormals();
    geo.computeBoundingBox();

    const box = geo.boundingBox!;
    const center = new THREE.Vector3();
    const size = new THREE.Vector3();
    box.getCenter(center);
    box.getSize(size);
    const maxDim = Math.max(size.x, size.y, size.z, 12);
    const computeFitDist = (aspect: number) => {
      const portraitScale = aspect < 1 ? 1 / Math.max(0.46, aspect * 0.88) : 1.0;
      return maxDim * 2.95 * portraitScale;
    };
    const initAspect = Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight);
    const fitDist = computeFitDist(initAspect);
    baseDistRef.current = fitDist;
    targetRef.current = { yaw: PRESET_ANGLES[cameraPreset].yaw, pitch: PRESET_ANGLES[cameraPreset].pitch, dist: fitDist };
    currentRef.current = { ...targetRef.current };

    const photoTex = createTextureFromImage(model);
    const plasterMat = new THREE.MeshStandardMaterial({
      color: 0xe4ddd0,
      roughness: 0.68,
      metalness: 0.0,
      envMapIntensity: 0.28,
      side: THREE.FrontSide,
    });
    const photoMat = new THREE.MeshPhysicalMaterial({
      map: photoTex,
      roughness: 0.56,
      metalness: 0.0,
      sheen: 0.16,
      sheenRoughness: 0.7,
      sheenColor: new THREE.Color(0xffdfd0),
      envMapIntensity: 0.35,
      side: THREE.FrontSide,
    });
    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x1c4d3e,
      wireframe: true,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
    });

    const mesh = new THREE.Mesh(geo, plasterMat);
    const wireMesh = new THREE.Mesh(geo, wireMat);
    wireMesh.visible = false;
    scene.add(mesh, wireMesh);

    const resize = () => {
      const w = Math.max(1, container.clientWidth);
      const h = Math.max(1, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
      const nextBase = computeFitDist(camera.aspect);
      baseDistRef.current = nextBase;
      targetRef.current.dist = nextBase * PRESET_ANGLES[cameraPreset].distMul;
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(container);

    // Damped pointer orbit & wheel zoom.
    let dragging = false;
    let lastX = 0;
    let lastY = 0;
    const onPointerDown = (e: PointerEvent) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
      renderer.domElement.setPointerCapture(e.pointerId);
      if (!interactedRef.current) {
        interactedRef.current = true;
        setHintVisible(false);
      }
    };
    const onPointerMove = (e: PointerEvent) => {
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      targetRef.current.yaw = Math.max(-1.45, Math.min(1.45, targetRef.current.yaw - dx * 0.0075));
      targetRef.current.pitch = Math.max(-0.85, Math.min(0.65, targetRef.current.pitch + dy * 0.0065));
    };
    const onPointerUp = (e: PointerEvent) => {
      dragging = false;
      if (renderer.domElement.hasPointerCapture(e.pointerId)) {
        renderer.domElement.releasePointerCapture(e.pointerId);
      }
    };
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const next = targetRef.current.dist * (1 + e.deltaY * 0.0011);
      targetRef.current.dist = Math.max(baseDistRef.current * 0.55, Math.min(baseDistRef.current * 1.65, next));
      if (!interactedRef.current) {
        interactedRef.current = true;
        setHintVisible(false);
      }
    };
    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerup', onPointerUp);
    renderer.domElement.addEventListener('pointercancel', onPointerUp);
    renderer.domElement.addEventListener('wheel', onWheel, { passive: false });

    let rafId = 0;
    const tmp = new THREE.Vector3();
    let frameTick = 0;

    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const cur = currentRef.current;
      const tgt = targetRef.current;
      cur.yaw += (tgt.yaw - cur.yaw) * 0.1;
      cur.pitch += (tgt.pitch - cur.pitch) * 0.1;
      cur.dist += (tgt.dist - cur.dist) * 0.1;

      const cp = Math.cos(cur.pitch);
      camera.position.set(
        center.x + Math.sin(cur.yaw) * cp * cur.dist,
        center.y + Math.sin(cur.pitch) * cur.dist,
        center.z + Math.cos(cur.yaw) * cp * cur.dist,
      );
      camera.lookAt(center.x, center.y - size.y * 0.24, center.z);

      const sm = surfaceRef.current;
      mesh.material = sm === 'photo' ? photoMat : plasterMat;
      wireMesh.visible = sm === 'wire';

      renderer.render(scene, camera);

      // Update projected pins & caliper lines smoothly (~30Hz max for crisp DOM perf).
      frameTick++;
      if (frameTick % 2 === 0) {
        const w = container.clientWidth;
        const h = container.clientHeight;
        const nextPins: ProjectedPin[] = MEASUREMENT_PINS.map((pin) => {
          const pt = projectPoint(model.positions, pin.vertexIndex, camera, w, h, tmp);
          return {
            id: pin.id,
            x: pt.x,
            y: pt.y,
            visible: pt.visible,
            badge: pin.badge,
            label: thRef.current ? pin.labelTh : pin.labelEn,
          };
        });
        setPins(nextPins);

        const cal = caliperRef.current;
        const nextLines: ProjectedLine[] = [];
        if (cal) {
          const p1 = projectPoint(model.positions, cal.a, camera, w, h, tmp);
          const p2 = projectPoint(model.positions, cal.b, camera, w, h, tmp);
          nextLines.push({
            x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y,
            mx: (p1.x + p2.x) * 0.5, my: (p1.y + p2.y) * 0.5 - 12,
            label: cal.label,
            visible: p1.visible && p2.visible,
          });
          if (cal.secondary) {
            const s1 = projectPoint(model.positions, cal.secondary.a, camera, w, h, tmp);
            const s2 = projectPoint(model.positions, cal.secondary.b, camera, w, h, tmp);
            const isVerticalish = Math.abs(s2.y - s1.y) > Math.abs(s2.x - s1.x) * 0.6;
            nextLines.push({
              x1: s1.x, y1: s1.y, x2: s2.x, y2: s2.y,
              mx: (s1.x + s2.x) * 0.5 + (isVerticalish ? -38 : 0),
              my: (s1.y + s2.y) * 0.5 + (isVerticalish ? 10 : 18),
              label: cal.secondary.label,
              visible: s1.visible && s2.visible,
            });
          }
        }
        setLines(nextLines);
      }
    };
    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('pointercancel', onPointerUp);
      renderer.domElement.removeEventListener('wheel', onWheel);
      geo.dispose();
      photoTex.dispose();
      plasterMat.dispose();
      photoMat.dispose();
      wireMat.dispose();
      envTarget.dispose();
      pmrem.dispose();
      renderer.dispose();
    };
  // Rebuild Three.js scene only when the face model itself changes.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model]);

  if (webglError) {
    return (
      <div className="sculpture-fallback">
        <p>{th ? 'เบราว์เซอร์นี้ไม่รองรับการแสดงผล 3 มิติ (WebGL)' : '3D preview requires WebGL on this browser.'}</p>
      </div>
    );
  }

  return (
    <div className="sculpture-stage">
      <div className="sculpture-host" ref={hostRef} />

      {/* Crisp projected 3D caliper lines & millimeter tags */}
      <svg className="caliper-layer" aria-hidden="true">
        {lines.map((ln, idx) => ln.visible && (
          <g key={idx}>
            <line
              x1={ln.x1} y1={ln.y1} x2={ln.x2} y2={ln.y2}
              className={idx === 0 ? 'caliper-stroke' : 'caliper-stroke is-secondary'}
            />
            <circle cx={ln.x1} cy={ln.y1} r="3.5" className={idx === 0 ? 'caliper-end' : 'caliper-end is-secondary'} />
            <circle cx={ln.x2} cy={ln.y2} r="3.5" className={idx === 0 ? 'caliper-end' : 'caliper-end is-secondary'} />
            <g transform={`translate(${ln.mx}, ${ln.my})`}>
              <rect x="-34" y="-11" width="68" height="22" rx="11" className="caliper-tag-bg" />
              <text textAnchor="middle" dominantBaseline="central" className="caliper-tag-text">
                {ln.label}
              </text>
            </g>
          </g>
        ))}
      </svg>

      {/* Interactive on-model pins directly over eyes & nose */}
      <div className="pin-layer" aria-label={th ? 'จุดวัดบนโมเดล 3 มิติ' : 'Interactive measurement pins'}>
        {pins.map((pin) => pin.visible && (
          <button
            key={pin.id}
            type="button"
            className={`model-pin${activeTab === pin.id ? ' is-active' : ''}`}
            style={{ left: `${pin.x}px`, top: `${pin.y}px` }}
            onClick={() => {
              setHintVisible(false);
              onSelectPin(pin.id);
            }}
            aria-label={pin.label}
            title={pin.label}
          >
            <span>{pin.badge}</span>
          </button>
        ))}
      </div>

      {hintVisible && (
        <div className="stage-hint" aria-hidden="true">
          {th ? 'ลากเพื่อหมุน · แตะจุดตัวเลขเพื่อวัดระยะ' : 'Drag to orbit · Tap a pin to measure'}
        </div>
      )}
    </div>
  );
}
