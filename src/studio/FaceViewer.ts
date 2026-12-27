/**
 * FaceViewer: browser-only three.js renderer for a FaceModel.
 *
 * - Geometry: the canonical 468-vertex mesh, refined once with Phong-tessellation midpoints
 *   (see meshUtils) so silhouettes look smooth. Normals recomputed on every position update.
 * - Edge: per-vertex alpha (RGBA vertex colour) fades to 0 at the silhouette loop so the face
 *   doesn't look like a cut-out mask.
 * - Look: MeshStandardMaterial + soft studio rig (hemisphere, key, fill, rim, dim room env),
 *   ACES tone mapping. The vignette background is CSS on the container (renderer is alpha).
 * - Mouse: hover highlights a feature, left-drag on the face sculpts it (onSculpt*), right-drag
 *   orbits, middle / Shift-drag pans, wheel zooms.
 * - Camera: custom damped orbit (one-finger drag, pinch / wheel zoom, double-tap reset, idle
 *   turntable until the first touch). Renders on demand only, to save battery.
 */
import { ensureCanvasFonts } from '../ui/canvasFonts';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import type { FaceModel } from '../core/types';
import type { RGBAImage } from '../core/image';
import { BOUNDARY_LOOPS } from '../data/canonicalFace';
import {
  buildRefinePlan, computeNormals, refinePositions, refineLinear, sourceVertices,
  distanceToLoop, edgeFade, bounds, flipRowsOpaque, heatColor, faceOnlyFade, type RefinePlan,
} from './meshUtils';
import { VIEW_ANGLES, type ViewName } from './featureViews';
import { LM } from '../core/landmarks';
import { measureOverlay } from '../analysis/metrics';
import { buildHead, N_LAT as HEAD_N_LAT, N_LON as HEAD_N_LON, type HeadRig, type EarGeometry, type HairStyle } from './head';
import { fitHair, type HairFit, type HairFitView } from './hairFit';

export interface FaceViewerOptions {
  /** Single tap (no drag) on the canvas, in client coordinates. */
  onTap?: (clientX: number, clientY: number) => void;
  /** First time the user touches / zooms the viewer (turntable stops). */
  onInteract?: () => void;
  reducedMotion?: boolean;
  /** Mouse only: pointer moved over the canvas with no button held (null = left the canvas). */
  onHover?: (clientX: number, clientY: number) => void;
  onHoverEnd?: () => void;
  /**
   * Mouse only: a left-button drag that started on the face. Return false to orbit instead.
   * `vertex` is the base-mesh vertex grabbed.
   */
  onSculptStart?: (vertex: number) => boolean;
  /** Total pointer travel since the drag started, in CSS px (x right, y down). */
  onSculptMove?: (dx: number, dy: number) => void;
  onSculptEnd?: () => void;
}

type DragKind = 'orbit' | 'pan' | 'sculpt-pending' | 'sculpt';
const SCULPT_THRESHOLD_PX = 4;
const PAN_LIMIT_CM = 11;
const HOVER_OPACITY = 0.16;

const YAW_LIMIT = 180;
/** Face-only view: the mask is hollow behind, so don't let it turn past a near-profile. */
const FACE_ONLY_YAW_LIMIT = 85;
const PITCH_LIMIT = 40;
const ZOOM_MIN = 0.8;
const ZOOM_MAX = 2.4;
const FOV = 28;
const DEG = Math.PI / 180;
/** Silhouette fade width; the procedural head behind the face shows through it. */
const EDGE_FADE_CM = 2.2;

/** Background used both by CSS (styles.css .viewer) and the snapshot compositor. */
export function paintViewerBackground(ctx: CanvasRenderingContext2D, w: number, h: number): void {
  const g = ctx.createRadialGradient(w * 0.5, h * 0.42, 0, w * 0.5, h * 0.42, Math.hypot(w, h) * 0.65);
  g.addColorStop(0, '#F2F0EA');
  g.addColorStop(0.65, '#EBE8E0');
  g.addColorStop(1, '#E2DFD6');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);
}

export class FaceViewer {
  readonly canvas: HTMLCanvasElement;

  private readonly container: HTMLElement;
  private readonly opts: FaceViewerOptions;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(FOV, 1, 1, 600);
  private readonly material: THREE.MeshStandardMaterial;
  /** Wet eyes and a soft lip sheen (same texture, glossier surface). Indices 1 and 2 of the mesh material array. */
  private readonly eyeMaterial: THREE.MeshPhysicalMaterial;
  private readonly lipMaterial: THREE.MeshPhysicalMaterial;
  private originalMaterials: THREE.Material[] = [];
  private readonly overlayMaterial: THREE.MeshBasicMaterial;
  private readonly pmrem: THREE.PMREMGenerator;
  private envTarget: THREE.WebGLRenderTarget;
  private readonly raycaster = new THREE.Raycaster();
  private readonly resizeObserver: ResizeObserver;

  // Before/after split: the scanned (original) face is a second mesh drawn in the left part.
  private originalGeometry: THREE.BufferGeometry | null = null;
  /** Scanned (unedited) base positions, kept for resetting the split's left side. */
  private originalBase: Float32Array | null = null;
  private originalMesh: THREE.Mesh | null = null;
  private originalMaterial: THREE.MeshStandardMaterial | null = null;
  private split: number | null = null;
  // Small profile view in the corner (nose / chin work).
  private readonly insetCamera = new THREE.PerspectiveCamera(FOV, 1, 1, 600);
  private insetOn = false;
  private insetLabel: HTMLDivElement | null = null;
  private insetText = 'Profile';

  /** Procedural head (skull shell, hair, ears, neck) around the scanned face, so it reads as a real head. */
  private head: THREE.Group | null = null;
  private headRig: HeadRig | null = null;
  private shellGeo: THREE.BufferGeometry | null = null;
  private hairGeo: THREE.BufferGeometry | null = null;
  private hairTex: THREE.DataTexture | null = null;
  private densityTex: THREE.DataTexture | null = null;
  private photoHairTex: THREE.DataTexture | null = null;
  private skinHeadTex: THREE.DataTexture | null = null;
  /** Stacked strand layers for short / tied hair (positions refreshed with the head). */
  private hairLayers: { geo: THREE.BufferGeometry; h: number }[] = [];
  private faceCenterZ = 0;
  /** The head missed edits while hidden: re-fit it when shown. */
  private headStale = false;
  private hairStyle: HairStyle = 'short';
  private fadeSrc: { model: FaceModel; dist: Float32Array } | null = null;
  /** Show the generated head (skull, hair, ears, neck) or the scanned face only. */
  private showHead = false;
  /** Clinic display modes: photo texture, sculpted plaster (clay), fine wireframe, point cloud, or change heat map. */
  private displayMode: 'photo' | 'clay' | 'wire' | 'points' | 'heat' = 'photo';
  private clayMat: THREE.MeshStandardMaterial | null = null;
  private wireMat: THREE.MeshBasicMaterial | null = null;
  private wireMesh: THREE.Mesh | null = null;
  private savedMeshMat: THREE.Material | THREE.Material[] | null = null;
  private pointsMat: THREE.PointsMaterial | null = null;
  private pointsObj: THREE.Points | null = null;
  private heatMat: THREE.MeshStandardMaterial | null = null;
  private caliperSpan: { a: number; b: number; label: string } | null = null;
  private caliperSvg: SVGSVGElement | null = null;
  /** Before -> after morph (0 = scan, 1 = edited); null = show the edit as is. */
  private morphT: number | null = null;
  /** Clinic-style measurement overlay drawn over the 3D view (SVG, re-projected every frame). */
  private measureOn = false;
  private measureTh = false;
  private measureSvg: SVGSVGElement | null = null;
  /** Side-by-side before / after: two half-width views sharing one camera (rotate one, both turn). */
  private sideBySide = false;
  private sbsLabels: HTMLDivElement[] = [];
  private editedBase: Float32Array | null = null;
  /** Per-texel (GPU row order) 0..255: how much to pull the texture toward the head's skin colour near the edge. */
  private edgeMask: Uint8Array | null = null;
  private edgeSkin: [number, number, number] = [200, 160, 135];
  private headModel: FaceModel | null = null;
  private hairFit: HairFit | null = null;
  private geometry: THREE.BufferGeometry | null = null;
  private overlayGeometry: THREE.BufferGeometry | null = null;
  private mesh: THREE.Mesh | null = null;
  private overlay: THREE.Mesh | null = null;
  /**
   * Two GPU textures: the scan's own texture (uploaded once per model) and the latest edited one.
   * Compare toggles between them by swapping material.map, with no 4 MB copy or re-upload.
   * Images are treated as immutable and matched by identity.
   */
  private baseTex: { img: RGBAImage | null; tex: THREE.DataTexture } | null = null;
  private editTex: { img: RGBAImage | null; tex: THREE.DataTexture } | null = null;
  private doubleTapReset = true;

  private plan: RefinePlan | null = null;
  private planTriangles: Uint16Array | null = null;
  private basePositions: Float32Array = new Float32Array(0);
  private baseNormals: Float32Array = new Float32Array(0);
  private fade: Float32Array = new Float32Array(0);

  // Orbit state (degrees / zoom factor); `t*` are damped targets.
  private yaw = 0; private pitch = 0; private zoom = 1;
  private tYaw = 0; private tPitch = 0; private tZoom = 1;
  private center = new THREE.Vector3();
  private fitDistance = 45;
  private turntable: boolean;
  private turntableT0 = 0;
  private interacted = false;

  private pointers = new Map<number, { x: number; y: number }>();
  private tap: { x: number; y: number; t: number; moved: number } | null = null;
  private lastTap: { x: number; y: number; t: number } | null = null;
  private pinch: { dist: number; zoom: number } | null = null;
  /** Mouse drag mode for the active single pointer. */
  private drag: DragKind = 'orbit';
  private dragStart: { x: number; y: number; vertex: number } | null = null;
  /** Camera-plane pan offset added to the orbit centre (cm, world space). */
  private pan = new THREE.Vector3();
  private tPan = new THREE.Vector3();
  private hoverRaf = 0;
  private hoverPos: { x: number; y: number } | null = null;
  private highlightVerts: ArrayLike<number> | null = null;
  private healCursor = false;

  private pulseStart = -1;
  private raf = 0;
  private lastFrame = 0;
  private dirty = true;
  private disposed = false;
  private width = 1;
  private height = 1;
  /** CSS px covered by overlay UI at the top / bottom of the canvas; the face is framed between them. */
  private insetTop = 0;
  private insetBottom = 0;

  constructor(container: HTMLElement, opts: FaceViewerOptions = {}) {
    this.container = container;
    this.opts = opts;
    this.turntable = !opts.reducedMotion;

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.canvas = this.renderer.domElement;
    this.canvas.className = 'viewer-canvas';
    this.canvas.setAttribute('aria-label', '3D face preview. Drag to turn, pinch or scroll to zoom, double-tap to reset. With a mouse: drag a feature to reshape it, right-drag to turn, Shift-drag to move.');
    this.canvas.setAttribute('role', 'img');
    container.appendChild(this.canvas);

    // Soft studio rig. The texture already carries the real lighting from the scan, so the
    // rig is gentle: enough shading to read shape, not enough to double-light the skin.
    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    const room = new RoomEnvironment();
    this.envTarget = this.pmrem.fromScene(room, 0.04);
    room.dispose();
    this.scene.environment = this.envTarget.texture;
    this.scene.environmentIntensity = 0.42;

    const hemi = new THREE.HemisphereLight(0xfffdf7, 0xd9d3c6, 0.88);
    const key = new THREE.DirectionalLight(0xfffbf2, 1.38);
    key.position.set(-0.55, 0.65, 1).multiplyScalar(60);
    const fill = new THREE.DirectionalLight(0xf0ebe0, 0.52);
    fill.position.set(0.85, 0.15, 0.65).multiplyScalar(60);
    const rim = new THREE.DirectionalLight(0xf5f0e6, 0.72);
    rim.position.set(0.3, 0.6, -1).multiplyScalar(60);
    this.scene.add(hemi, key, fill, rim);

    this.material = new THREE.MeshPhysicalMaterial({
      color: 0xffffff,
      roughness: 0.58,
      metalness: 0,
      sheen: 0.22,
      sheenRoughness: 0.65,
      sheenColor: new THREE.Color(0xffd8c6),
      vertexColors: true,   // RGBA vertex colour = (1,1,1,edgeFade)
      transparent: true,
      depthWrite: true,
      side: THREE.FrontSide,
    });
    const glossy = (roughness: number, clearcoat: number, clearcoatRoughness: number) => new THREE.MeshPhysicalMaterial({
      color: 0xffffff, roughness, metalness: 0, clearcoat, clearcoatRoughness,
      vertexColors: true, transparent: true, depthWrite: true, side: THREE.FrontSide,
    });
    // Moist eyes, but a modest clear coat: at steep angles (the "from below" view) a strong one turned the eyes white.
    this.eyeMaterial = glossy(0.42, 0.18, 0.2);
    this.eyeMaterial.envMapIntensity = 0.22;
    this.lipMaterial = glossy(0.42, 0.35, 0.3);
    this.overlayMaterial = new THREE.MeshBasicMaterial({
      color: 0xe4bab5,
      vertexColors: true,
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
      toneMapped: false,
    });

    this.canvas.addEventListener('pointerdown', this.onPointerDown);
    this.canvas.addEventListener('pointermove', this.onPointerMove);
    this.canvas.addEventListener('pointerup', this.onPointerUp);
    this.canvas.addEventListener('pointercancel', this.onPointerUp);
    this.canvas.addEventListener('wheel', this.onWheel, { passive: false });
    this.canvas.addEventListener('pointerleave', this.onPointerLeave);
    this.canvas.addEventListener('contextmenu', this.onContextMenu);
    this.canvas.addEventListener('webglcontextlost', this.onContextLost);
    this.canvas.addEventListener('webglcontextrestored', this.onContextRestored);

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.resize();

    this.turntableT0 = performance.now();
    this.lastFrame = this.turntableT0;
    this.raf = requestAnimationFrame(this.loop);
  }

  // ---------------------------------------------------------------------------------------
  // Model / geometry
  // ---------------------------------------------------------------------------------------

  setModel(model: FaceModel): void {
    if (this.headModel && this.headModel !== model) this.hairFit = null; // a different face
    const vertexCount = model.positions.length / 3;
    if (!this.plan || this.planTriangles !== model.triangles || this.plan.baseVertexCount !== vertexCount) {
      this.plan = buildRefinePlan(model.triangles, vertexCount);
      this.planTriangles = model.triangles;
    }
    const plan = this.plan;

    // Silhouette fade from the scanned shape (stable while editing).
    const loop = BOUNDARY_LOOPS.silhouette.filter((i) => i < vertexCount);
    const dist = distanceToLoop(model.positions, model.triangles, vertexCount, loop);
    this.fadeSrc = { model, dist };
    this.computeFade();
    const fadeRefined = refineLinear(plan, this.fade, 1);
    const colors = new Float32Array(plan.vertexCount * 4);
    for (let i = 0; i < plan.vertexCount; i++) {
      colors[i * 4] = 1; colors[i * 4 + 1] = 1; colors[i * 4 + 2] = 1; colors[i * 4 + 3] = fadeRefined[i];
    }

    this.disposeGeometry();
    const geo = new THREE.BufferGeometry();
    const pos = new THREE.BufferAttribute(new Float32Array(plan.vertexCount * 3), 3);
    pos.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('position', pos);
    geo.setAttribute('uv', new THREE.BufferAttribute(refineLinear(plan, model.uvs, 2), 2));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 4));
    geo.setIndex(new THREE.BufferAttribute(plan.triangles, 1));
    this.geometry = geo;

    // Highlight overlay shares position + index buffers, owns its mask colours.
    const ov = new THREE.BufferGeometry();
    ov.setAttribute('position', pos);
    const mask = new THREE.BufferAttribute(new Float32Array(plan.vertexCount * 4), 4);
    mask.setUsage(THREE.DynamicDrawUsage);
    ov.setAttribute('color', mask);
    ov.setIndex(geo.index);
    this.overlayGeometry = ov;

    groupFeatureTriangles(geo, model.uvs, plan.baseVertexCount);
    this.mesh = new THREE.Mesh(geo, [this.material, this.eyeMaterial, this.lipMaterial]);
    this.overlay = new THREE.Mesh(ov, this.overlayMaterial);
    this.overlay.renderOrder = 1;
    this.overlay.raycast = () => { /* not pickable */ };
    this.scene.add(this.mesh, this.overlay);

    this.basePositions = new Float32Array(model.positions.length);
    this.baseNormals = new Float32Array(model.positions.length);
    // The generated head is built lazily (only for "Full head"): in face-only mode it would cost a few
    // hundred ms to build on a phone and a re-fit on every slider drag, for something hidden.
    this.headModel = model;
    if (this.showHead) this.buildHeadMeshes(model);
    this.updatePositions(model.positions);
    this.baseTex = this.uploadInto(this.baseTex, model.texture);
    this.setMap(this.baseTex.tex);

    // Frozen copy of the scanned face for the before/after split (shares uv/colour/index).
    const og = new THREE.BufferGeometry();
    og.setAttribute('position', new THREE.BufferAttribute((pos.array as Float32Array).slice(), 3));
    og.setAttribute('uv', geo.getAttribute('uv'));
    og.setAttribute('color', geo.getAttribute('color'));
    og.setIndex(geo.index);
    og.computeVertexNormals();
    this.originalGeometry = og;
    this.originalBase = new Float32Array(model.positions);
    for (const g of geo.groups) og.addGroup(g.start, g.count, g.materialIndex);
    this.originalMaterial ??= this.material.clone();
    if (!this.originalMaterials.length) this.originalMaterials = [this.originalMaterial, this.eyeMaterial.clone(), this.lipMaterial.clone()];
    for (const m of this.originalMaterials) { (m as THREE.MeshStandardMaterial).map = this.baseTex.tex; m.needsUpdate = true; }
    this.originalMesh = new THREE.Mesh(og, this.originalMaterials);
    this.originalMesh.visible = false;
    this.originalMesh.raycast = () => { /* not pickable */ };
    this.scene.add(this.originalMesh);

    this.fitCamera(model.positions);
    this.dirty = true;
  }


  /** Silhouette fade + edge colour blend for the current mode (face only vs full head). */
  private computeFade(): void {
    const src = this.fadeSrc;
    if (!src) return;
    const { model, dist } = src;
    // Face only: a thin edge (nothing behind the face), extra thin under the mouth so the chin stays.
    // Full head: a wide blend into the generated head.
    const vertexCount = model.positions.length / 3;
    if (this.showHead) this.fade = edgeFade(dist, EDGE_FADE_CM);
    else {
      const mouthY = (model.positions[LM.mouthCornerLeft * 3 + 1] + model.positions[LM.mouthCornerRight * 3 + 1]) / 2;
      this.fade = faceOnlyFade(dist, model.positions, mouthY);
    }
    // Near the edge, also fade out texture the camera barely saw (cheek sides of a single photo are
    // stretched hair / background): the skin-toned head shows through instead.
    const cov = model.coverage, tw = model.texture.width, th = model.texture.height;
    // Coverage: how well the camera saw each spot (1 = well seen). Low-coverage texture (the far sides of
    // a single photo) is stretched and smeared. Full head: fade it out (the head shows behind). Face
    // only: keep the shape and blend that texture toward the person's skin colour instead.
    const covF = new Float32Array(vertexCount).fill(1);
    if (cov && cov.length === tw * th) {
      for (let i = 0; i < vertexCount; i++) {
        if (dist[i] > 4.5) continue;
        const cx = Math.round(model.uvs[i * 2] * (tw - 1)), cy = Math.round((1 - model.uvs[i * 2 + 1]) * (th - 1));
        let s = 0, n = 0;
        for (let y = cy - 3; y <= cy + 3; y += 3) for (let x = cx - 3; x <= cx + 3; x += 3) {
          if (x < 0 || y < 0 || x >= tw || y >= th) continue;
          s += cov[y * tw + x]; n++;
        }
        const cf = smoothstep01((s / Math.max(1, n) - 25) / 90);
        const inner = smoothstep01((dist[i] - 2.5) / 2);
        covF[i] = cf + (1 - cf) * inner;
        if (this.showHead) this.fade[i] *= covF[i];
      }
    }
    // Real hair painted at the TOP edge of the face (a fringe, a low hairline) must not fade out: that
    // would erase it and show bare skull. Keep hair-coloured forehead edge texels visible.
    {
      const sk = sampleSkin(model);
      const skinLum = 0.3 * sk[0] + 0.59 * sk[1] + 0.11 * sk[2];
      const browY = (model.positions[LM.browLeft[0] * 3 + 1] + model.positions[LM.browRight[0] * 3 + 1]) / 2;
      const { data } = model.texture;
      for (let i = 0; i < vertexCount; i++) {
        if (dist[i] > 3.5 || model.positions[i * 3 + 1] < browY + 0.3) continue;
        const cx = Math.round(model.uvs[i * 2] * (tw - 1)), cy = Math.round((1 - model.uvs[i * 2 + 1]) * (th - 1));
        let l = 0, n = 0;
        for (let y = cy - 2; y <= cy + 2; y += 2) for (let x = cx - 2; x <= cx + 2; x += 2) {
          if (x < 0 || y < 0 || x >= tw || y >= th) continue;
          const k = (y * tw + x) * 4;
          l += 0.3 * data[k] + 0.59 * data[k + 1] + 0.11 * data[k + 2]; n++;
        }
        const r = n ? l / n / Math.max(1, skinLum) : 1;
        const hairish = smoothstep01((0.78 - r) / 0.25);
        if (hairish > 0) this.fade[i] = Math.max(this.fade[i], 0.97 * hairish);
      }
    }
    // Blend the texture toward the head's skin colour near the silhouette, so stretched hair / background
    // at the photo's edge never shows as a dark smeared band where the face meets the head.
    this.edgeSkin = sampleEdgeSkin(model, this.fade);
    // Skin-blend weight: near the edge, and (face only) wherever coverage is poor.
    const maskFade = this.showHead ? this.fade : this.fade.map((f, i) => Math.min(f, 0.3 + 0.7 * covF[i]));
    this.edgeMask = buildEdgeMask(model.uvs, model.triangles, maskFade, model.texture.width, model.texture.height);
  }

  /** Re-applies the fade after a mode change: vertex alpha and the edge-blended textures. */
  private refreshFade(): void {
    if (!this.fadeSrc || !this.plan || !this.geometry) return;
    this.computeFade();
    const a = refineLinear(this.plan, this.fade, 1);
    const col = this.geometry.getAttribute('color') as THREE.BufferAttribute;
    const c = col.array as Float32Array;
    for (let i = 0; i < a.length; i++) c[i * 4 + 3] = a[i];
    col.needsUpdate = true;
    if (this.baseTex) this.baseTex = this.uploadInto(this.baseTex, this.baseTex.img!);
    if (this.editTex) this.editTex = this.uploadInto(this.editTex, this.editTex.img!);
    this.dirty = true;
  }

  updatePositions(positions: Float32Array): void {
    const geo = this.geometry;
    const plan = this.plan;
    if (!geo || !plan || positions.length !== this.basePositions.length) return;
    this.editedBase = new Float32Array(positions);
    if (this.morphT != null && this.originalBase) {
      // Before/after transition: show the lerp, keep the real edit for when the slider is released.
      const t = this.morphT, o = this.originalBase;
      positions = new Float32Array(positions.length);
      for (let i = 0; i < positions.length; i++) positions[i] = o[i] + (this.editedBase[i] - o[i]) * t;
    }
    this.basePositions.set(positions);
    computeNormals(this.basePositions, this.planTriangles!, plan.baseVertexCount, this.baseNormals);
    const attr = geo.getAttribute('position') as THREE.BufferAttribute;
    refinePositions(plan, this.basePositions, this.baseNormals, attr.array as Float32Array);
    attr.needsUpdate = true;
    // Smooth shading: blend the refined mesh's own normals with normals interpolated from the base
    // mesh (Phong-style), so the ~1800-triangle surface doesn't show facets (very visible in clay mode).
    geo.computeVertexNormals();
    {
      const nAttr = geo.getAttribute('normal') as THREE.BufferAttribute;
      const na = nAttr.array as Float32Array;
      const smoothN = refineLinear(plan, this.baseNormals, 3);
      for (let i = 0; i < na.length; i += 3) {
        const x = 0.25 * na[i] + 0.75 * smoothN[i], y = 0.25 * na[i + 1] + 0.75 * smoothN[i + 1], z = 0.25 * na[i + 2] + 0.75 * smoothN[i + 2];
        const l = Math.hypot(x, y, z) || 1;
        na[i] = x / l; na[i + 1] = y / l; na[i + 2] = z / l;
      }
      nAttr.needsUpdate = true;
    }
    geo.computeBoundingSphere();
    geo.computeBoundingBox();
    this.updateHead();
    if (this.displayMode === 'heat') this.paintHeat();
    this.dirty = true;
  }

  /**
   * Clinic display modes. 'clay': uniform grey with the scan's shape only (no photo), the standard way
   * clinics judge contours. 'heat': colour = how far each point moved from the scan (mm, along the
   * surface normal): blue = in, red = out, neutral where unchanged.
   */
  setDisplayMode(mode: 'photo' | 'clay' | 'wire' | 'points' | 'heat'): void {
    if (mode === this.displayMode) return;
    const leavingHeat = this.displayMode === 'heat';
    this.displayMode = mode;
    if (leavingHeat) this.resetVertexRGB();

    if (this.wireMesh) this.wireMesh.visible = false;
    if (this.pointsObj) this.pointsObj.visible = false;
    if (this.mesh) {
      this.mesh.visible = mode !== 'points';
      if (this.savedMeshMat) {
        this.mesh.material = this.savedMeshMat;
        this.savedMeshMat = null;
      }
    }

    if (mode === 'clay') {
      this.clayMat ??= new THREE.MeshStandardMaterial({ color: 0xeae4d8, roughness: 0.74, metalness: 0, vertexColors: true, transparent: true, envMapIntensity: 0.35 });
      this.scene.overrideMaterial = this.clayMat;
    } else if (mode === 'wire') {
      // Do NOT use scene.overrideMaterial here — it overrides wireMesh's own wireframe material!
      this.scene.overrideMaterial = null;
      this.clayMat ??= new THREE.MeshStandardMaterial({ color: 0xeae4d8, roughness: 0.74, metalness: 0, vertexColors: true, transparent: true, envMapIntensity: 0.35 });
      if (this.mesh && this.geometry) {
        this.savedMeshMat = this.mesh.material;
        this.mesh.material = this.clayMat;
        if (!this.wireMesh) {
          this.wireMat = new THREE.MeshBasicMaterial({ color: 0x1d4e3e, wireframe: true, transparent: true, opacity: 0.42, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1 });
          this.wireMesh = new THREE.Mesh(this.geometry, this.wireMat);
          this.wireMesh.renderOrder = 3;
          this.scene.add(this.wireMesh);
        }
        this.wireMesh.geometry = this.geometry;
        this.wireMesh.position.copy(this.mesh.position);
        this.wireMesh.rotation.copy(this.mesh.rotation);
        this.wireMesh.scale.copy(this.mesh.scale);
        this.wireMesh.visible = true;
      }
    } else if (mode === 'points') {
      this.scene.overrideMaterial = null;
      if (this.mesh && this.geometry) {
        if (!this.pointsObj) {
          this.pointsMat = new THREE.PointsMaterial({ color: 0x181816, size: 0.22, sizeAttenuation: true, transparent: true, opacity: 0.85 });
          this.pointsObj = new THREE.Points(this.geometry, this.pointsMat);
          this.pointsObj.renderOrder = 4;
          this.scene.add(this.pointsObj);
        }
        this.pointsObj.geometry = this.geometry;
        this.pointsObj.position.copy(this.mesh.position);
        this.pointsObj.rotation.copy(this.mesh.rotation);
        this.pointsObj.scale.copy(this.mesh.scale);
        this.pointsObj.visible = true;
      }
    } else if (mode === 'heat') {
      this.heatMat ??= new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.7, metalness: 0, vertexColors: true, transparent: true, envMapIntensity: 0.35, toneMapped: false });
      this.scene.overrideMaterial = this.heatMat;
      this.paintHeat();
    } else {
      this.scene.overrideMaterial = null;
    }
    if (this.head) this.head.visible = this.showHead && mode === 'photo';
    if (this.overlay) this.overlay.visible = mode === 'photo';
    this.dirty = true;
  }

  getDisplayMode(): 'photo' | 'clay' | 'wire' | 'points' | 'heat' { return this.displayMode; }

  /** Interactive 3D CAD caliper span between two canonical vertex indices with monospace label. */
  setCaliperSpan(span: { a: number; b: number; label: string } | null): void {
    this.caliperSpan = span;
    if (span && !this.caliperSvg) {
      const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      svg.setAttribute('class', 'caliper-overlay');
      svg.setAttribute('aria-hidden', 'true');
      svg.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:3;overflow:visible';
      this.container.appendChild(svg);
      this.caliperSvg = svg;
    }
    if (this.caliperSvg) {
      this.caliperSvg.style.display = span ? 'block' : 'none';
      if (!span) this.caliperSvg.innerHTML = '';
    }
    this.dirty = true;
  }

  private drawCaliper(): void {
    const svg = this.caliperSvg;
    const span = this.caliperSpan;
    if (!svg || !span || !this.basePositions.length || this.sideBySide) {
      if (svg) svg.innerHTML = '';
      return;
    }
    const proj = (idx: number): [number, number] | null => {
      if (idx < 0 || idx * 3 + 2 >= this.basePositions.length) return null;
      const v = new THREE.Vector3(this.basePositions[idx * 3], this.basePositions[idx * 3 + 1], this.basePositions[idx * 3 + 2]);
      v.project(this.camera);
      if (v.z < -1 || v.z > 1) return null;
      return [(v.x * 0.5 + 0.5) * this.width, (-v.y * 0.5 + 0.5) * this.height];
    };
    const p1 = proj(span.a);
    const p2 = proj(span.b);
    if (!p1 || !p2) { svg.innerHTML = ''; return; }
    const [x1, y1] = p1, [x2, y2] = p2;
    const dx = x2 - x1, dy = y2 - y1;
    const len = Math.max(Math.hypot(dx, dy), 1e-4);
    const nx = (-dy / len) * 6, ny = (dx / len) * 6;
    const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
    const lx = mx + nx * 2.2, ly = my + ny * 2.2 - 14;
    const labelW = Math.max(54, span.label.length * 7.6 + 16);
    svg.innerHTML =
      `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#1D4E3E" stroke-width="1.8" />` +
      `<line x1="${(x1 - nx).toFixed(1)}" y1="${(y1 - ny).toFixed(1)}" x2="${(x1 + nx).toFixed(1)}" y2="${(y1 + ny).toFixed(1)}" stroke="#1D4E3E" stroke-width="1.5" />` +
      `<line x1="${(x2 - nx).toFixed(1)}" y1="${(y2 - ny).toFixed(1)}" x2="${(x2 + nx).toFixed(1)}" y2="${(y2 + ny).toFixed(1)}" stroke="#1D4E3E" stroke-width="1.5" />` +
      `<circle cx="${x1.toFixed(1)}" cy="${y1.toFixed(1)}" r="4.2" fill="#1D4E3E" stroke="#FAF8F3" stroke-width="1.6" />` +
      `<circle cx="${x2.toFixed(1)}" cy="${y2.toFixed(1)}" r="4.2" fill="#1D4E3E" stroke="#FAF8F3" stroke-width="1.6" />` +
      `<rect x="${(lx - labelW / 2).toFixed(1)}" y="${(ly - 12).toFixed(1)}" width="${labelW.toFixed(1)}" height="22" rx="11" fill="#181816" />` +
      `<text x="${lx.toFixed(1)}" y="${(ly + 3).toFixed(1)}" text-anchor="middle" fill="#FAF8F3" font-family="JetBrains Mono, ui-monospace, monospace" font-size="11" font-weight="500">${span.label}</text>`;
  }

  /**
   * Measurement overlay: in profile, nasolabial and nasofrontal angles as wedges with values and
   * Ricketts' E-line with the lip distance; from the front, inner-eye / nose / mouth widths (mm) and
   * facial thirds. Values are estimates from the mesh (see analysis/metrics.ts).
   */
  setMeasureOverlay(on: boolean, thai = false): void {
    this.measureOn = on;
    this.measureTh = thai;
    if (on && !this.measureSvg) {
      const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      svg.setAttribute('class', 'measure-overlay');
      svg.setAttribute('aria-hidden', 'true');
      svg.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:2;overflow:visible';
      this.container.appendChild(svg);
      this.measureSvg = svg;
    }
    if (this.measureSvg) this.measureSvg.style.display = on ? 'block' : 'none';
    this.dirty = true;
  }

  private drawMeasure(panes?: { positions: Float32Array; ox: number; w: number }[]): void {
    const svg = this.measureSvg;
    if (!svg) return;
    if (!this.measureOn || this.split != null || !this.basePositions.length) { svg.innerHTML = ''; return; }
    let html = '';
    for (const pane of panes ?? [{ positions: this.basePositions, ox: 0, w: this.width }]) html += this.measureSvgFor(pane.positions, pane.ox, pane.w);
    svg.innerHTML = html;
  }

  private measureSvgFor(positions: Float32Array, ox: number, W: number): string {
    const m = measureOverlay(positions, this.measureTh);
    const H = this.height, cam = this.camera, v3 = new THREE.Vector3();
    const P = (q: number[]): [number, number] => {
      v3.set(q[0], q[1], q[2]).project(cam);
      return [ox + ((v3.x + 1) / 2) * W, ((1 - v3.y) / 2) * H];
    };
    const f = (n: number) => n.toFixed(1);
    const ok = (s: string) => (s === 'in' ? '#8fdcb3' : '#f4b26a');
    const pill = (x: number, y: number, text: string, color: string) => {
      const w = 10 + text.length * 6.6;
      return `<g transform="translate(${f(x)},${f(y)})"><rect x="${f(-w / 2)}" y="-11" width="${f(w)}" height="22" rx="11" fill="rgba(13,16,22,.82)" stroke="${color}" stroke-width="1"/>`
        + `<text x="0" y="4" text-anchor="middle" font-size="12" font-weight="600" fill="${color}" font-family="system-ui,sans-serif">${text}</text></g>`;
    };
    let out = '';
    const side = this.yaw > 0 ? -1 : 1; // labels go away from the face, on the side the profile looks at
    if (Math.abs(this.yaw) >= 35) {
      // ---- profile: angles + E-line ----
      for (const a of m.angles) {
        const V = P(a.vertex), A = P(a.a), B = P(a.b);
        const u1 = [A[0] - V[0], A[1] - V[1]], u2 = [B[0] - V[0], B[1] - V[1]];
        const l1 = Math.hypot(u1[0], u1[1]) || 1, l2 = Math.hypot(u2[0], u2[1]) || 1;
        const n1 = [u1[0] / l1, u1[1] / l1], n2 = [u2[0] / l2, u2[1] / l2];
        const arm = Math.max(60, Math.min(110, (l1 + l2) * 1.1)), r = 32;
        const e1 = [V[0] + n1[0] * arm, V[1] + n1[1] * arm], e2 = [V[0] + n2[0] * arm, V[1] + n2[1] * arm];
        const p1 = [V[0] + n1[0] * r, V[1] + n1[1] * r], p2 = [V[0] + n2[0] * r, V[1] + n2[1] * r];
        const sweep = n1[0] * n2[1] - n1[1] * n2[0] > 0 ? 1 : 0;
        const col = ok(a.status);
        out += `<path d="M${f(V[0])},${f(V[1])} L${f(p1[0])},${f(p1[1])} A${r},${r} 0 0 ${sweep} ${f(p2[0])},${f(p2[1])} Z" fill="${col}" fill-opacity=".34"/>`;
        out += `<path d="M${f(e1[0])},${f(e1[1])} L${f(V[0])},${f(V[1])} L${f(e2[0])},${f(e2[1])}" fill="none" stroke="${col}" stroke-width="1.6" stroke-linecap="round"/>`;
        out += `<circle cx="${f(V[0])}" cy="${f(V[1])}" r="2.5" fill="${col}"/>`;
        out += pill(V[0] + side * 84, V[1], `${a.label} ${Math.round(a.value)}°`, col);
      }
      const e = m.eline, A = P(e.from), B = P(e.to), L = P(e.lip), F = P(e.foot);
      const dx = B[0] - A[0], dy = B[1] - A[1];
      const col = ok(e.status);
      out += `<line x1="${f(A[0] - dx * 0.25)}" y1="${f(A[1] - dy * 0.25)}" x2="${f(B[0] + dx * 0.2)}" y2="${f(B[1] + dy * 0.2)}" stroke="#e4bab5" stroke-width="1.4" stroke-dasharray="5 4"/>`;
      out += `<line x1="${f(L[0])}" y1="${f(L[1])}" x2="${f(F[0])}" y2="${f(F[1])}" stroke="${col}" stroke-width="1.6"/><circle cx="${f(L[0])}" cy="${f(L[1])}" r="2.5" fill="${col}"/>`;
      out += pill(L[0] - side * 90, L[1] + 6, `E-line ${e.value > 0 ? '+' : ''}${e.value.toFixed(1)} mm`, col);
      // Goode ratio: tip projection (alar crease -> tip) over nose length (nasion -> tip).
      const gd = m.goode, N = P(gd.nasion), T = P(gd.tip), K = P(gd.crease);
      const gcol = ok(gd.status);
      out += `<line x1="${f(N[0])}" y1="${f(N[1])}" x2="${f(T[0])}" y2="${f(T[1])}" stroke="#c9b7f0" stroke-width="1.2" stroke-opacity=".8"/>`;
      out += `<line x1="${f(K[0])}" y1="${f(K[1])}" x2="${f(T[0])}" y2="${f(T[1])}" stroke="${gcol}" stroke-width="1.6"/><circle cx="${f(K[0])}" cy="${f(K[1])}" r="2.5" fill="${gcol}"/>`;
      out += pill(T[0] - side * 70, (N[1] + T[1]) / 2 + 26, `Goode ${gd.value.toFixed(2)}`, gcol);
    } else {
      // ---- front: widths + thirds ----
      const t = m.thirds;
      for (const y of t.y) {
        const a = P([t.x0, y, t.z]), b = P([t.x1, y, t.z]);
        out += `<line x1="${f(a[0])}" y1="${f(a[1])}" x2="${f(b[0])}" y2="${f(b[1])}" stroke="#e4bab5" stroke-opacity=".75" stroke-width="1.2" stroke-dasharray="6 5"/>`;
      }
      const yAt = (i: number) => P([t.x1, t.y[i], t.z])[1];
      const rx = P([t.x1, t.y[0], t.z])[0] + 34;
      const ratio = (t.y[0] - t.y[1]) / Math.max(0.01, t.y[1] - t.y[2]);
      const lbl = this.measureTh ? ['ส่วนกลาง', 'ส่วนล่าง'] : ['Middle', 'Lower'];
      out += pill(rx, (yAt(0) + yAt(1)) / 2, lbl[0], '#e4bab5') + pill(rx, (yAt(1) + yAt(2)) / 2, lbl[1], '#e4bab5');
      out += pill(rx, yAt(1), `${ratio.toFixed(2)} : 1`, Math.abs(ratio - 1) <= 0.1 ? '#8fdcb3' : '#f4b26a');
      for (const w of m.widths) {
        const a = P(w.a), b = P(w.b);
        const nx = -(b[1] - a[1]), ny = b[0] - a[0], nl = Math.hypot(nx, ny) || 1, tx = (nx / nl) * 5, ty = (ny / nl) * 5;
        out += `<line x1="${f(a[0])}" y1="${f(a[1])}" x2="${f(b[0])}" y2="${f(b[1])}" stroke="#8fd3f4" stroke-width="1.6"/>`;
        out += `<line x1="${f(a[0] - tx)}" y1="${f(a[1] - ty)}" x2="${f(a[0] + tx)}" y2="${f(a[1] + ty)}" stroke="#8fd3f4" stroke-width="1.6"/>`;
        out += `<line x1="${f(b[0] - tx)}" y1="${f(b[1] - ty)}" x2="${f(b[0] + tx)}" y2="${f(b[1] + ty)}" stroke="#8fd3f4" stroke-width="1.6"/>`;
        const lx = Math.max(a[0], b[0]) + 8;
        out += `<text x="${f(lx)}" y="${f((a[1] + b[1]) / 2 + 4)}" font-size="11.5" font-weight="600" fill="#8fd3f4" font-family="system-ui,sans-serif" paint-order="stroke" stroke="rgba(13,16,22,.85)" stroke-width="3">${w.label} ${Math.round(w.mm)} mm</text>`;
      }
    }
    return out;
  }

  /** Side-by-side before (left) / after (right) with one shared camera. */
  setSideBySide(on: boolean): void {
    if (on === this.sideBySide) return;
    this.sideBySide = on;
    if (on && !this.sbsLabels.length) {
      for (const text of ['Before', 'After']) {
        const d = document.createElement('div');
        d.className = 'sbs-label';
        d.textContent = text;
        this.container.appendChild(d);
        this.sbsLabels.push(d);
      }
    }
    for (const l of this.sbsLabels) l.style.display = on ? 'block' : 'none';
    this.applyViewOffset();
    if (this.basePositions.length) this.fitCamera(this.basePositions);
    this.dirty = true;
  }

  /** Labels for the side-by-side panes (localised by the caller). */
  setSideBySideLabels(before: string, after: string): void {
    if (this.sbsLabels.length === 2) { this.sbsLabels[0].textContent = before; this.sbsLabels[1].textContent = after; }
  }

  /** Before/after transition slider: 0 = scan, 1 = your edit; null = off. */
  setMorph(t: number | null): void {
    const v = t == null ? null : clamp(t, 0, 1);
    if (v === this.morphT) return;
    this.morphT = v;
    if (this.editedBase) this.updatePositions(this.editedBase);
  }

  /** Writes heat colours (RGB) into the face's vertex colours, keeping the edge-fade alpha. */
  private paintHeat(): void {
    const geo = this.geometry, og = this.originalGeometry;
    if (!geo || !og) return;
    const p = (geo.getAttribute('position') as THREE.BufferAttribute).array as Float32Array;
    const o = (og.getAttribute('position') as THREE.BufferAttribute).array as Float32Array;
    const n = (og.getAttribute('normal') as THREE.BufferAttribute | undefined)?.array as Float32Array | undefined;
    if (!n) return;
    const col = geo.getAttribute('color') as THREE.BufferAttribute;
    const c = col.array as Float32Array;
    const MAX_MM = 4;
    for (let i = 0; i < p.length / 3; i++) {
      const d = ((p[i * 3] - o[i * 3]) * n[i * 3] + (p[i * 3 + 1] - o[i * 3 + 1]) * n[i * 3 + 1] + (p[i * 3 + 2] - o[i * 3 + 2]) * n[i * 3 + 2]) * 10; // mm
      const [r, g, b] = heatColor(d, MAX_MM);
      c[i * 4] = r; c[i * 4 + 1] = g; c[i * 4 + 2] = b;
    }
    col.needsUpdate = true;
  }

  private resetVertexRGB(): void {
    const col = this.geometry?.getAttribute('color') as THREE.BufferAttribute | undefined;
    if (!col) return;
    const c = col.array as Float32Array;
    for (let i = 0; i < c.length; i += 4) { c[i] = 1; c[i + 1] = 1; c[i + 2] = 1; }
    col.needsUpdate = true;
  }

  private buildHeadMeshes(model: FaceModel): void {
    this.headModel = model;
    const rig = buildHead(model.positions, model.triangles, this.hairStyle, this.hairFit);
    this.headRig = rig;
    const group = new THREE.Group();
    const skin = this.edgeSkin;
    const hairRgb = (rig.style === 'scan' && this.hairFit?.color) || sampleHairColor(model);
    const hairColor = hairRgb
      ? new THREE.Color().setRGB(...(hairRgb.map((c) => Math.min(1, c / 255 / 0.9)) as [number, number, number]), THREE.SRGBColorSpace)
      : new THREE.Color(0x2a1e18);
    // "My hair" with a baked photo texture: the person's real hair projected onto a smooth shell.
    const photoHair = rig.style === 'scan' && !!this.hairFit?.texture;
    const layered = (rig.style === 'short' || rig.style === 'tied' || rig.style === 'scan') && !photoHair;
    const skinColor = new THREE.Color().setRGB(skin[0] / 255, skin[1] / 255, skin[2] / 255, THREE.SRGBColorSpace);
    const skinMat = () => new THREE.MeshPhysicalMaterial({
      color: skinColor.clone(), roughness: 0.6, metalness: 0,
      sheen: 0.25, sheenRoughness: 0.7, sheenColor: new THREE.Color(0xffdccb), vertexColors: true,
    });

    // Skull / skin shell (opaque, behind the face).
    const sg = new THREE.BufferGeometry();
    const sp = new THREE.BufferAttribute(rig.shell, 3);
    sp.setUsage(THREE.DynamicDrawUsage);
    sg.setAttribute('position', sp);
    const scol = new Float32Array(rig.shellShade.length * 4);
    // Under short hair the scalp shows through: tint it toward the hair colour (sells a crop / buzz cut).
    const skinLin = new THREE.Color().setRGB(skin[0] / 255, skin[1] / 255, skin[2] / 255, THREE.SRGBColorSpace);
    const ratio = [hairColor.r / Math.max(0.02, skinLin.r), hairColor.g / Math.max(0.02, skinLin.g), hairColor.b / Math.max(0.02, skinLin.b)];
    for (let i = 0; i < rig.shellShade.length; i++) {
      const t = layered || photoHair ? 0.6 * rig.hairAlpha[i] : 0;
      for (let c = 0; c < 3; c++) scol[i * 4 + c] = rig.shellShade[i] * (1 + (ratio[c] - 1) * t);
      scol[i * 4 + 3] = rig.shellAlpha[i];
    }
    sg.setAttribute('color', new THREE.BufferAttribute(scol, 4));
    sg.setIndex(new THREE.BufferAttribute(rig.shellIndex, 1));
    this.shellGeo = sg;
    const shellMat = skinMat();
    shellMat.transparent = true; // only the bottom of the neck is see-through
    // The person's own skin projected onto the head where the scan saw it (forehead above the face
    // mesh, temples, neck): the face continues into the head instead of meeting a flat skin colour.
    const skinImg = this.hairFit?.skinTexture;
    if (skinImg) {
      const Wg = HEAD_N_LON + 1;
      const suv = new Float32Array((HEAD_N_LAT + 1) * Wg * 2);
      for (let j = 0; j <= HEAD_N_LAT; j++) for (let i = 0; i < Wg; i++) {
        const k = j * Wg + i;
        suv[k * 2] = i / HEAD_N_LON; suv[k * 2 + 1] = j / HEAD_N_LAT;
      }
      sg.setAttribute('uv', new THREE.BufferAttribute(suv, 2));
      this.skinHeadTex?.dispose();
      const st = new THREE.DataTexture(new Uint8Array(skinImg.data.buffer.slice(0)), skinImg.width, skinImg.height, THREE.RGBAFormat, THREE.UnsignedByteType);
      st.colorSpace = THREE.SRGBColorSpace;
      st.wrapS = THREE.RepeatWrapping; st.wrapT = THREE.ClampToEdgeWrapping;
      st.magFilter = THREE.LinearFilter; st.minFilter = THREE.LinearMipmapLinearFilter; st.generateMipmaps = true;
      st.needsUpdate = true;
      this.skinHeadTex = st;
      shellMat.map = st;
      shellMat.color.set(0xffffff);
    }
    const shell = new THREE.Mesh(sg, shellMat);
    shell.renderOrder = -1;

    // Ears: slightly pinker than the face, darker in the concha.
    const ears = rig.ears.map((e: EarGeometry) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(e.positions, 3));
      const c = shadeColors(e.shade);
      for (let i = 0; i < c.length; i += 3) { c[i] *= 1.03; c[i + 1] *= 0.94; c[i + 2] *= 0.93; }
      g.setAttribute('color', new THREE.BufferAttribute(c, 3));
      g.setIndex(new THREE.BufferAttribute(e.index, 1));
      g.computeVertexNormals();
      const m = new THREE.Mesh(g, skinMat());
      m.visible = rig.earsVisible;
      m.renderOrder = -1;
      return m;
    });

    // Hair cap: soft hairline (vertex alpha), strand texture + anisotropic sheen along the strands.
    const hg = new THREE.BufferGeometry();
    const hp = new THREE.BufferAttribute(rig.hair, 3);
    hp.setUsage(THREE.DynamicDrawUsage);
    hg.setAttribute('position', hp);
    hg.setAttribute('uv', new THREE.BufferAttribute(rig.hairUV, 2));
    const hc = new Float32Array(rig.hairAlpha.length * 4);
    const fitCol = rig.style === 'scan' && !photoHair && this.hairFit?.color ? this.hairFit : null;
    for (let i = 0; i < rig.hairAlpha.length; i++) {
      for (let c = 0; c < 3; c++) {
        // Scanned hair: per-vertex colour relative to the overall colour (greys, highlights, dyed parts).
        hc[i * 4 + c] = fitCol ? Math.min(1.5, Math.max(0.6, fitCol.vertexColor[i * 3 + c] / Math.max(8, fitCol.color![c]))) : 1;
      }
      hc[i * 4 + 3] = rig.hairAlpha[i];
    }
    hg.setAttribute('color', new THREE.BufferAttribute(hc, 4));
    hg.setIndex(new THREE.BufferAttribute(rig.hairIndex, 1));
    this.hairGeo = hg;
    this.hairTex ??= makeHairTexture();
    const hairMat = new THREE.MeshPhysicalMaterial({
      color: hairColor, map: this.hairTex, bumpMap: this.hairTex, bumpScale: 1.6,
      roughness: 0.62, metalness: 0, sheen: 0.45, sheenRoughness: 0.5, sheenColor: new THREE.Color(0x6a4c3c),
      anisotropy: 0.35, anisotropyRotation: Math.PI / 2, envMapIntensity: 0.5,
      vertexColors: true, transparent: true, depthWrite: true,
      // Hanging styles are open sheets: show their inside too.
      side: rig.style === 'bob' || rig.style === 'long' ? THREE.DoubleSide : THREE.FrontSide,
    });
    const hair = new THREE.Mesh(hg, hairMat);
    hair.visible = rig.hairIndex.length > 0;
    const extra: THREE.Mesh[] = [];
    if (rig.bun) {
      const bg = new THREE.BufferGeometry();
      bg.setAttribute('position', new THREE.BufferAttribute(rig.bun.positions, 3));
      bg.setAttribute('uv', new THREE.BufferAttribute(rig.bun.uv, 2));
      const bc = new Float32Array((rig.bun.positions.length / 3) * 4).fill(1);
      bg.setAttribute('color', new THREE.BufferAttribute(bc, 4));
      bg.setIndex(new THREE.BufferAttribute(rig.bun.index, 1));
      bg.computeVertexNormals();
      const bun = new THREE.Mesh(bg, hairMat.clone());
      bun.renderOrder = 2;
      extra.push(bun);
    }
    hair.renderOrder = 2; // after the face, so the soft hairline blends over the forehead

    // Short / tied hair: the cap becomes a dark undercoat on the scalp, with stacked strand layers on top
    // (shell rendering). Each layer keeps fewer strands (alpha test on a strand-density map), so the hair
    // looks fibrous with a fuzzy outline and a hairline that thins out instead of a hard-edged helmet.
    this.hairLayers = [];
    if (photoHair && rig.hairIndex.length) {
      // Lat-long UVs matching the baked texture (row 0 = crown); the strand bump keeps the repeating UVs.
      const gridUV = new Float32Array(rig.hairUV.length);
      const W = rig.hairUV.length / 2 / (HEAD_N_LAT + 1);
      for (let j = 0; j <= HEAD_N_LAT; j++) for (let i = 0; i < W; i++) {
        const k = j * W + i;
        gridUV[k * 2] = i / (W - 1);
        gridUV[k * 2 + 1] = j / HEAD_N_LAT;
      }
      hg.setAttribute('uv', new THREE.BufferAttribute(gridUV, 2));
      hg.setAttribute('uv1', new THREE.BufferAttribute(rig.hairUV, 2));
      const img = this.hairFit!.texture!;
      this.photoHairTex?.dispose();
      const tex = new THREE.DataTexture(new Uint8Array(img.data.buffer.slice(0)), img.width, img.height, THREE.RGBAFormat, THREE.UnsignedByteType);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.wrapS = THREE.RepeatWrapping; tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.magFilter = THREE.LinearFilter; tex.minFilter = THREE.LinearMipmapLinearFilter; tex.generateMipmaps = true;
      tex.needsUpdate = true;
      this.photoHairTex = tex;
      const bump = this.hairTex.clone();
      bump.channel = 1;
      bump.needsUpdate = true;
      for (let i = 0; i < hc.length; i += 4) { hc[i] = hc[i + 1] = hc[i + 2] = 1; }
      (hg.getAttribute('color') as THREE.BufferAttribute).needsUpdate = true;
      const photoMat = new THREE.MeshStandardMaterial({
        // The photo already carries the real light on the hair: keep the 3D shading matte so dark hair
        // doesn't wash out to grey plastic.
        color: 0xe6e6e6, map: tex, bumpMap: bump, bumpScale: 0.5, roughness: 0.92, metalness: 0, envMapIntensity: 0.12,
        vertexColors: true, transparent: true, depthWrite: true,
        side: rig.earsVisible ? THREE.FrontSide : THREE.DoubleSide, // hanging hair is an open sheet
      });
      (hair as THREE.Mesh).material = photoMat;
      hairMat.dispose();
      // A few sparse strand layers just above the surface give the outline a soft, hairy fringe.
      this.densityTex ??= makeDensityTexture();
      const dens = this.densityTex.clone();
      dens.channel = 1;
      dens.needsUpdate = true;
      const crisp = new Float32Array(hc.length);
      for (let i = 0; i < crisp.length; i += 4) {
        crisp[i] = crisp[i + 1] = crisp[i + 2] = 1;
        const u = Math.min(1, Math.max(0, (hc[i + 3] - 0.8) / 0.18)); // fuzz only well inside the hair, never on the hairline
        crisp[i + 3] = u * u * (3 - 2 * u);
      }
      const crispAttr = new THREE.BufferAttribute(crisp, 4);
      for (const h of [1.06, 1.12]) {
        const g = new THREE.BufferGeometry();
        const pa = new THREE.BufferAttribute(new Float32Array(rig.hair.length), 3);
        pa.setUsage(THREE.DynamicDrawUsage);
        g.setAttribute('position', pa);
        g.setAttribute('uv', hg.getAttribute('uv'));
        g.setAttribute('uv1', hg.getAttribute('uv1'));
        g.setAttribute('color', crispAttr);
        g.setIndex(hg.index);
        const m = new THREE.MeshStandardMaterial({
          color: 0xe6e6e6, map: tex, alphaMap: dens, roughness: 0.92, metalness: 0, envMapIntensity: 0.12,
          vertexColors: true, alphaTest: 0.55 + (h - 1) * 2.5, alphaToCoverage: true,
        });
        const mesh = new THREE.Mesh(g, m);
        mesh.renderOrder = 3;
        extra.push(mesh);
        this.hairLayers.push({ geo: g, h });
      }
    } else if (layered && rig.hairIndex.length) {
      hp.array = rig.scalp; // undercoat sits on the scalp
      hairMat.color = hairColor.clone().multiplyScalar(0.78);
      hairMat.bumpMap = null;
      hairMat.opacity = 0.85;
      this.densityTex ??= makeDensityTexture();
      // Strand layers get a crisp coverage mask (half-covered areas would otherwise turn into sparse
      // speckles); the undercoat below keeps the soft edge.
      const crisp = new Float32Array(hc.length);
      for (let i = 0; i < crisp.length; i += 4) {
        crisp[i] = hc[i]; crisp[i + 1] = hc[i + 1]; crisp[i + 2] = hc[i + 2];
        const a = hc[i + 3];
        const u = Math.min(1, Math.max(0, (a - 0.28) / 0.24));
        crisp[i + 3] = u * u * (3 - 2 * u);
      }
      const crispAttr = new THREE.BufferAttribute(crisp, 4);
      const LAYERS = 10;
      for (let l = 1; l <= LAYERS; l++) {
        const h = l / LAYERS;
        const g = new THREE.BufferGeometry();
        const pa = new THREE.BufferAttribute(new Float32Array(rig.hair.length), 3);
        pa.setUsage(THREE.DynamicDrawUsage);
        g.setAttribute('position', pa);
        g.setAttribute('uv', hg.getAttribute('uv'));
        g.setAttribute('color', crispAttr);
        g.setIndex(hg.index);
        const m = new THREE.MeshStandardMaterial({
          color: hairColor.clone().multiplyScalar(0.62 + 0.45 * h), // inner layers self-shadowed
          map: this.hairTex, alphaMap: this.densityTex,
          roughness: 0.62 + 0.12 * (1 - h), metalness: 0, envMapIntensity: 0.3,
          vertexColors: true, alphaTest: 0.06 + 0.86 * h, alphaToCoverage: true,
        });
        const mesh = new THREE.Mesh(g, m);
        mesh.renderOrder = 3;
        extra.push(mesh);
        this.hairLayers.push({ geo: g, h });
      }
    }

    group.add(shell, ...ears, hair, ...extra);
    group.traverse((o) => { o.raycast = () => { /* picked separately in hitTest */ }; });
    group.visible = this.showHead && this.displayMode === 'photo';
    this.head = group;
    this.scene.add(group);
  }

  /** Dev-only: the three.js parts, for inspection from the console. */
  debugParts(): { face: THREE.Mesh | null; head: THREE.Group | null; rig: HeadRig | null; fit: HairFit | null; render: () => void } {
    return { face: this.mesh, head: this.head, rig: this.headRig, fit: this.hairFit, render: () => { this.dirty = true; } };
  }

  /**
   * Fits the 3D hair to the person's real hair from segmented scan frames (see hairFit.ts). Afterwards
   * the 'scan' hairstyle is available. Returns false when there is no head yet.
   */
  setHairScan(views: HairFitView[]): boolean {
    if (!this.headRig || !this.headModel || !views.length) return false;
    this.hairFit = fitHair(this.headRig, views, this.edgeSkin);
    if (this.hairStyle === 'scan') {
      this.disposeHead();
      this.buildHeadMeshes(this.headModel);
      this.updateHead();
      this.fitCamera(this.basePositions);
      this.dirty = true;
    }
    return true;
  }

  hasHairScan(): boolean { return this.hairFit != null; }

  /** Face only (the scan itself) or the full generated head. */
  setHeadVisible(on: boolean): void {
    if (on === this.showHead) return;
    this.showHead = on;
    if (on && !this.head && this.headModel && this.geometry) {
      this.buildHeadMeshes(this.headModel);
      this.updateHead();
    }
    if (this.head) this.head.visible = on && this.displayMode === 'photo';
    if (on && this.headStale) this.updateHead();
    this.refreshFade();
    const yl = on ? YAW_LIMIT : FACE_ONLY_YAW_LIMIT;
    this.tYaw = clamp(this.tYaw, -yl, yl);
    if (this.basePositions.length) this.fitCamera(this.basePositions);
    this.dirty = true;
  }

  /** Switches the procedural hairstyle (rebuilds the head around the current face). */
  setHairStyle(style: HairStyle): void {
    if (style === this.hairStyle) return;
    this.hairStyle = style;
    const model = this.headModel;
    if (!model || !this.head) return;
    this.disposeHead();
    this.buildHeadMeshes(model);
    this.updateHead();
    this.fitCamera(this.basePositions);
    this.dirty = true;
  }

  private disposeHead(): void {
    if (this.head) {
      this.scene.remove(this.head);
      this.head.traverse((o) => {
        if (o instanceof THREE.Mesh) {
          o.geometry.dispose();
          const m = o.material as THREE.Material & { map?: THREE.Texture | null; bumpMap?: THREE.Texture | null; alphaMap?: THREE.Texture | null };
          // The per-build clones (bump / strand-density channels) own GPU textures that Material.dispose() leaves behind;
          // the shared base textures are cached on the viewer and reused, so those stay.
          for (const t of [m.map, m.bumpMap, m.alphaMap]) if (t && t !== this.hairTex && t !== this.densityTex) t.dispose();
          m.dispose();
        }
      });
      this.head = null;
    }
    this.headRig = null;
    this.shellGeo = this.hairGeo = null;
    this.hairLayers = [];
  }

  /** Re-fits the shell and hair to the current (edited) face. */
  private updateHead(): void {
    const rig = this.headRig;
    if (!rig || !this.shellGeo || !this.hairGeo || !this.basePositions.length) return;
    if (!this.showHead) { this.headStale = true; return; } // re-fit when shown again
    this.headStale = false;
    rig.update(this.basePositions);
    for (const { geo, h } of this.hairLayers) {
      const a = (geo.getAttribute('position') as THREE.BufferAttribute).array as Float32Array;
      const S = rig.scalp, Hh = rig.hair, cb = rig.comb;
      for (let k = 0; k < a.length; k += 3) {
        const dx = Hh[k] - S[k], dy = Hh[k + 1] - S[k + 1], dz = Hh[k + 2] - S[k + 2];
        const lean = 0.45 * Math.hypot(dx, dy, dz) * h * h; // strands lie down along the comb direction
        a[k] = S[k] + dx * h + cb[k] * lean;
        a[k + 1] = S[k + 1] + dy * h + cb[k + 1] * lean;
        a[k + 2] = S[k + 2] + dz * h + cb[k + 2] * lean;
      }
      (geo.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
      geo.computeVertexNormals();
      weldGridNormals(geo);
      geo.computeBoundingSphere();
    }
    for (const g of [this.shellGeo, this.hairGeo]) {
      (g.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
      g.computeVertexNormals();
      weldGridNormals(g);
      g.computeBoundingSphere();
    }
  }

  /** True when a head part (hair, back of the skull) is in front of the face along the current ray. */
  private headOccludes(faceDistance: number): boolean {
    if (!this.shellGeo || !this.hairGeo) return false;
    const tmp = new THREE.Mesh(this.shellGeo);
    const hits = this.raycaster.intersectObject(tmp, false);
    tmp.geometry = this.hairGeo;
    hits.push(...this.raycaster.intersectObject(tmp, false));
    return hits.some((h) => h.distance < faceDistance - 0.4);
  }

  updateTexture(img: RGBAImage): void {
    if (this.baseTex?.img === img) { this.setMap(this.baseTex.tex); return; }
    if (this.editTex?.img !== img) this.editTex = this.uploadInto(this.editTex, img);
    this.setMap(this.editTex!.tex);
  }

  private setMap(tex: THREE.DataTexture): void {
    if (this.material.map === tex) return;
    for (const m of [this.material, this.eyeMaterial, this.lipMaterial]) { m.map = tex; m.needsUpdate = true; }
    this.dirty = true;
  }

  /** Copies `img` into the slot's texture (re-created when the size changes) and marks it for upload. */
  private uploadInto(slot: { img: RGBAImage | null; tex: THREE.DataTexture } | null, img: RGBAImage): { img: RGBAImage; tex: THREE.DataTexture } {
    let tex = slot?.tex;
    if (!tex || tex.image.width !== img.width || tex.image.height !== img.height) {
      if (tex && this.material.map === tex) for (const m of [this.material, this.eyeMaterial, this.lipMaterial]) m.map = null;
      for (const m of this.originalMaterials) if ((m as THREE.MeshStandardMaterial).map === tex) (m as THREE.MeshStandardMaterial).map = null;
      tex?.dispose();
      tex = new THREE.DataTexture(new Uint8Array(img.width * img.height * 4), img.width, img.height, THREE.RGBAFormat, THREE.UnsignedByteType);
      tex.colorSpace = THREE.SRGBColorSpace;
      // Rows are flipped on the CPU (row 0 = v=1 in RGBAImage, but GPU row 0 = v=0), so no flipY.
      tex.flipY = false;
      tex.magFilter = THREE.LinearFilter;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.generateMipmaps = true;
      tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
    }
    const out = flipRowsOpaque(img.data, img.width, img.height, tex.image.data as Uint8Array);
    const m = this.edgeMask;
    if (m && m.length === img.width * img.height) {
      const [sr, sg, sb] = this.edgeSkin;
      for (let i = 0; i < m.length; i++) {
        const a = m[i];
        if (!a) continue;
        const t = a / 255, k = i * 4;
        out[k] += (sr - out[k]) * t;
        out[k + 1] += (sg - out[k + 1]) * t;
        out[k + 2] += (sb - out[k + 2]) * t;
      }
    }
    tex.needsUpdate = true;
    this.dirty = true;
    return { img, tex };
  }

  // ---------------------------------------------------------------------------------------
  // Picking
  // ---------------------------------------------------------------------------------------

  private hitTest(clientX: number, clientY: number): THREE.Intersection | null {
    if (!this.mesh) return null;
    const r = this.canvas.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) return null;
    const ndc = new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    this.updateCamera();
    this.raycaster.setFromCamera(ndc, this.camera);
    const hits = this.raycaster.intersectObject(this.mesh, false);
    const hit = hits[0] ?? null;
    if (hit && this.showHead && this.headOccludes(hit.distance)) return null;
    return hit;
  }

  /** Nearest base-mesh vertex (0..467) of the face under the pointer, or null. */
  pickVertex(clientX: number, clientY: number): number | null {
    const hit = this.hitTest(clientX, clientY);
    if (!hit?.face || !this.plan) return null;
    const cands = new Set<number>();
    for (const v of [hit.face.a, hit.face.b, hit.face.c]) for (const s of sourceVertices(this.plan, v)) cands.add(s);
    let best: number | null = null, bestD = Infinity;
    const p = this.basePositions;
    for (const i of cands) {
      const d = (p[i * 3] - hit.point.x) ** 2 + (p[i * 3 + 1] - hit.point.y) ** 2 + (p[i * 3 + 2] - hit.point.z) ** 2;
      if (d < bestD) { bestD = d; best = i; }
    }
    return best;
  }

  /** UV (OBJ convention, v=0 at chin) under the pointer, or null. */
  pickUv(clientX: number, clientY: number): { u: number; v: number } | null {
    const hit = this.hitTest(clientX, clientY);
    if (!hit?.uv) return null;
    return { u: hit.uv.x, v: hit.uv.y };
  }

  // ---------------------------------------------------------------------------------------
  // Camera
  // ---------------------------------------------------------------------------------------

  /** Turns to a named view; `zoom` > 1 moves closer (e.g. for precise healing taps). */
  setView(view: ViewName, zoom = 1, focus?: ArrayLike<number>): void {
    const a = VIEW_ANGLES[view];
    this.stopTurntable();
    this.tYaw = a.yaw;
    this.tPitch = a.pitch;
    this.tZoom = clamp(zoom, ZOOM_MIN, ZOOM_MAX);
    // Focus point (model space) becomes the orbit pivot, so zooming lands on the feature.
    if (focus) this.tPan.set(focus[0] - this.center.x, focus[1] - this.center.y, focus[2] - this.center.z);
    else this.tPan.set(0, 0, 0);
    this.snapIfReduced();
  }

  /**
   * Shape shown on the LEFT of the split (null = the scanned original). Used to compare two
   * techniques side by side. Texture stays the original one.
   */
  setSplitLeftPositions(positions: Float32Array | null): void {
    const og = this.originalGeometry, plan = this.plan;
    if (!og || !plan || !this.planTriangles) return;
    const src = positions ?? this.originalBase;
    if (!src || src.length !== this.basePositions.length) return;
    const normals = new Float32Array(src.length);
    computeNormals(src, this.planTriangles, plan.baseVertexCount, normals);
    const attr = og.getAttribute('position') as THREE.BufferAttribute;
    refinePositions(plan, src, normals, attr.array as Float32Array);
    attr.needsUpdate = true;
    og.computeVertexNormals();
    this.dirty = true;
  }

  /** Before/after split: `pos` in 0..1 = share of the width showing the original face; null = off. */
  setSplit(pos: number | null): void {
    const v = pos == null ? null : clamp(pos, 0.02, 0.98);
    if (v === this.split) return;
    this.split = v;
    this.dirty = true;
  }

  /** Small side-profile view in the lower-left corner (useful for nose and chin edits). */
  /** Localised caption of the profile inset. */
  setProfileInsetLabel(text: string): void {
    this.insetText = text;
    const sp = this.insetLabel?.querySelector('span');
    if (sp) sp.textContent = text;
  }

  setProfileInset(on: boolean): void {
    if (on === this.insetOn) return;
    this.insetOn = on;
    if (on && !this.insetLabel) {
      const l = document.createElement('div');
      l.className = 'viewer-inset';
      const sp = document.createElement('span');
      sp.textContent = this.insetText;
      l.appendChild(sp);
      l.setAttribute('aria-hidden', 'true');
      this.container.appendChild(l);
      this.insetLabel = l;
    }
    this.layoutInset();
    this.dirty = true;
  }

  private insetRect(): { x: number; y: number; s: number } {
    const s = Math.round(clamp(Math.min(this.width, this.height) * 0.3, 96, 220));
    return { x: 12, y: this.insetBottom + 12, s };
  }

  private layoutInset(): void {
    const l = this.insetLabel;
    if (!l) return;
    const { x, y, s } = this.insetRect();
    l.style.display = this.insetOn && this.split == null && !this.sideBySide ? 'block' : 'none';
    l.style.left = `${x}px`;
    l.style.bottom = `${y}px`;
    l.style.width = `${s}px`;
    l.style.height = `${s}px`;
  }

  /** Main view (+ optional split and profile inset) into the canvas. */
  private renderFrame(): void {
    const r = this.renderer, w = this.width, h = this.height;
    this.updateCamera();
    r.setViewport(0, 0, w, h);
    if (this.sideBySide && this.originalMesh && this.mesh && this.originalBase) {
      const hw = Math.floor(w / 2);
      r.setScissorTest(true);
      // Left: the scan.
      this.mesh.visible = false;
      if (this.overlay) this.overlay.visible = false;
      this.originalMesh.visible = true;
      r.setViewport(0, 0, hw, h); r.setScissor(0, 0, hw, h);
      r.render(this.scene, this.camera);
      // Right: the edit.
      this.mesh.visible = true;
      this.originalMesh.visible = false;
      r.setViewport(hw, 0, w - hw, h); r.setScissor(hw, 0, w - hw, h);
      r.render(this.scene, this.camera);
      if (this.overlay) this.overlay.visible = this.displayMode === 'photo';
      r.setScissorTest(false);
      r.setViewport(0, 0, w, h);
      this.layoutInset();
      this.drawMeasure([{ positions: this.originalBase, ox: 0, w: hw }, { positions: this.basePositions, ox: hw, w: w - hw }]);
      if (this.sbsLabels.length === 2) {
        this.sbsLabels[0].style.left = `${Math.round(hw / 2)}px`;
        this.sbsLabels[1].style.left = `${Math.round(hw + (w - hw) / 2)}px`;
      }
      return;
    }
    if (this.split != null && this.originalMesh && this.mesh) {
      const sx = Math.round(w * this.split);
      r.setScissorTest(true);
      this.mesh.visible = false;
      if (this.overlay) this.overlay.visible = false;
      this.originalMesh.visible = true;
      r.setScissor(0, 0, sx, h);
      r.render(this.scene, this.camera);
      this.mesh.visible = true;
      if (this.overlay) this.overlay.visible = this.displayMode === 'photo';
      this.originalMesh.visible = false;
      r.setScissor(sx, 0, w - sx, h);
      r.render(this.scene, this.camera);
      r.setScissorTest(false);
    } else {
      r.render(this.scene, this.camera);
    }
    this.layoutInset();
    this.drawMeasure();
    this.drawCaliper();
    if (this.insetOn && this.split == null && this.mesh) {
      const { x, y, s } = this.insetRect();
      // True side view from the subject's left, framed on the face (ignores user pan / zoom).
      const d = this.fitDistance * 1.08;
      this.insetCamera.aspect = 1;
      this.insetCamera.updateProjectionMatrix();
      const fz = this.faceCenterZ + 1;
      this.insetCamera.position.set(this.center.x + d, this.center.y - 1, fz);
      this.insetCamera.lookAt(this.center.x, this.center.y - 1, fz);
      r.setScissorTest(true);
      r.setScissor(x, y, s, s);
      r.setViewport(x, y, s, s);
      if (this.overlay) this.overlay.visible = false;
      r.render(this.scene, this.insetCamera);
      if (this.overlay) this.overlay.visible = this.displayMode === 'photo';
      r.setScissorTest(false);
      r.setViewport(0, 0, w, h);
    }
  }

  /** Current (smoothed) camera yaw in degrees; > 0 = viewing from the subject's left. */
  getYaw(): number { return this.yaw; }

  /**
   * Persistent soft glow on a feature (mouse hover). null clears it. A tap pulse temporarily
   * overrides it and the highlight comes back afterwards.
   */
  setHighlight(vertexIndices: ArrayLike<number> | null): void {
    this.highlightVerts = vertexIndices;
    if (this.pulseStart >= 0) return;
    if (vertexIndices) this.paintOverlay(vertexIndices);
    this.overlayMaterial.opacity = vertexIndices ? HOVER_OPACITY : 0;
    this.dirty = true;
  }

  /**
   * Double-tap resets the view (default). Disable it while every tap matters (healing brush), so a
   * quick second tap heals a neighbouring spot instead of being swallowed and un-zooming.
   */
  setDoubleTapReset(enabled: boolean): void {
    this.doubleTapReset = enabled;
    this.lastTap = null;
  }

  resetView(): void { this.setView('front'); }

  /** Briefly glow the given base vertices (tap-to-select feedback). */
  pulse(vertexIndices: ArrayLike<number>): void {
    if (!this.paintOverlay(vertexIndices)) return;
    this.pulseStart = performance.now();
    this.dirty = true;
  }

  /** Writes per-vertex overlay alpha for the given base vertices. Returns false if no geometry yet. */
  private paintOverlay(vertexIndices: ArrayLike<number>): boolean {
    if (!this.overlayGeometry || !this.plan) return false;
    const base = new Float32Array(this.plan.baseVertexCount);
    for (let i = 0; i < vertexIndices.length; i++) base[vertexIndices[i]] = 1;
    // Feather one ring outward so the glow has a soft edge, and respect the silhouette fade.
    const refined = refineLinear(this.plan, base, 1);
    const attr = this.overlayGeometry.getAttribute('color') as THREE.BufferAttribute;
    const arr = attr.array as Float32Array;
    const nb = this.plan.baseVertexCount;
    for (let i = 0; i < this.plan.vertexCount; i++) {
      const f = i < nb ? this.fade[i] : 1;
      arr[i * 4] = 1; arr[i * 4 + 1] = 1; arr[i * 4 + 2] = 1; arr[i * 4 + 3] = refined[i] * f;
    }
    attr.needsUpdate = true;
    return true;
  }

  /**
   * Reserve space for overlay UI (top bar, bottom buttons) so the face is framed in the clear
   * area between them instead of hiding under the chrome.
   */
  setInsets(top: number, bottom: number): void {
    const t = Math.max(0, Math.round(top)), b = Math.max(0, Math.round(bottom));
    if (t === this.insetTop && b === this.insetBottom) return;
    this.insetTop = t; this.insetBottom = b;
    this.applyViewOffset();
    if (this.basePositions.length) this.fitCamera(this.basePositions);
    this.dirty = true;
  }

  setCursor(mode: 'orbit' | 'heal'): void {
    this.healCursor = mode === 'heal';
    this.canvas.style.cursor = this.healCursor ? 'crosshair' : 'grab';
  }

  /** Mouse hover cursor: 'pointer'-like grab over a sculptable feature, default elsewhere. */
  setHoverCursor(overFeature: boolean): void {
    if (this.healCursor || this.pointers.size > 0) return;
    this.canvas.style.cursor = overFeature ? 'grab' : 'default';
  }

  /**
   * Renders standard views for a clinical report: for each view the scan (before), the edit (after)
   * and the change heat map, each composited over the viewer background; `measure` views also get the
   * measurement overlay drawn in. Restores the live view state afterwards.
   */
  async captureViews(views: (ViewName | { view: ViewName; zoom?: number; focus?: ArrayLike<number>; measure?: boolean; label?: string })[], measure: ViewName[] = []): Promise<{ view: ViewName; label?: string; before: HTMLCanvasElement; after: HTMLCanvasElement; heat: HTMLCanvasElement }[]> {
    if (!this.mesh || !this.originalMesh || !this.originalBase || !this.editedBase) return [];
    const saved = {
      yaw: this.yaw, pitch: this.pitch, zoom: this.zoom, tYaw: this.tYaw, tPitch: this.tPitch, tZoom: this.tZoom,
      pan: this.pan.clone(), tPan: this.tPan.clone(), turntable: this.turntable, mode: this.displayMode,
      sbs: this.sideBySide, split: this.split, inset: this.insetOn, measure: this.measureOn, morph: this.morphT,
      insetTop: this.insetTop, insetBottom: this.insetBottom,
    };
    // Report renders are centred on the face: no on-screen toolbar offset.
    this.insetTop = 0; this.insetBottom = 0;
    this.applyViewOffset();
    if (this.basePositions.length) this.fitCamera(this.basePositions);
    this.turntable = false;
    if (this.sideBySide) this.setSideBySide(false);
    this.split = null; this.insetOn = false; this.measureOn = false;
    if (this.morphT != null) this.setMorph(null);
    if (this.measureSvg) this.measureSvg.innerHTML = '';
    const out: { view: ViewName; label?: string; before: HTMLCanvasElement; after: HTMLCanvasElement; heat: HTMLCanvasElement }[] = [];
    const grab = async (withMeasure: Float32Array | null): Promise<HTMLCanvasElement> => {
      this.renderFrame();
      const w = this.canvas.width, h = this.canvas.height;
      const c = document.createElement('canvas');
      c.width = w; c.height = h;
      const ctx = c.getContext('2d')!;
      paintViewerBackground(ctx, w, h);
      ctx.drawImage(this.canvas, 0, 0); // same task as render (no preserveDrawingBuffer)
      if (withMeasure) {
        const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${this.width} ${this.height}">${this.measureSvgFor(withMeasure, 0, this.width)}</svg>`;
        const img = new Image();
        img.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
        try { await img.decode(); ctx.drawImage(img, 0, 0, w, h); } catch { /* overlay optional */ }
      }
      return c;
    };
    try {
      for (const spec of views) {
        const o = typeof spec === 'string' ? { view: spec } : spec;
        const view = o.view;
        const a = VIEW_ANGLES[view];
        this.yaw = this.tYaw = a.yaw; this.pitch = this.tPitch = a.pitch;
        this.zoom = this.tZoom = clamp(o.zoom ?? 1, ZOOM_MIN, ZOOM_MAX);
        if (o.focus) this.pan.set(o.focus[0] - this.center.x, o.focus[1] - this.center.y, o.focus[2] - this.center.z);
        else this.pan.set(0, 0, 0);
        this.tPan.copy(this.pan);
        const m = o.measure ?? measure.includes(view);
        // Before: the scan.
        this.setDisplayMode('photo');
        this.mesh.visible = false; this.originalMesh.visible = true;
        if (this.overlay) this.overlay.visible = false;
        const before = await grab(m ? this.originalBase : null);
        this.mesh.visible = true; this.originalMesh.visible = false;
        const after = await grab(m ? this.basePositions : null);
        this.setDisplayMode('heat');
        const heat = await grab(null);
        out.push({ view, label: o.label, before, after, heat });
      }
    } finally {
      this.setDisplayMode(saved.mode);
      this.mesh.visible = true; this.originalMesh.visible = false;
      Object.assign(this, { yaw: saved.yaw, pitch: saved.pitch, zoom: saved.zoom, tYaw: saved.tYaw, tPitch: saved.tPitch, tZoom: saved.tZoom, turntable: saved.turntable });
      this.pan.copy(saved.pan); this.tPan.copy(saved.tPan);
      this.split = saved.split; this.insetOn = saved.inset; this.measureOn = saved.measure;
      this.insetTop = saved.insetTop; this.insetBottom = saved.insetBottom;
      this.applyViewOffset();
      if (this.basePositions.length) this.fitCamera(this.basePositions);
      if (saved.sbs) this.setSideBySide(true);
      if (saved.morph != null) this.setMorph(saved.morph);
      this.dirty = true;
    }
    return out;
  }

  /** PNG of the current view composited over the viewer background, with a small wordmark. */
  async snapshot(): Promise<Blob> {
    await ensureCanvasFonts(['500 24px Mitr'], 'CHOM Face Studio simulation'); // before renderFrame(): the draw below must stay in one task
    this.renderFrame();
    const w = this.canvas.width, h = this.canvas.height;
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    const ctx = c.getContext('2d')!;
    paintViewerBackground(ctx, w, h);
    // Must happen in the same task as render() (no preserveDrawingBuffer).
    ctx.drawImage(this.canvas, 0, 0);
    const fs = Math.max(12, Math.round(h * 0.022));
    ctx.font = `500 ${fs}px Mitr, system-ui, sans-serif`;
    ctx.fillStyle = 'rgba(236,210,160,0.75)';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    ctx.fillText('CHOM Face Studio · simulation', w - fs, h - fs);
    return new Promise((resolve, reject) => c.toBlob((b) => (b ? resolve(b) : reject(new Error('Snapshot failed'))), 'image/png'));
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.resizeObserver.disconnect();
    this.canvas.removeEventListener('pointerdown', this.onPointerDown);
    this.canvas.removeEventListener('pointermove', this.onPointerMove);
    this.canvas.removeEventListener('pointerup', this.onPointerUp);
    this.canvas.removeEventListener('pointercancel', this.onPointerUp);
    this.canvas.removeEventListener('wheel', this.onWheel);
    this.canvas.removeEventListener('pointerleave', this.onPointerLeave);
    this.canvas.removeEventListener('contextmenu', this.onContextMenu);
    cancelAnimationFrame(this.hoverRaf);
    this.canvas.removeEventListener('webglcontextlost', this.onContextLost);
    this.canvas.removeEventListener('webglcontextrestored', this.onContextRestored);
    this.disposeGeometry();
    this.baseTex?.tex.dispose();
    this.editTex?.tex.dispose();
    this.baseTex = this.editTex = null;
    this.material.dispose();
    this.eyeMaterial.dispose();
    this.lipMaterial.dispose();
    for (const m of this.originalMaterials) m.dispose();
    this.insetLabel?.remove();
    this.measureSvg?.remove();
    this.caliperSvg?.remove();
    this.wireMat?.dispose();
    this.pointsMat?.dispose();
    if (this.wireMesh) this.scene.remove(this.wireMesh);
    if (this.pointsObj) this.scene.remove(this.pointsObj);
    for (const l of this.sbsLabels) l.remove();
    this.overlayMaterial.dispose();
    this.hairTex?.dispose();
    this.densityTex?.dispose();
    this.photoHairTex?.dispose();
    this.skinHeadTex?.dispose();
    this.envTarget.dispose();
    this.pmrem.dispose();
    this.renderer.dispose();
    // Release the GL context now rather than at GC, so repeated "Start over" sessions don't pile up
    // live contexts (browsers cap them at ~16 and then drop the oldest).
    this.renderer.forceContextLoss();
    this.canvas.remove();
  }

  // ---------------------------------------------------------------------------------------
  // Internals
  // ---------------------------------------------------------------------------------------

  private disposeGeometry(): void {
    if (this.mesh) this.scene.remove(this.mesh);
    if (this.overlay) this.scene.remove(this.overlay);
    if (this.originalMesh) this.scene.remove(this.originalMesh);
    this.disposeHead();
    // uv / colour / index are shared with `geometry`; only the position buffer is ours.
    this.originalGeometry?.deleteAttribute('uv');
    this.originalGeometry?.deleteAttribute('color');
    this.originalGeometry?.setIndex(null);
    this.originalGeometry?.dispose();
    this.originalGeometry = null;
    this.originalMesh = null;
    this.geometry?.dispose();
    this.overlayGeometry?.dispose();
    this.geometry = this.overlayGeometry = null;
    this.mesh = this.overlay = null;
  }

  private fitCamera(positions: Float32Array): void {
    const b = bounds(positions);
    // Frame the whole head (chin to crown), orbiting around a point between face and skull centre.
    const rigOn = this.showHead ? this.headRig : null;
    let top = rigOn ? Math.max(b.max[1], rigOn.crownY) : b.max[1];
    if (rigOn && rigOn.hairIndex.length) {
      const hp = rigOn.hair, ha = rigOn.hairAlpha;
      for (let k = 0; k < ha.length; k++) if (ha[k] > 0.3 && hp[k * 3 + 1] + 0.8 > top) top = hp[k * 3 + 1] + 0.8;
    }
    const faceCz = (b.min[2] + b.max[2]) / 2;
    this.faceCenterZ = faceCz;
    const pivotZ = rigOn ? (faceCz + rigOn.frame.center[2]) / 2 : faceCz;
    this.center.set((b.min[0] + b.max[0]) / 2, (b.min[1] + top) / 2, pivotZ);
    b.max[2] += faceCz - pivotZ; // the nose is further in front of the pivot
    const h = (top - b.min[1]) * 1.1;
    const w = (b.max[0] - b.min[0]) * 1.25;
    const t = Math.tan((FOV / 2) * DEG);
    const aspect = (this.sideBySide ? Math.floor(this.width / 2) : this.width) / this.height;
    // Only the clear band between the insets is available vertically.
    const avail = Math.max(0.35, (this.height - this.insetTop - this.insetBottom) / this.height);
    const dV = h / 2 / (t * avail);
    const dH = w / 2 / (t * aspect);
    // Distance is measured to the centre; add the front half-depth so the nose never clips the frame.
    this.fitDistance = Math.max(dV, dH) + (b.max[2] - b.min[2]) / 2;
    this.dirty = true;
  }

  private resize(): void {
    const r = this.container.getBoundingClientRect();
    const w = Math.max(1, Math.round(r.width)), h = Math.max(1, Math.round(r.height));
    if (w === this.width && h === this.height) return;
    this.width = w; this.height = h;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.applyViewOffset();
    if (this.basePositions.length) this.fitCamera(this.basePositions);
    this.dirty = true;
  }

  /**
   * Shift the projected image so the orbit centre lands in the middle of the clear band:
   * a view offset of -s px moves the rendered content down by s px without changing the FOV.
   */
  private applyViewOffset(): void {
    const shift = (this.insetTop - this.insetBottom) / 2;
    const pw = this.sideBySide ? Math.floor(this.width / 2) : this.width; // pane width
    this.camera.aspect = pw / this.height;
    if (Math.abs(shift) < 0.5) this.camera.clearViewOffset();
    else this.camera.setViewOffset(pw, this.height, 0, -shift, pw, this.height);
    this.camera.updateProjectionMatrix();
  }

  private updateCamera(): void {
    const d = this.fitDistance / this.zoom;
    const y = this.yaw * DEG, p = this.pitch * DEG;
    const cx = this.center.x + this.pan.x, cy = this.center.y + this.pan.y, cz = this.center.z + this.pan.z;
    this.camera.position.set(
      cx + d * Math.cos(p) * Math.sin(y),
      cy + d * Math.sin(p),
      cz + d * Math.cos(p) * Math.cos(y),
    );
    this.camera.lookAt(cx, cy, cz);
  }

  private loop = (now: number): void => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.loop);
    const dt = Math.min(0.05, (now - this.lastFrame) / 1000);
    this.lastFrame = now;
    let active = false;

    if (this.turntable) {
      // Gentle idle sway: amplitude eases in after a short pause so the first frame is frontal.
      const t = (now - this.turntableT0) / 1000;
      const amp = 24 * Math.min(1, Math.max(0, (t - 0.8) / 1.6));
      this.tYaw = amp * Math.sin(Math.max(0, t - 0.8) * 0.55);
      active = true;
    }

    // Critically-damped-ish exponential smoothing, frame-rate independent.
    const k = 1 - Math.exp(-dt * 10);
    const dy = this.tYaw - this.yaw, dp = this.tPitch - this.pitch, dz = this.tZoom - this.zoom;
    if (Math.abs(dy) > 0.01 || Math.abs(dp) > 0.01 || Math.abs(dz) > 0.0005) {
      this.yaw += dy * k; this.pitch += dp * k; this.zoom += dz * k;
      active = true;
    }
    if (this.pan.distanceToSquared(this.tPan) > 1e-6) {
      this.pan.lerp(this.tPan, k);
      active = true;
    }

    if (this.pulseStart >= 0) {
      const t = (now - this.pulseStart) / 1000;
      const dur = 0.9;
      if (t >= dur) {
        this.pulseStart = -1;
        // Restore the hover highlight the pulse temporarily replaced.
        if (this.highlightVerts) { this.paintOverlay(this.highlightVerts); this.overlayMaterial.opacity = HOVER_OPACITY; }
        else this.overlayMaterial.opacity = 0;
      } else {
        this.overlayMaterial.opacity = 0.42 * Math.sin(Math.PI * (t / dur));
      }
      active = true;
    }

    if (active || this.dirty) {
      this.dirty = false;
      this.renderFrame();
    }
  };

  private stopTurntable(): void {
    if (this.turntable) {
      this.turntable = false;
      this.tYaw = this.yaw;
    }
    if (!this.interacted) {
      this.interacted = true;
      this.opts.onInteract?.();
    }
  }

  private snapIfReduced(): void {
    if (this.opts.reducedMotion) {
      this.yaw = this.tYaw; this.pitch = this.tPitch; this.zoom = this.tZoom;
      this.pan.copy(this.tPan);
    }
    this.dirty = true;
  }

  private onPointerDown = (e: PointerEvent): void => {
    this.canvas.setPointerCapture(e.pointerId);
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    this.stopTurntable();
    if (this.pointers.size === 1) {
      // Taps (select / heal) are left-button only for a mouse.
      this.tap = e.pointerType !== 'mouse' || e.button === 0 ? { x: e.clientX, y: e.clientY, t: performance.now(), moved: 0 } : null;
      this.drag = 'orbit';
      this.dragStart = null;
      if (e.pointerType === 'mouse') {
        // Mouse: right-drag orbits, middle / Shift+left pans, left-drag on the face sculpts it.
        if (e.button === 1 || (e.button === 0 && e.shiftKey)) this.drag = 'pan';
        else if (e.button === 0 && !this.healCursor && this.opts.onSculptStart) {
          const vertex = this.pickVertex(e.clientX, e.clientY);
          if (vertex != null) { this.drag = 'sculpt-pending'; this.dragStart = { x: e.clientX, y: e.clientY, vertex }; }
        }
      }
      if (!this.healCursor) this.canvas.style.cursor = this.drag === 'pan' ? 'move' : 'grabbing';
    } else {
      this.tap = null;
      const [a, b] = [...this.pointers.values()];
      this.pinch = { dist: Math.hypot(a.x - b.x, a.y - b.y) || 1, zoom: this.tZoom };
    }
  };

  private onPointerMove = (e: PointerEvent): void => {
    const prev = this.pointers.get(e.pointerId);
    if (!prev) {
      // No button held: mouse hover, coalesced to one callback per frame.
      if (e.pointerType === 'mouse' && this.opts.onHover && this.pointers.size === 0) {
        this.hoverPos = { x: e.clientX, y: e.clientY };
        if (!this.hoverRaf) {
          this.hoverRaf = requestAnimationFrame(() => {
            this.hoverRaf = 0;
            const p = this.hoverPos;
            if (p && this.pointers.size === 0) this.opts.onHover?.(p.x, p.y);
          });
        }
      }
      return;
    }
    const dx = e.clientX - prev.x, dy = e.clientY - prev.y;
    prev.x = e.clientX; prev.y = e.clientY;
    if (this.pointers.size === 1) {
      if (this.tap) this.tap.moved += Math.abs(dx) + Math.abs(dy);
      if (this.drag === 'sculpt-pending' && this.dragStart) {
        const tx = e.clientX - this.dragStart.x, ty = e.clientY - this.dragStart.y;
        if (Math.hypot(tx, ty) < SCULPT_THRESHOLD_PX) return;
        this.drag = this.opts.onSculptStart?.(this.dragStart.vertex) ? 'sculpt' : 'orbit';
        if (this.drag === 'sculpt') this.tap = null;
      }
      if (this.drag === 'sculpt' && this.dragStart) {
        this.opts.onSculptMove?.(e.clientX - this.dragStart.x, e.clientY - this.dragStart.y);
        return;
      }
      if (this.drag === 'pan') {
        // Move the orbit centre in the camera plane so the face follows the mouse.
        const d = this.fitDistance / this.zoom;
        const cmPerPx = (2 * d * Math.tan((FOV / 2) * DEG)) / this.height;
        const y = this.yaw * DEG;
        this.tPan.x -= dx * cmPerPx * Math.cos(y);
        this.tPan.z += dx * cmPerPx * Math.sin(y);
        this.tPan.y += dy * cmPerPx;
        if (this.tPan.length() > PAN_LIMIT_CM) this.tPan.setLength(PAN_LIMIT_CM);
        this.snapIfReduced();
        return;
      }
      // Dragging right turns the face to its right (camera moves toward -X): yaw decreases.
      const sens = 0.36 / Math.max(1, this.zoom * 0.8);
      const yl = this.showHead ? YAW_LIMIT : FACE_ONLY_YAW_LIMIT;
      this.tYaw = clamp(this.tYaw - dx * sens, -yl, yl);
      this.tPitch = clamp(this.tPitch + dy * sens * 0.8, -PITCH_LIMIT, PITCH_LIMIT);
      this.snapIfReduced();
    } else if (this.pointers.size === 2 && this.pinch) {
      const [a, b] = [...this.pointers.values()];
      const dist = Math.hypot(a.x - b.x, a.y - b.y) || 1;
      this.tZoom = clamp(this.pinch.zoom * (dist / this.pinch.dist), ZOOM_MIN, ZOOM_MAX);
      this.snapIfReduced();
    }
  };

  private onPointerUp = (e: PointerEvent): void => {
    if (!this.pointers.has(e.pointerId)) return;
    this.pointers.delete(e.pointerId);
    if (this.canvas.hasPointerCapture(e.pointerId)) this.canvas.releasePointerCapture(e.pointerId);
    if (this.pointers.size < 2) this.pinch = null;
    if (this.canvas.style.cursor === 'grabbing' || this.canvas.style.cursor === 'move') this.canvas.style.cursor = 'grab';
    const wasSculpt = this.drag === 'sculpt';
    this.drag = 'orbit';
    this.dragStart = null;
    if (wasSculpt) { this.tap = null; this.opts.onSculptEnd?.(); return; }
    const tap = this.tap;
    this.tap = null;
    if (e.type !== 'pointerup' || !tap || this.pointers.size > 0) return;
    const now = performance.now();
    if (tap.moved > 10 || now - tap.t > 400) return;
    const last = this.lastTap;
    if (this.doubleTapReset && last && now - last.t < 320 && Math.hypot(e.clientX - last.x, e.clientY - last.y) < 36) {
      this.lastTap = null;
      this.resetView();
      return;
    }
    this.lastTap = { x: e.clientX, y: e.clientY, t: now };
    this.opts.onTap?.(e.clientX, e.clientY);
  };

  private onWheel = (e: WheelEvent): void => {
    e.preventDefault();
    this.stopTurntable();
    this.tZoom = clamp(this.tZoom * Math.exp(-e.deltaY * 0.0015), ZOOM_MIN, ZOOM_MAX);
    this.snapIfReduced();
  };

  private onPointerLeave = (e: PointerEvent): void => {
    if (e.pointerType !== 'mouse') return;
    this.hoverPos = null;
    this.opts.onHoverEnd?.();
  };

  /** Right-drag orbits, so the browser menu must not open over the face. */
  private onContextMenu = (e: Event): void => { e.preventDefault(); };

  private onContextLost = (e: Event): void => { e.preventDefault(); };
  private onContextRestored = (): void => {
    if (this.disposed) return;
    if (this.baseTex) this.baseTex.tex.needsUpdate = true;
    if (this.editTex) this.editTex.tex.needsUpdate = true;
    // The PMREM environment lived in the lost context: rebuild it.
    this.envTarget.dispose();
    const room = new RoomEnvironment();
    this.envTarget = this.pmrem.fromScene(room, 0.04);
    room.dispose();
    this.scene.environment = this.envTarget.texture;
    this.dirty = true;
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Reorders the refined triangle index so eye and lip triangles form contiguous material groups
 * (0 = skin, 1 = eyes, 2 = lips), chosen by triangle-centroid UV inside the landmark contours.
 */
function groupFeatureTriangles(geo: THREE.BufferGeometry, baseUvs: Float32Array, baseCount: number): void {
  const index = geo.index!;
  const idx = index.array as Uint16Array | Uint32Array;
  const uv = geo.getAttribute('uv') as THREE.BufferAttribute;
  const poly = (ids: readonly number[]) => ids.filter((i) => i < baseCount).map((i) => [baseUvs[i * 2], baseUvs[i * 2 + 1]] as const);
  const eyes = [poly(LM.eyeLeft), poly(LM.eyeRight)];
  const lips = poly(LM.lipsOuter);
  const buckets: number[][] = [[], [], []];
  for (let t = 0; t < idx.length; t += 3) {
    let u = 0, v = 0;
    for (let k = 0; k < 3; k++) { u += uv.getX(idx[t + k]); v += uv.getY(idx[t + k]); }
    u /= 3; v /= 3;
    const g = eyes.some((p) => inPolygon(u, v, p)) ? 1 : inPolygon(u, v, lips) ? 2 : 0;
    buckets[g].push(idx[t], idx[t + 1], idx[t + 2]);
  }
  const sorted = [...buckets[0], ...buckets[1], ...buckets[2]];
  for (let i = 0; i < sorted.length; i++) idx[i] = sorted[i];
  index.needsUpdate = true;
  geo.clearGroups();
  let start = 0;
  buckets.forEach((b, g) => { if (b.length) geo.addGroup(start, b.length, g); start += b.length; });
}

function inPolygon(x: number, y: number, pts: readonly (readonly [number, number])[]): boolean {
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [xi, yi] = pts[i], [xj, yj] = pts[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

/** Average skin colour (sRGB 0..255) sampled around the cheeks and forehead in the texture. */
function sampleSkin(model: FaceModel): [number, number, number] {
  const { width: w, height: h, data } = model.texture;
  let r = 0, g = 0, b = 0, n = 0;
  for (const i of [LM.cheekLeft, LM.cheekRight, LM.forehead, 205, 425]) {
    const cx = Math.round(model.uvs[i * 2] * (w - 1)), cy = Math.round((1 - model.uvs[i * 2 + 1]) * (h - 1));
    for (let y = cy - 6; y <= cy + 6; y++) for (let x = cx - 6; x <= cx + 6; x++) {
      if (x < 0 || y < 0 || x >= w || y >= h) continue;
      const k = (y * w + x) * 4;
      r += data[k]; g += data[k + 1]; b += data[k + 2]; n++;
    }
  }
  return n ? [r / n, g / n, b / n] : [200, 160, 135];
}

/**
 * Rasterises the per-vertex silhouette fade into texture space (GPU row order: row 0 = v=0) as a blend
 * weight toward skin: 0 well inside the face, rising to 255 at the edge.
 */
function buildEdgeMask(uvs: Float32Array, tris: Uint16Array, fade: Float32Array, W: number, H: number): Uint8Array {
  const mask = new Uint8Array(W * H);
  const wv = new Float32Array(fade.length);
  for (let i = 0; i < fade.length; i++) wv[i] = smoothstep01((0.97 - fade[i]) / 0.7);
  for (let t = 0; t < tris.length; t += 3) {
    const a = tris[t], b = tris[t + 1], c = tris[t + 2];
    if (Math.max(wv[a], wv[b], wv[c]) < 0.004) continue;
    const ax = uvs[a * 2] * (W - 1), ay = uvs[a * 2 + 1] * (H - 1);
    const bx = uvs[b * 2] * (W - 1), by = uvs[b * 2 + 1] * (H - 1);
    const cx = uvs[c * 2] * (W - 1), cy = uvs[c * 2 + 1] * (H - 1);
    const den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    if (Math.abs(den) < 1e-9) continue;
    const x0 = Math.max(0, Math.floor(Math.min(ax, bx, cx)) - 1), x1 = Math.min(W - 1, Math.ceil(Math.max(ax, bx, cx)) + 1);
    const y0 = Math.max(0, Math.floor(Math.min(ay, by, cy)) - 1), y1 = Math.min(H - 1, Math.ceil(Math.max(ay, by, cy)) + 1);
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const l1 = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / den;
      const l2 = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / den;
      const l3 = 1 - l1 - l2;
      if (l1 < -0.02 || l2 < -0.02 || l3 < -0.02) continue;
      const v = Math.round(255 * Math.min(1, Math.max(0, l1 * wv[a] + l2 * wv[b] + l3 * wv[c])));
      const k = y * W + x;
      if (v > mask[k]) mask[k] = v;
    }
  }
  return mask;
}

function smoothstep01(x: number): number {
  const t = Math.min(1, Math.max(0, x));
  return t * t * (3 - 2 * t);
}

/** Skin colour (sRGB 0..255) just inside the face silhouette, blended with the cheeks, for the head. */
function sampleEdgeSkin(model: FaceModel, fade: Float32Array): [number, number, number] {
  const { width: w, height: h, data } = model.texture;
  let r = 0, g = 0, b = 0, n = 0;
  for (let i = 0; i < fade.length; i++) {
    if (fade[i] < 0.55 || fade[i] > 0.97) continue;
    const x = Math.round(model.uvs[i * 2] * (w - 1)), y = Math.round((1 - model.uvs[i * 2 + 1]) * (h - 1));
    const k = (y * w + x) * 4;
    if (data[k + 3] < 200) continue;
    r += data[k]; g += data[k + 1]; b += data[k + 2]; n++;
  }
  const cheek = sampleSkin(model);
  if (!n) return cheek;
  const lum = (c: number[]) => 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2];
  const edge = [r / n, g / n, b / n];
  // Edge pixels can be shadowed in the photo: don't let them be much darker than the cheeks.
  // Mostly the edge colour (what the head must continue), lifted only if the edge is very dark (shadow).
  // Hue from the edge (what the head continues), brightness close to the face so the head never reads
  // as a darker shell around a lighter mask.
  const mix = [0, 1, 2].map((c) => 0.5 * edge[c] + 0.5 * cheek[c]);
  const lift = Math.max(1, (1.0 * lum(cheek)) / Math.max(1, lum(mix)));
  return mix.map((c) => Math.min(255, c * lift)) as [number, number, number];
}

/**
 * Hair colour (sRGB 0..255) from the frontal photo, sampled just above the forehead. Null when there
 * is no photo or the patch looks like skin / background rather than hair (then a natural dark brown).
 */
function sampleHairColor(model: FaceModel): [number, number, number] | null {
  const f = model.frontal;
  if (!f || f.landmarks.length < 468 * 3) return null;
  const { width: W, height: H, data } = f.image;
  const tx = f.landmarks[LM.foreheadTop * 3] * W, ty = f.landmarks[LM.foreheadTop * 3 + 1] * H;
  const cy = f.landmarks[LM.chin * 3 + 1] * H;
  const faceH = Math.abs(cy - ty);
  const faceW = Math.abs(f.landmarks[454 * 3] - f.landmarks[234 * 3]) * W;
  const px: [number, number, number, number][] = [];
  for (let y = Math.round(ty - 0.3 * faceH); y <= Math.round(ty - 0.1 * faceH); y += 2) {
    for (let x = Math.round(tx - 0.18 * faceW); x <= Math.round(tx + 0.18 * faceW); x += 2) {
      if (x < 0 || y < 0 || x >= W || y >= H) continue;
      const k = (y * W + x) * 4;
      px.push([data[k], data[k + 1], data[k + 2], 0.3 * data[k] + 0.59 * data[k + 1] + 0.11 * data[k + 2]]);
    }
  }
  if (px.length < 30) return null;
  px.sort((a, b) => a[3] - b[3]);
  const mid = px.slice(Math.floor(px.length * 0.3), Math.floor(px.length * 0.7));
  const avg = [0, 1, 2].map((c) => mid.reduce((s, p) => s + p[c], 0) / mid.length) as [number, number, number];
  const skin = sampleSkin(model);
  const lum = (c: number[]) => 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2];
  return lum(avg) < 0.72 * lum(skin) ? avg : null;
}

function shadeColors(shade: Float32Array): Float32Array {
  const c = new Float32Array(shade.length * 3);
  for (let i = 0; i < shade.length; i++) c[i * 3] = c[i * 3 + 1] = c[i * 3 + 2] = shade[i];
  return c;
}

/** The lat-long grid duplicates the seam column and the pole rows: give them shared normals. */
function weldGridNormals(g: THREE.BufferGeometry): void {
  const nrm = g.getAttribute('normal') as THREE.BufferAttribute;
  const pos = g.getAttribute('position') as THREE.BufferAttribute;
  const map = new Map<string, number[]>();
  for (let i = 0; i < pos.count; i++) {
    const key = `${pos.getX(i).toFixed(3)},${pos.getY(i).toFixed(3)},${pos.getZ(i).toFixed(3)}`;
    const l = map.get(key);
    if (l) l.push(i); else map.set(key, [i]);
  }
  const a = nrm.array as Float32Array;
  for (const l of map.values()) {
    if (l.length < 2) continue;
    let x = 0, y = 0, z = 0;
    for (const i of l) { x += a[i * 3]; y += a[i * 3 + 1]; z += a[i * 3 + 2]; }
    const len = Math.hypot(x, y, z) || 1;
    for (const i of l) { a[i * 3] = x / len; a[i * 3 + 1] = y / len; a[i * 3 + 2] = z / len; }
  }
  nrm.needsUpdate = true;
}

/**
 * Strand-density map for the stacked hair layers (alpha in green, as three.js alphaMap reads it):
 * elongated strand clumps along v with random lengths (alpha = how far up the layers a strand reaches),
 * over a dense low undercoat.
 */
function makeDensityTexture(): THREE.DataTexture {
  const S = 128;
  const a = new Float32Array(S * S);
  let seed = 987654;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
  for (let i = 0; i < S * S; i++) a[i] = 0.05 + 0.12 * rnd();
  for (let n = 0; n < 1400; n++) {
    const cx = rnd() * S, cy = rnd() * S, len = 0.55 + 0.45 * rnd();
    const rx = 1.1 + rnd() * 0.9, ry = 3 + rnd() * 5;
    for (let y = Math.floor(cy - ry); y <= Math.ceil(cy + ry); y++) for (let x = Math.floor(cx - rx); x <= Math.ceil(cx + rx); x++) {
      const dx = (x - cx) / rx, dy = (y - cy) / ry, d = dx * dx + dy * dy;
      if (d > 1) continue;
      const k = ((y + S) % S) * S + ((x + S) % S);
      const v = len * (1 - 0.5 * d); // tapered strand tip
      if (v > a[k]) a[k] = v;
    }
  }
  const data = new Uint8Array(S * S * 4);
  for (let i = 0; i < S * S; i++) { const g = Math.round(255 * a[i]); data[i * 4] = data[i * 4 + 1] = data[i * 4 + 2] = g; data[i * 4 + 3] = 255; }
  const tex = new THREE.DataTexture(data, S, S, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2.4, 5);
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

/** Procedural strand texture: fine streaks along v (crown → ends), clumped, with slow waves. */
function makeHairTexture(): THREE.DataTexture {
  const W = 512, H = 512;
  const data = new Uint8Array(W * H * 4);
  let seed = 1234567;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
  const col = new Float32Array(W), clump = new Float32Array(W), phase = new Float32Array(W);
  for (let x = 0; x < W; x++) { col[x] = rnd(); phase[x] = rnd() * 6.28; }
  for (let x = 0; x < W; x++) {
    let s = 0;
    for (let k = -6; k <= 6; k++) s += col[(x + k + W) % W];
    clump[x] = s / 13;
  }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const wave = Math.sin((y / H) * 6.28 * 3 + phase[x]) * 0.08;
    const v = 0.5 + 0.32 * col[x] + 0.35 * (clump[x] - 0.5) + wave;
    const g = Math.max(0, Math.min(255, Math.round(255 * Math.min(1, v))));
    const k = (y * W + x) * 4;
    data[k] = data[k + 1] = data[k + 2] = g; data[k + 3] = 255;
  }
  const tex = new THREE.DataTexture(data, W, H, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}
