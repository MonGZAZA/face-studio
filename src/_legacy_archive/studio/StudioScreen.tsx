/**
 * The editing studio: full-bleed 3D (or photo) preview on top, bottom sheet with feature tabs
 * and sliders. Orchestrates the edit engine (shape), skin runner (texture), photo renderer and
 * FaceViewer, with undo/redo history and natural-limits feedback.
 *
 * Performance: slider moves are coalesced to one history preview per animation frame; shape
 * apply runs in render (fast), skin retouch runs in a worker (latest-wins). The photo warp runs at
 * reduced resolution, throttled to ~11 fps, while a slider or Looks tween is active, and once at
 * full resolution when it settles.
 *
 * Slider values: the engine reports `effective` in slider units (its soft knee is inverted), so the
 * thumb shows what is really applied and writing it back reproduces the same face.
 */
import {
  useCallback, useEffect, useMemo, useReducer, useRef, useState, type CSSProperties, type PointerEvent as RPointerEvent } from 'react';
import type { ApplyResult, EditEngine, EditParams, FaceModel, FeatureId, HealSpot, Preset } from '../core/types';
import { createImage, toCanvas, type RGBAImage } from '../core/image';
import { shareOrDownload } from './deliver';
import { createEditEngine, NOSE_SHAPES } from '../edit';
import { balanceFeature, NOSE_BALANCE, PROFILE_BALANCE } from '../edit/suggest';
import { createPhotoRenderer, createPreviewPhotoRenderer } from '../photo';
import { FaceViewer } from './FaceViewer';
import { LM } from '../core/landmarks';
import { HAIR_STYLES, type HairStyle } from './head';
import {
  canRedo, canUndo, currentDoc, emptyDoc, historyReducer, initHistory, isPristine, type StudioDoc,
} from './history';
import { runParamTween, type TweenHandle } from './tween';
import { throttle } from './throttle';
import { createSkinRunner, type SkinRunner } from './skinRunner';
import { FEATURE_ORDER, FEATURE_VIEW, FEATURE_ZOOM, PROFILE_FEATURES } from './featureViews';
import { sculptMapping, sculptParams } from './sculpt';
import { containToImage, nearestLandmark } from './photoPick';
import { track } from '../core/analytics';
import { ensureCanvasFonts } from '../ui/canvasFonts';
import { getLang, tr, useLang } from '../i18n';
import { lazy, Suspense } from 'react';
const LiveMirror = lazy(() => import('../live/LiveMirror').then((m) => ({ default: m.LiveMirror })));
import { LangSwitch } from '../ui/LangSwitch';
import { LocalLooksStore, makeThumbnail, newLookId, type SavedLook } from '../chom/looksStore';
import { formatPrice, matchProcedures, type ProcedureMatch } from '../chom/procedures';
import { FeatureProcedures, ProceduresSection, SavedLooksSection } from './chomPanels';
import { AnalysisPanel } from './AnalysisPanel';
import { depthEvidence, depthEvidenceText } from '../analysis/depthEvidence';
import { PlannerSection } from './PlannerSection';
import type { Technique } from '../chom/techniques';
import { RECOVERY_STAGES, applySwelling, editedFeatures, stageNote } from '../chom/recovery';
import { buildReport } from './report';
import { buildClinicalReport } from './clinicalReport';
import { downloadText, faceMeasurementsJson, faceMeshPly } from './meshExport';
import { buildLookMessage, chomPlanUrl, chomTarget, sendLookToChom } from '../chom/bridge';
import { GuidesOverlay } from './GuidesOverlay';
import { Tour, tourDone, type TourStep } from './Tour';
import { computeMetrics, setMetricsCalibration } from '../analysis/metrics';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { thaiProfilePrior } from '../reconstruct/populationPrior';
import { downloadScanLog, getLastScanLog, isDebugEnabled } from '../scan/scanLog';
import { LooksPanel, PanelHeader, RefineSubnav, ShapePanel, SkinPanel, tabLabel, type TabId } from './panels';
import type { SliderPhase } from '../ui/Slider';
import { Dialog } from '../ui/Dialog';
import { Toast, useToasts } from '../ui/Toast';
import { NaturalnessMeter } from '../ui/NaturalnessMeter';
import { HoldButton, Segmented, Switch } from '../ui/controls';
import { safeStorage, useReducedMotion } from '../ui/hooks';
import { currentPrefetchPolicy } from '../prefetch';
import {
  IconBack, IconCamera, IconClose, IconCompare, IconCube, IconPhoto, IconRedo, IconReset, IconRotate, IconShare, IconSplit, IconUndo,
} from '../ui/icons';

export interface StudioScreenProps {
  model: FaceModel;
  onExit(): void;
  onRetake?(): void;
  /**
   * Lets the app route the system Back gesture / browser Back to the studio's own Back (which
   * confirms before discarding edits). Called with null on unmount.
   */
  bindBack?(fn: (() => void) | null): void;
}

type ViewMode = '3d' | 'photo';
type SkinKey = 'clearBlemishes' | 'smooth' | 'evenTone' | 'wrinkles' | 'pigment';

const AUTO_SKIN = { clearBlemishes: 0.9, smooth: 0.35, evenTone: 0.3, wrinkles: 0.35, pigment: 0.4 };
const HEAL_RADIUS_UV = 0.014;
/** Viewer zoom while healing, so a fingertip covers a spot rather than half the forehead. */
const HEAL_ZOOM = 1.8;

/** A look is active when every one of its own sliders is at the look's value (others are free). */
function presetActive(target: EditParams, params: EditParams): boolean {
  const keys = Object.keys(target);
  return keys.length > 0 && keys.every((k) => Math.abs((target[k] ?? 0) - (params[k] ?? 0)) <= 0.02);
}
const PRESET_MS = 400;
const COACH_KEY = 'chom.studio.coach.v1';

/** True on a device with a mouse / trackpad (hover + fine pointer). */
function hasFinePointer(): boolean {
  try { return window.matchMedia('(hover: hover) and (pointer: fine)').matches; } catch { return false; }
}

function safeApply(engine: EditEngine, params: EditParams, natural: boolean, model: FaceModel): ApplyResult {
  try {
    return engine.apply(params, { natural });
  } catch (err) {
    console.error('Edit engine failed', err);
    return { positions: model.positions, effective: params, naturalness: 100, notes: [] };
  }
}

export function StudioScreen({ model, onExit, onRetake, bindBack }: StudioScreenProps) {
  const reduced = useReducedMotion();
  const lang = useLang();

  // ---- Engines (once per model) -------------------------------------------------------
  const engine = useMemo(() => createEditEngine(model), [model]);
  const photo = useMemo(() => {
    try { return createPhotoRenderer(model); } catch (err) { console.warn('Photo view unavailable', err); return null; }
  }, [model]);
  // Reduced-resolution twin used while a slider moves (built lazily on first use).
  const photoPreview = useRef<{ r: ReturnType<typeof createPreviewPhotoRenderer>; out: RGBAImage | null } | null>(null);
  const controlsById = useMemo(() => new Map(engine.controls.map((c) => [c.id, c])), [engine]);

  const featureControls = useMemo(() => {
    const m = new Map<FeatureId, string[]>();
    for (const f of engine.features) m.set(f.id, f.controlIds.filter((id) => controlsById.has(id)));
    return m;
  }, [engine, controlsById]);

  const tabs = useMemo<TabId[]>(() => {
    const shape = FEATURE_ORDER.filter((f) => f !== 'skin' && (featureControls.get(f)?.length ?? 0) > 0);
    // Features the engine knows that aren't in our default order still get a tab.
    for (const f of engine.features) if (f.id !== 'skin' && !shape.includes(f.id) && f.controlIds.length) shape.push(f.id);
    // Skin (acne removal, a headline feature) right after Looks, so it is visible without scrolling the tabs.
    return [...(engine.presets.length ? (['looks'] as TabId[]) : []), 'skin', ...shape, 'analysis'];
  }, [engine, featureControls]);

  const vertsByFeature = useMemo(() => {
    const m = new Map<FeatureId, number[]>();
    const n = model.positions.length / 3;
    for (let i = 0; i < n; i++) {
      const f = engine.featureOfVertex(i);
      const arr = m.get(f);
      if (arr) arr.push(i); else m.set(f, [i]);
    }
    return m;
  }, [engine, model]);

  // ---- Document + history -------------------------------------------------------------
  const [hist, dispatch] = useReducer(historyReducer, undefined, () => initHistory());
  const doc = currentDoc(hist);
  const [natural, setNatural] = useState(true);
  const result = useMemo(() => safeApply(engine, doc.params, natural, model), [engine, doc.params, natural, model]);
  // The profile metrics are calibrated so that the starting face of this capture (typical Thai profile for thin captures, generic face for wide scans) sits mid-range.
  useMemo(() => setMetricsCalibration(model.stats.profilePrior === 'thai' ? thaiProfilePrior() : CANONICAL_POSITIONS), [model]);
  const metricsBefore = useMemo(() => computeMetrics(model.positions), [model]);
  const metricsAfter = useMemo(() => computeMetrics(result.positions), [result.positions]);

  const liveDoc = useRef<StudioDoc>(doc);
  const pendingDoc = useRef<StudioDoc | null>(null);
  const frame = useRef(0);
  const tween = useRef<TweenHandle | null>(null);

  // The live mirror's hand-and-hair model (16 MB) is fetched while the studio is idle, so the first "See it live" starts fast: cold start
  // 1.9 s against 0.35-0.4 s for later opens with the model cached locally; on a real network the download is the bigger share. Not on
  // Save-Data or a slow connection (prefetch.ts).
  useEffect(() => {
    if (!currentPrefetchPolicy().tracker) return;
    const run = () => { import('../live/occlusion').then((m) => m.prefetchSegmenterModel()).catch(() => { /* optional */ }); };
    if (typeof window.requestIdleCallback === 'function') { const id = window.requestIdleCallback(run, { timeout: 8000 }); return () => window.cancelIdleCallback?.(id); }
    const id = window.setTimeout(run, 3000); return () => window.clearTimeout(id);
  }, []);
  useEffect(() => { if (!pendingDoc.current) liveDoc.current = currentDoc(hist); }, [hist]);
  useEffect(() => () => { cancelAnimationFrame(frame.current); tween.current?.cancel(); }, []);

  /** Live update without a history entry, coalesced to one dispatch per frame. */
  const preview = useCallback((d: StudioDoc) => {
    liveDoc.current = d;
    pendingDoc.current = d;
    if (frame.current) return;
    frame.current = requestAnimationFrame(() => {
      frame.current = 0;
      const p = pendingDoc.current;
      pendingDoc.current = null;
      if (p) dispatch({ type: 'preview', doc: p });
    });
  }, []);

  const commit = useCallback((d: StudioDoc) => {
    cancelAnimationFrame(frame.current);
    frame.current = 0;
    pendingDoc.current = null;
    liveDoc.current = d;
    dispatch({ type: 'commit', doc: d });
  }, []);

  const cancelTween = () => { tween.current?.cancel(); tween.current = null; };

  // ---- UI state -----------------------------------------------------------------------
  const refineTabs = useMemo<TabId[]>(() => {
    const shape = tabs.filter((t) => t !== 'looks' && t !== 'analysis' && t !== 'skin');
    const ordered: TabId[] = [...shape];
    if (tabs.includes('skin')) ordered.push('skin');
    if (tabs.includes('looks')) ordered.push('looks');
    return ordered;
  }, [tabs]);
  const [tab, setTab] = useState<TabId>(() => (tabs.includes('analysis') ? 'analysis' : tabs[0]));
  const [lastRefineTab, setLastRefineTab] = useState<TabId>(() => (refineTabs.includes('nose') ? 'nose' : refineTabs[0] ?? tabs[0]));
  useEffect(() => {
    if (tab !== 'analysis') setLastRefineTab(tab);
  }, [tab]);
  // Sculpted 3D plaster/model on the warm limestone gallery stage is the centerpiece on arrival.
  const [mode, setMode] = useState<ViewMode>('3d');
  const [liveOn, setLiveOn] = useState(false);
  /** Phones: the 3D view options (head / hair / display / camera views) live in a panel behind a "View" button. */
  const [viewOpen, setViewOpen] = useState(false);
  useEffect(() => {
    if (!viewOpen) return;
    // Tap anywhere outside the panel (and its button) to close it.
    const close = (e: PointerEvent) => { if ((e.target as HTMLElement | null)?.closest('.view-panel, .view-toggle')) return; setViewOpen(false); };
    document.addEventListener('pointerdown', close, true);
    return () => document.removeEventListener('pointerdown', close, true);
  }, [viewOpen]);
  const [comparing, setComparing] = useState(false);
  const [split, setSplit] = useState(false);
  const [splitPos, setSplitPos] = useState(0.5);
  const [healMode, setHealMode] = useState(false);
  const [sheetCollapsed, setSheetCollapsed] = useState(false);
  const [meterOpen, setMeterOpen] = useState(false);
  const [confirm, setConfirm] = useState<null | 'limits' | 'exit'>(null);
  const [flash, setFlash] = useState<Record<string, number>>({});
  const [coach, setCoach] = useState(() => !safeStorage.get(COACH_KEY));
  const [ripples, setRipples] = useState<{ id: number; x: number; y: number }[]>([]);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const [busyShare, setBusyShare] = useState(false);
  const [autoBusy, setAutoBusy] = useState(false);
  /** True while a slider is being dragged or a Looks tween runs (photo view renders a cheap preview). */
  const interacting = useRef(false);
  const [settleTick, setSettleTick] = useState(0);
  const { toast, show: showToast, hide: hideToast } = useToasts();

  // ---- Skin retouch (worker) ----------------------------------------------------------
  const [skinTex, setSkinTex] = useState<RGBAImage | null>(null);
  const [blemishCount, setBlemishCount] = useState<number | null>(null);
  const runner = useRef<SkinRunner | null>(null);

  useEffect(() => {
    const r = createSkinRunner(model, (img) => setSkinTex(img), (msg) => console.warn('Skin retouch:', msg));
    runner.current = r;
    let alive = true;
    r.ready.then((b) => { if (alive) setBlemishCount(b.length); });
    return () => { alive = false; r.dispose(); runner.current = null; };
  }, [model]);

  // The double-eyelid crease is a shape control in the UI but is drawn by the skin engine.
  const creaseValue = Math.max(0, doc.params['eyes.crease'] ?? 0);
  const dimpleValue = Math.max(0, doc.params['lips.dimples'] ?? 0);
  const skinRequest = useMemo(() => ({ ...doc.skin, eyelidCrease: creaseValue, dimples: dimpleValue }), [doc.skin, creaseValue, dimpleValue]);
  useEffect(() => { runner.current?.request(skinRequest); }, [skinRequest]);

  // ---- 3D viewer ----------------------------------------------------------------------
  const stageRef = useRef<HTMLDivElement>(null);
  const viewerHost = useRef<HTMLDivElement>(null);
  const viewer = useRef<FaceViewer | null>(null);
  const tapHandler = useRef<(x: number, y: number) => void>(() => {});
  // Mouse handlers live in refs so the viewer (created once) always calls the latest closure.
  const mouse = useRef({
    hover: (_x: number, _y: number) => {},
    hoverEnd: () => {},
    sculptStart: (_v: number) => false as boolean,
    sculptMove: (_dx: number, _dy: number) => {},
    sculptEnd: () => {},
  });
  const finePointer = useMemo(hasFinePointer, []);
  const debug = useMemo(isDebugEnabled, []);

  const dismissCoach = useCallback(() => {
    setCoach(false);
    safeStorage.set(COACH_KEY, '1');
  }, []);

  // Procedural hairstyle on the 3D head (remembered on this device). Default: short.
  const [hairStyle, setHairStyle] = useState<HairStyle>(() => {
    const v = safeStorage.get('fs.hairStyle') as HairStyle | null;
    return v && HAIR_STYLES.includes(v) ? v : 'short';
  });
  // Face only by default (always open with the clean scanned face, never auto-loading procedural hair).
  const [showHead, setShowHead] = useState<boolean>(false);
  const showHeadRef = useRef(showHead);
  showHeadRef.current = showHead;
  useEffect(() => { viewer.current?.setHeadVisible(showHead); }, [showHead]);
  const pickHairStyle = useCallback((style: HairStyle) => {
    setHairStyle(style);
    safeStorage.set('fs.hairStyle', style);
  }, []);
  // Clinic-style viewer: photo / clay / change heat map, standard views, before -> after slider.
  const [displayMode, setDisplayMode] = useState<'photo' | 'clay' | 'wire' | 'points' | 'heat'>('photo');
  useEffect(() => { viewer.current?.setDisplayMode(displayMode); }, [displayMode]);
  const [measureOn, setMeasureOn] = useState(false);
  const [sideBySide, setSideBySide] = useState(false);
  useEffect(() => {
    const v = viewer.current;
    if (!v) return;
    v.setSideBySide(sideBySide && mode === '3d');
    v.setSideBySideLabels(tr('Before'), tr('After'));
    v.setProfileInsetLabel(tr('Profile'));
  }, [sideBySide, mode, lang]);
  useEffect(() => { viewer.current?.setMeasureOverlay(measureOn && mode === '3d', getLang() === 'th'); }, [measureOn, mode, lang]);
  const [morph, setMorph] = useState(100);
  useEffect(() => { viewer.current?.setMorph(morph >= 100 ? null : morph / 100); }, [morph]);
  // 'idle' | 'fitting' | 'ready' | 'failed': capturing the real hair from the scan frames.
  const [hairScan, setHairScan] = useState<'idle' | 'fitting' | 'ready' | 'failed'>('idle');
  const hairStyleRef = useRef(hairStyle);
  hairStyleRef.current = hairStyle;
  useEffect(() => {
    viewer.current?.setHairStyle(hairStyle);
  }, [hairStyle]);

  // Segment the hair in a few scan frames and fit the 3D hair to it ("My hair"), in the background.
  useEffect(() => {
    const views = model.hairViews;
    // Only needed for the full head; it also loads a second engine, so skip it in face-only mode.
    if (!views?.length || !showHead) return;
    let cancelled = false;
    setHairScan('fitting');
    (async () => {
      try {
        const { segmentHair } = await import('../scan/hairSegmenter');
        const fitViews = [];
        for (const v of views) {
          const m = await segmentHair(v.image);
          if (cancelled) return;
          fitViews.push({ image: v.image, mask: m.mask, sim: v.sim });
        }
        // The viewer may still be building the head: retry briefly.
        for (let i = 0; i < 20 && !cancelled; i++) {
          if (viewer.current?.setHairScan(fitViews)) break;
          await new Promise((r) => setTimeout(r, 150));
        }
        if (cancelled) return;
        setHairScan('ready');
        const pref = safeStorage.get('fs.hairStyle');
        if (!pref || pref === 'scan' || pref === 'short') setHairStyle('scan');
        track('hair_scan', { views: views.length });
      } catch (err) {
        console.warn('[hair] could not capture the hair from the scan', err);
        if (!cancelled) setHairScan('failed');
      }
    })();
    return () => { cancelled = true; };
  }, [model, showHead]);

  useEffect(() => {
    let v!: FaceViewer;
    try {
      v = new FaceViewer(viewerHost.current!, {
        reducedMotion: reduced,
        onTap: (x, y) => tapHandler.current(x, y),
        onInteract: dismissCoach,
        onHover: (x, y) => mouse.current.hover(x, y),
        onHoverEnd: () => mouse.current.hoverEnd(),
        onSculptStart: (v) => mouse.current.sculptStart(v),
        onSculptMove: (dx, dy) => mouse.current.sculptMove(dx, dy),
        onSculptEnd: () => mouse.current.sculptEnd(),
      });
      v.setHairStyle(hairStyleRef.current);
      v.setHeadVisible(showHeadRef.current);
      v.setModel(model);
      if (import.meta.env.DEV) Object.assign(window as object, { __viewer: v, __model: model }); // dev-only inspection
    } catch (err) {
      console.error(err);
      try { v?.dispose(); } catch { /* half-built viewer: free what exists */ }
      setViewerError('3D preview needs WebGL, which isn’t available on this browser.');
      return;
    }
    viewer.current = v;
    return () => { v.dispose(); viewer.current = null; };
    // `reduced` is read once at creation; toggling it mid-session doesn't need a new renderer.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model, dismissCoach]);

  // Recovery preview (Analysis tab): swelling for the chosen healing stage on the edited areas.
  const [recoveryIdx, setRecoveryIdx] = useState(RECOVERY_STAGES.length - 1);
  const editedMap = useMemo(() => editedFeatures(doc.params, (id) => engine.controls.find((c) => c.id === id)?.feature), [doc.params, engine]);
  const recoveryDay = RECOVERY_STAGES[recoveryIdx].day;
  const recoveryOn = tab === 'analysis' && recoveryDay < 365 && editedMap.size > 0;
  const displayPositions = useMemo(
    () => (recoveryOn ? applySwelling(result.positions, model.triangles, (i) => engine.featureOfVertex(i), editedMap, recoveryDay) : result.positions),
    [recoveryOn, result.positions, model.triangles, engine, editedMap, recoveryDay],
  );
  // ---- Technique comparison (A on the left of the split, B on the right) ---------------------
  const [compareSel, setCompareSel] = useState<Technique[]>([]);
  const [techCompare, setTechCompare] = useState<{ a: Technique; b: Technique } | null>(null);
  /** Current edits with a technique's features replaced by the technique (same rule as Looks). */
  const paramsWith = useCallback((t: Technique): EditParams => {
    const featOf = (k: string) => engine.controls.find((c) => c.id === k)?.feature;
    const feats = new Set(Object.keys(t.params).map(featOf));
    const out: EditParams = {};
    for (const [k, v] of Object.entries(doc.params)) if (!feats.has(featOf(k))) out[k] = v;
    return Object.assign(out, t.params);
  }, [doc.params, engine]);
  const comparePos = useMemo(() => (techCompare ? {
    a: safeApply(engine, paramsWith(techCompare.a), natural, model).positions,
    b: safeApply(engine, paramsWith(techCompare.b), natural, model).positions,
  } : null), [techCompare, engine, paramsWith, natural, model]);
  const editedPositions = comparePos ? comparePos.b : displayPositions;
  const shownPositions = comparing ? model.positions : editedPositions;
  useEffect(() => { viewer.current?.setSplitLeftPositions(comparePos ? comparePos.a : null); }, [comparePos]);
  const [showGuides, setShowGuides] = useState(false);
  const guidePx = useMemo(() => {
    if (!showGuides || !photo) return null;
    try { return photo.projectEdited(comparing ? model.positions : displayPositions); } catch { return null; }
  }, [showGuides, photo, comparing, model.positions, displayPositions]);
  const shownTexture = comparing ? model.texture : (skinTex ?? model.texture);
  useEffect(() => { viewer.current?.updatePositions(shownPositions); }, [shownPositions]);
  useEffect(() => { viewer.current?.updateTexture(shownTexture); }, [shownTexture]);
  useEffect(() => {
    viewer.current?.setSplit(split && mode === '3d' && !comparing ? splitPos : null);
  }, [split, splitPos, mode, comparing]);

  useEffect(() => {
    if (!coach) return;
    const t = window.setTimeout(dismissCoach, 6000);
    return () => window.clearTimeout(t);
  }, [coach, dismissCoach]);

  useEffect(() => {
    const v = viewer.current;
    if (!v) return;
    v.setCursor(healMode ? 'heal' : 'orbit');
    // Every tap heals while the brush is on: a quick second tap must not reset the view.
    v.setDoubleTapReset(!healMode);
  }, [healMode]);

  // Frame the face in the clear band between the top controls and the bottom buttons.
  const stageRowRef = useRef<HTMLDivElement>(null);
  const stageActionsRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;
    const measure = () => {
      const s = stage.getBoundingClientRect();
      // Top: below the lowest toolbar row (stage row, Face/Head + hair row, display/views row, legend).
      let top = stageRowRef.current ? stageRowRef.current.getBoundingClientRect().bottom - s.top + 6 : 0;
      for (const el of stage.querySelectorAll('.hair-row, .view-row, .heat-legend')) {
        // On phones the rows sit in the View panel (static, an overlay): it must not push the face down.
        if (getComputedStyle(el).position !== 'absolute') continue;
        const r = el.getBoundingClientRect();
        if (r.height > 0) top = Math.max(top, r.bottom - s.top + 6);
      }
      // Bottom: above the bottom buttons and the before/after slider.
      let bottom = stageActionsRef.current ? s.bottom - stageActionsRef.current.getBoundingClientRect().top + 4 : 0;
      const morphEl = stage.querySelector('.morph-bar');
      if (morphEl) { const r = morphEl.getBoundingClientRect(); if (r.height > 0) bottom = Math.max(bottom, s.bottom - r.top + 4); }
      viewer.current?.setInsets(top, bottom);
    };
    measureRef.current = measure;
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(stage);
    const raf = requestAnimationFrame(measure); // rows mount after this effect
    return () => { ro.disconnect(); cancelAnimationFrame(raf); measureRef.current = null; };
  }, [model, mode, displayMode]);

  // Edits (a slider drag dispatches one per frame) rarely change the toolbar layout: re-measure only when a row that
  // affects the insets appeared or disappeared (a cheap DOM count, no layout read), coalesced to one frame.
  const measureRef = useRef<(() => void) | null>(null);
  const layoutSig = useRef('');
  useEffect(() => {
    const stage = stageRef.current;
    if (!stage || !measureRef.current) return;
    const sig = `${stage.querySelectorAll('.hair-row, .view-row, .heat-legend, .morph-bar').length}`;
    if (sig === layoutSig.current) return;
    layoutSig.current = sig;
    const raf = requestAnimationFrame(() => measureRef.current?.());
    return () => cancelAnimationFrame(raf);
  }, [doc]);

  // ---- Photo view ---------------------------------------------------------------------
  const photoEdited = useRef<HTMLCanvasElement>(null);
  const photoOriginal = useRef<HTMLCanvasElement>(null);
  const originalDrawn = useRef(false);
  const photoOut = useMemo(() => (photo ? createImage(photo.width, photo.height) : null), [photo]);
  // One ImageData over photoOut's own buffer (no 3.7 MB copy + allocation per frame).
  const photoImageData = useMemo(() => {
    if (!photoOut || typeof ImageData === 'undefined') return null;
    try { return new ImageData(photoOut.data as Uint8ClampedArray<ArrayBuffer>, photoOut.width, photoOut.height); } catch { return null; }
  }, [photoOut]);
  const previewCanvas = useRef<HTMLCanvasElement | null>(null);

  /** Full-resolution render into the edited canvas. */
  const renderPhotoFull = useCallback((positions: Float32Array, tex: RGBAImage) => {
    const canvas = photoEdited.current;
    if (!photo || !photoOut || !canvas) return;
    try {
      photo.render(positions, tex, photoOut);
      if (photoImageData) {
        if (canvas.width !== photoOut.width || canvas.height !== photoOut.height) { canvas.width = photoOut.width; canvas.height = photoOut.height; }
        canvas.getContext('2d')?.putImageData(photoImageData, 0, 0);
      } else {
        toCanvas(photoOut, canvas);
      }
    } catch (err) { console.error('Photo render failed', err); }
  }, [photo, photoOut, photoImageData]);

  /** Reduced-resolution render drawn scaled into the edited canvas (live drags). */
  const renderPhotoPreview = useCallback((positions: Float32Array, tex: RGBAImage) => {
    const canvas = photoEdited.current;
    if (!photo || !canvas) return;
    try {
      if (!photoPreview.current) {
        const r = createPreviewPhotoRenderer(model);
        photoPreview.current = { r, out: r ? createImage(r.width, r.height) : null };
      }
      const { r, out } = photoPreview.current;
      if (!r || !out) { renderPhotoFull(positions, tex); return; }
      r.render(positions, tex, out);
      const pc = (previewCanvas.current ??= document.createElement('canvas'));
      toCanvas(out, pc);
      if (canvas.width !== photo.width || canvas.height !== photo.height) { canvas.width = photo.width; canvas.height = photo.height; }
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(pc, 0, 0, canvas.width, canvas.height);
    } catch (err) { console.error('Photo preview failed', err); }
  }, [photo, model, renderPhotoFull]);

  const photoThrottle = useMemo(() => throttle(renderPhotoPreview, 90), [renderPhotoPreview]);
  useEffect(() => () => photoThrottle.cancel(), [photoThrottle]);

  // While comparing techniques the "original" photo canvas shows technique A.
  useEffect(() => {
    if (!photo || !photoOriginal.current || !comparePos) return;
    try {
      const out = createImage(photo.width, photo.height);
      photo.render(comparePos.a, model.texture, out);
      toCanvas(out, photoOriginal.current);
      originalDrawn.current = false; // redraw the real original afterwards
    } catch (err) { console.error('Photo render failed', err); }
  }, [comparePos, photo, model]);

  useEffect(() => {
    if (comparePos || mode !== 'photo' || !photo || originalDrawn.current || !photoOriginal.current) return;
    try {
      const out = createImage(photo.width, photo.height);
      photo.render(model.positions, model.texture, out);
      toCanvas(out, photoOriginal.current);
      originalDrawn.current = true;
    } catch (err) { console.error('Photo render failed', err); }
  }, [mode, photo, model, comparePos]);

  useEffect(() => {
    if (mode !== 'photo' || !photo) return;
    const tex = skinTex ?? model.texture;
    if (interacting.current) { photoThrottle(editedPositions, tex); return; }
    // Settled (release, undo, tween end, skin result): one full-resolution frame.
    photoThrottle.cancel();
    renderPhotoFull(editedPositions, tex);
  }, [mode, photo, photoThrottle, renderPhotoFull, editedPositions, skinTex, model, settleTick]);

  /** Marks the start / end of a live interaction; the end re-renders the photo at full resolution. */
  const setInteracting = useCallback((on: boolean) => {
    if (interacting.current === on) return;
    interacting.current = on;
    if (!on) setSettleTick((t) => t + 1);
  }, []);

  // ---- Naturalness notes -> toast -----------------------------------------------------
  const lastNote = useRef('');
  useEffect(() => {
    const n = result.notes[0] ?? '';
    if (n && n !== lastNote.current) showToast(n, 'limit');
    lastNote.current = n;
  }, [result.notes, showToast]);

  // ---- Actions ------------------------------------------------------------------------
  /** Centre of each feature on the scanned face (camera focus point). */
  const featureCenters = useMemo(() => {
    const m = new Map<FeatureId, [number, number, number]>();
    const p = model.positions;
    for (const [f, verts] of vertsByFeature) {
      let x = 0, y = 0, z = 0;
      for (const i of verts) { x += p[i * 3]; y += p[i * 3 + 1]; z += p[i * 3 + 2]; }
      const n = verts.length || 1;
      m.set(f, [x / n, y / n, z / n]);
    }
    return m;
  }, [model, vertsByFeature]);

  const selectTab = useCallback((t: TabId, opts: { rotate?: boolean; pulse?: boolean } = {}) => {
    setTab(t);
    track('feature_select', { tab: t });
    setMeterOpen(false);
    if (t !== 'skin') setHealMode(false);
    setSheetCollapsed(false);
    const v = viewer.current;
    if (!v) return;
    v.setProfileInset(t !== 'looks' && t !== 'analysis' && PROFILE_FEATURES.has(t));
    if (opts.rotate !== false) {
      if (t === 'looks' || t === 'skin' || t === 'analysis') v.setView('front');
      else v.setView(FEATURE_VIEW[t], FEATURE_ZOOM[t], featureCenters.get(t));
    }
    if (opts.pulse !== false && t !== 'looks' && t !== 'skin' && t !== 'analysis') {
      const verts = vertsByFeature.get(t);
      if (verts) v.pulse(verts);
    }
  }, [vertsByFeature, featureCenters]);

  const handleParam = useCallback((id: string, v: number, phase: SliderPhase) => {
    if (phase === 'start') { cancelTween(); setInteracting(true); return; }
    const base = liveDoc.current;
    const next: StudioDoc = { ...base, params: { ...base.params, [id]: v } };
    if (phase === 'move') { preview(next); return; }
    setInteracting(false);
    // Release: if natural limits held this control back, snap it to what is really applied
    // (`effective` is in slider units, so this is exactly the value the thumb already shows).
    const r = safeApply(engine, next.params, natural, model);
    const eff = r.effective[id] ?? 0;
    if (r.notes.length > 0 && Math.abs(eff - v) > 0.02) {
      next.params = { ...next.params, [id]: eff };
      setFlash((f) => ({ ...f, [id]: (f[id] ?? 0) + 1 }));
      showToast(r.notes[0], 'limit');
    }
    track('edit_commit', { control: id, limited: r.notes.length > 0 });
    commit(next);
  }, [engine, natural, model, preview, commit, showToast, setInteracting]);

  const handleSkin = useCallback((key: SkinKey, v: number, phase: SliderPhase) => {
    if (phase === 'start') return;
    const base = liveDoc.current;
    const next: StudioDoc = { ...base, skin: { ...base.skin, [key]: v } };
    if (phase === 'move') preview(next); else commit(next);
  }, [preview, commit]);

  /**
   * Looks combine: a look only replaces the features it is about (e.g. Refined nose replaces the
   * nose sliders and keeps hand-made lip or jaw edits), and tapping an active look removes it.
   * "Natural you" (p = null) is the explicit reset of every shape slider.
   */
  const applyPreset = useCallback((p: Preset | null) => {
    cancelTween();
    const from = liveDoc.current.params;
    const skin = liveDoc.current.skin;
    let to: EditParams;
    let msg: string | null = null;
    if (!p) {
      to = {};
    } else if (presetActive(p.params, from)) {
      to = { ...from };
      for (const k of Object.keys(p.params)) delete to[k];
      msg = `${p.label} removed`;
    } else {
      const feats = new Set(Object.keys(p.params).map((k) => controlsById.get(k)?.feature));
      to = {};
      for (const [k, v] of Object.entries(from)) if (!feats.has(controlsById.get(k)?.feature)) to[k] = v;
      Object.assign(to, p.params);
      msg = `${p.label} added · tap again to remove`;
    }
    setInteracting(true);
    track('look_apply', { look: p?.id ?? 'natural' });
    tween.current = runParamTween(from, to, reduced ? 0 : PRESET_MS,
      (params) => preview({ params, skin }),
      (params) => { tween.current = null; setInteracting(false); commit({ params, skin }); });
    if (msg) showToast(msg, 'success');
  }, [reduced, preview, commit, showToast, controlsById, setInteracting]);

  /** Animates to exactly `to` for the given controls (others untouched): used by "Balance". */
  const applyBalanced = useCallback((controls: string[], targets: string[], label: string, track_id: string) => {
    const cur = liveDoc.current.params;
    const r = balanceFeature(engine, cur, controls, targets);
    const to: EditParams = { ...cur };
    let changed = false;
    for (const id of controls) {
      const v = r.params[id] ?? 0;
      if (Math.abs(v - (cur[id] ?? 0)) > 0.02) changed = true;
      if (Math.abs(v) < 0.02) delete to[id]; else to[id] = v;
    }
    if (!changed) { showToast(tr('Already balanced'), 'info'); return; }
    cancelTween();
    const skin = liveDoc.current.skin;
    setInteracting(true);
    track('look_apply', { look: track_id, fixed: r.fixed.length });
    tween.current = runParamTween(cur, to, reduced ? 0 : PRESET_MS,
      (params) => preview({ params, skin }),
      (params) => { tween.current = null; setInteracting(false); commit({ params, skin }); });
    showToast(`${label} · ${tr('undo to go back')}`, 'success');
  }, [engine, reduced, preview, commit, showToast, setInteracting]);

  const autoSkin = useCallback(async () => {
    if (autoBusy) return;
    const base = liveDoc.current;
    commit({ ...base, skin: { ...base.skin, ...AUTO_SKIN } });
    track('skin_auto');
    setAutoBusy(true);
    try {
      const blemishes = runner.current ? await runner.current.ready : [];
      const n = blemishes.length + base.skin.heals.length;
      showToast(n > 0 ? `${n} spot${n === 1 ? '' : 's'} cleared` : 'Skin refined, naturally', 'success');
    } finally {
      setAutoBusy(false);
    }
  }, [commit, showToast, autoBusy]);

  const addHeal = useCallback((spot: HealSpot) => {
    const base = liveDoc.current;
    commit({ ...base, skin: { ...base.skin, heals: [...base.skin.heals, spot] } });
    track('heal');
  }, [commit]);

  const clearHeals = useCallback(() => {
    const base = liveDoc.current;
    commit({ ...base, skin: { ...base.skin, heals: [] } });
  }, [commit]);

  const resetFeature = useCallback((f: FeatureId) => {
    cancelTween();
    const base = liveDoc.current;
    if (f === 'skin') { commit({ ...base, skin: emptyDoc().skin }); return; }
    const ids = new Set(featureControls.get(f) ?? []);
    const params: EditParams = {};
    for (const [k, v] of Object.entries(base.params)) if (!ids.has(k)) params[k] = v;
    commit({ ...base, params });
  }, [commit, featureControls]);

  const resetAll = useCallback(() => {
    cancelTween();
    commit(emptyDoc());
    showToast('Back to your natural face · Undo anytime', 'info');
  }, [commit, showToast]);

  const undo = useCallback(() => { cancelTween(); setInteracting(false); pendingDoc.current = null; dispatch({ type: 'undo' }); }, [setInteracting]);
  const redo = useCallback(() => { cancelTween(); setInteracting(false); pendingDoc.current = null; dispatch({ type: 'redo' }); }, [setInteracting]);

  // Tap on the face: heal a spot, or select the feature under the finger.
  tapHandler.current = (x, y) => {
    dismissCoach();
    const v = viewer.current;
    if (!v) return;
    if (healMode && tab === 'skin') {
      const uv = v.pickUv(x, y);
      if (!uv) return;
      addHeal({ u: uv.u, v: uv.v, radius: HEAL_RADIUS_UV });
      const r = stageRef.current?.getBoundingClientRect();
      if (r) {
        const id = performance.now();
        setRipples((rs) => [...rs, { id, x: x - r.left, y: y - r.top }]);
        window.setTimeout(() => setRipples((rs) => rs.filter((q) => q.id !== id)), 650);
      }
      try { navigator.vibrate?.(10); } catch { /* unsupported */ }
      return;
    }
    const vi = v.pickVertex(x, y);
    if (vi == null) return;
    const f = engine.featureOfVertex(vi);
    if (!tabs.includes(f)) return;
    selectTab(f, { rotate: f !== tab });
    if (f === tab) { const verts = vertsByFeature.get(f); if (verts) v.pulse(verts); }
  };

  // ---- Photo view: zoom onto the selected feature (like the 3D camera does) ----------------
  const [photoZoomOff, setPhotoZoomOff] = useState(false);
  const [photoZoomStyle, setPhotoZoomStyle] = useState<CSSProperties | undefined>(undefined);
  useEffect(() => { setPhotoZoomOff(false); }, [tab]);
  const [stageSize, setStageSize] = useState(0);
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setStageSize(el.clientWidth * 10000 + el.clientHeight));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  useEffect(() => {
    const fr = model.frontal, view = stageRef.current?.querySelector('.photo-view') as HTMLElement | null;
    const z = tab !== 'looks' && tab !== 'skin' && tab !== 'analysis' ? FEATURE_ZOOM[tab as FeatureId] ?? 1 : 1;
    const inPhoto = mode === 'photo' && !!photo;
    if (!inPhoto || split || photoZoomOff || !fr || !view || z <= 1.01) { setPhotoZoomStyle(undefined); return; }
    const verts = vertsByFeature.get(tab as FeatureId);
    if (!verts?.length) { setPhotoZoomStyle(undefined); return; }
    // Feature centre in photo pixels -> container pixels (object-fit: contain).
    let fx = 0, fy = 0;
    for (const i of verts) { fx += fr.landmarks[i * 3]; fy += fr.landmarks[i * 3 + 1]; }
    fx = (fx / verts.length) * fr.image.width; fy = (fy / verts.length) * fr.image.height;
    const cw = view.clientWidth, ch = view.clientHeight;
    const s = Math.min(cw / fr.image.width, ch / fr.image.height);
    const px = (cw - fr.image.width * s) / 2 + fx * s, py = (ch - fr.image.height * s) / 2 + fy * s;
    // Scale about the feature, then move it to the middle of the visible band.
    setPhotoZoomStyle({ transformOrigin: `${px}px ${py}px`, transform: `translate(${cw / 2 - px}px, ${ch * 0.47 - py}px) scale(${z})` });
  }, [tab, mode, photo, split, photoZoomOff, model, vertsByFeature, stageSize]);

  /** Photo pixel -> nearest landmark (vertex) under a client point, or null. */
  const photoVertexAt = (clientX: number, clientY: number): number | null => {
    const canvas = photoEdited.current, fr = model.frontal;
    if (!canvas || !fr) return null;
    const p = containToImage(canvas.getBoundingClientRect(), fr.image.width, fr.image.height, clientX, clientY);
    return p ? nearestLandmark(fr.landmarks, fr.image.width, fr.image.height, p.x, p.y) : null;
  };

  // Mouse on the photo: hover label + drag-to-sculpt, same as in 3D (the photo is a frontal view).
  const photoDrag = useRef<{ x: number; y: number; id: number; started: boolean; vertex: number } | null>(null);
  const suppressPhotoClick = useRef(false);
  const onPhotoPointerDown = (e: RPointerEvent<HTMLDivElement>) => {
    if (e.pointerType !== 'mouse' || e.button !== 0 || split || healMode) return;
    const vi = photoVertexAt(e.clientX, e.clientY);
    if (vi == null) return;
    photoDrag.current = { x: e.clientX, y: e.clientY, id: e.pointerId, started: false, vertex: vi };
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const onPhotoPointerMove = (e: RPointerEvent<HTMLDivElement>) => {
    if (e.pointerType !== 'mouse') return;
    const d = photoDrag.current;
    if (d && d.id === e.pointerId) {
      const dx = e.clientX - d.x, dy = e.clientY - d.y;
      if (!d.started) {
        if (Math.hypot(dx, dy) < 4) return;
        d.started = mouse.current.sculptStart(d.vertex);
        if (!d.started) { photoDrag.current = null; return; }
      }
      // The zoomed photo shows the face larger: convert screen px back to unzoomed px.
      const z = photoZoomStyle ? FEATURE_ZOOM[tab as FeatureId] ?? 1 : 1;
      mouse.current.sculptMove(dx / z, dy / z);
      return;
    }
    if (split || healMode) { setHoverTip(null); return; }
    const vi = photoVertexAt(e.clientX, e.clientY);
    const f = vi == null ? null : engine.featureOfVertex(vi);
    const r = stageRef.current?.getBoundingClientRect();
    setHoverTip(f && tabs.includes(f) && r ? { label: tabLabelText(f), x: e.clientX - r.left, y: e.clientY - r.top } : null);
    (e.currentTarget as HTMLElement).style.cursor = f && tabs.includes(f) ? 'grab' : 'default';
  };
  const onPhotoPointerUp = (e: RPointerEvent<HTMLDivElement>) => {
    const d = photoDrag.current;
    if (!d || d.id !== e.pointerId) return;
    photoDrag.current = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    if (d.started) { suppressPhotoClick.current = true; mouse.current.sculptEnd(); }
  };

  /** Tap on the photo view: select the feature under the finger using the photo's own landmarks. */
  const onPhotoTap = (e: { clientX: number; clientY: number }) => {
    if (suppressPhotoClick.current) { suppressPhotoClick.current = false; return; } // end of a sculpt drag
    dismissCoach();
    const canvas = photoEdited.current, fr = model.frontal;
    if (!canvas || !fr || split) return;
    const p = containToImage(canvas.getBoundingClientRect(), fr.image.width, fr.image.height, e.clientX, e.clientY);
    if (!p) return;
    const vi = nearestLandmark(fr.landmarks, fr.image.width, fr.image.height, p.x, p.y);
    if (vi == null) return;
    const f = engine.featureOfVertex(vi);
    if (!tabs.includes(f)) return;
    selectTab(f, { rotate: false, pulse: false });
    const r = stageRef.current?.getBoundingClientRect();
    if (r) {
      const id = performance.now();
      setRipples((rs) => [...rs, { id, x: e.clientX - r.left, y: e.clientY - r.top }]);
      window.setTimeout(() => setRipples((rs) => rs.filter((q) => q.id !== id)), 650);
    }
    showToast(`${tabLabelText(f)} ✓`, 'info');
  };

  // ---- Mouse: hover highlight + drag-to-sculpt -------------------------------------------
  const [hoverTip, setHoverTip] = useState<{ label: string; x: number; y: number } | null>(null);
  const [sculptReadout, setSculptReadout] = useState<string | null>(null);
  const hovered = useRef<FeatureId | null>(null);
  const sculpt = useRef<{ start: EditParams; feature: FeatureId; vertex: { x: number; y: number }; touched: Set<string> } | null>(null);
  const chinY = model.positions[152 * 3 + 1];

  const clearHover = () => {
    hovered.current = null;
    viewer.current?.setHighlight(null);
    viewer.current?.setHoverCursor(false);
    setHoverTip(null);
  };

  mouse.current.hover = (x, y) => {
    const v = viewer.current;
    if (!v || healMode || comparing) { if (hovered.current) clearHover(); return; }
    const vi = v.pickVertex(x, y);
    const f = vi == null ? null : engine.featureOfVertex(vi);
    const editable = f && tabs.includes(f) && Object.keys(sculptMapping(f, { x: 1, y: 0 }, chinY)).length > 0 ? f : null;
    if (editable !== hovered.current) {
      hovered.current = editable;
      v.setHighlight(editable ? vertsByFeature.get(editable) ?? null : null);
      v.setHoverCursor(!!editable);
    }
    const r = stageRef.current?.getBoundingClientRect();
    setHoverTip(editable && r ? { label: tabLabelText(editable), x: x - r.left, y: y - r.top } : null);
  };
  mouse.current.hoverEnd = clearHover;

  mouse.current.sculptStart = (vi) => {
    if (healMode || comparing) return false;
    const f = engine.featureOfVertex(vi);
    if (!tabs.includes(f) || Object.keys(sculptMapping(f, { x: 1, y: 0 }, chinY)).length === 0) return false;
    cancelTween();
    setInteracting(true);
    dismissCoach();
    setHoverTip(null);
    if (f !== tab) selectTab(f, { rotate: false, pulse: false });
    viewer.current?.setHighlight(vertsByFeature.get(f) ?? null);
    const p = model.positions;
    sculpt.current = { start: { ...liveDoc.current.params }, feature: f, vertex: { x: p[vi * 3], y: p[vi * 3 + 1] }, touched: new Set() };
    return true;
  };

  mouse.current.sculptMove = (dx, dy) => {
    const s = sculpt.current;
    if (!s) return;
    // The photo is a frontal view; in 3D use the camera's current yaw.
    const yaw = mode === 'photo' ? 0 : viewer.current?.getYaw() ?? 0;
    const { params, touched } = sculptParams(s.start, s.feature, s.vertex, chinY, yaw, dx, dy);
    touched.forEach((id) => s.touched.add(id));
    preview({ ...liveDoc.current, params });
    setSculptReadout(touched.map((id) => {
      const c = controlsById.get(id);
      const val = params[id] ?? 0;
      return `${c?.label ?? id} ${val >= 0 ? '+' : '−'}${Math.round(Math.abs(val) * 100)}`;
    }).join('  ·  ') || null);
  };

  mouse.current.sculptEnd = () => {
    const s = sculpt.current;
    sculpt.current = null;
    setSculptReadout(null);
    setInteracting(false);
    if (!s) return;
    const next: StudioDoc = { ...liveDoc.current, params: { ...liveDoc.current.params } };
    // Same as releasing a slider: snap each sculpted control to what the limits really applied.
    const r = safeApply(engine, next.params, natural, model);
    let limited = false;
    for (const id of s.touched) {
      const eff = r.effective[id] ?? 0;
      if (r.notes.length > 0 && Math.abs(eff - (next.params[id] ?? 0)) > 0.02) {
        next.params[id] = eff;
        limited = true;
        setFlash((fl) => ({ ...fl, [id]: (fl[id] ?? 0) + 1 }));
      }
    }
    if (limited) showToast(r.notes[0], 'limit');
    track('sculpt', { feature: s.feature, controls: s.touched.size, limited });
    commit(next);
    if (hovered.current !== s.feature) viewer.current?.setHighlight(null);
  };

  /**
   * Healing brush: zoom in on the face and fold the sheet away so the face gets the whole stage;
   * the status, Undo and Done sit in a bar at the bottom of the stage (thumb reach, off the face).
   */
  const setHeal = useCallback((on: boolean) => {
    setHealMode(on);
    const v = viewer.current;
    if (on) {
      setMode('3d');
      setMeterOpen(false);
      setSheetCollapsed(true);
      v?.setView('front', HEAL_ZOOM);
    } else {
      setSheetCollapsed(false);
      v?.setView('front');
    }
  }, []);
  const toggleHeal = () => setHeal(!healMode);

  const setLimits = (on: boolean) => {
    if (on) { setNatural(true); showToast('Natural limits on', 'success'); }
    else setConfirm('limits');
  };

  const hasEdits = !(isPristine(hist.present) && hist.past.length === 0);
  const requestExit = useCallback(() => {
    if (!hasEdits) onExit();
    else setConfirm('exit');
  }, [hasEdits, onExit]);

  // System Back / browser Back behaves like the in-app Back button.
  useEffect(() => {
    if (!bindBack) return;
    bindBack(requestExit);
    return () => bindBack(null);
  }, [bindBack, requestExit]);

  // Reload / closing the tab with edits asks first (the browser shows its own confirm).
  useEffect(() => {
    if (!hasEdits) return;
    const onBeforeUnload = (e: BeforeUnloadEvent) => { e.preventDefault(); e.returnValue = ''; };
    window.addEventListener('beforeunload', onBeforeUnload);
    return () => window.removeEventListener('beforeunload', onBeforeUnload);
  }, [hasEdits]);

  // Naturalness popover: close on Escape or a tap anywhere outside it (and outside the meter).
  const meterPopRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!meterOpen) return;
    const onDown = (e: PointerEvent) => {
      const t = e.target as Element | null;
      if (!t || meterPopRef.current?.contains(t) || t.closest('.meter')) return;
      setMeterOpen(false);
    };
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setMeterOpen(false); };
    document.addEventListener('pointerdown', onDown, true);
    window.addEventListener('keydown', onKey);
    return () => { document.removeEventListener('pointerdown', onDown, true); window.removeEventListener('keydown', onKey); };
  }, [meterOpen]);

  const share = async () => {
    if (busyShare) return;
    setBusyShare(true);
    track('share', { mode });
    try {
      let blob: Blob | null = null;
      if (mode === 'photo' && photoEdited.current) blob = await photoSnapshot(photoEdited.current, split ? photoOriginal.current : null);
      else if (viewer.current) blob = await viewer.current.snapshot();
      if (!blob) throw new Error('Nothing to save');
      const file = new File([blob], `chom-face-studio-${Date.now()}.png`, { type: 'image/png' });
      const saved = blob;
      const download = () => {
        const url = URL.createObjectURL(saved);
        const a = document.createElement('a');
        a.href = url; a.download = file.name;
        document.body.appendChild(a); a.click(); a.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 4000);
        showToast('Image saved', 'success');
      };
      const nav = navigator as Navigator & { canShare?: (d: ShareData) => boolean };
      if (nav.share && nav.canShare?.({ files: [file] })) {
        try {
          await nav.share({ files: [file], title: 'My CHOM Face Studio look' });
        } catch (err) {
          // Safari drops the tap's user activation while the snapshot is encoded: save instead.
          if ((err as Error)?.name === 'NotAllowedError') download(); else throw err;
        }
      } else {
        download();
      }
    } catch (err) {
      if ((err as Error)?.name !== 'AbortError') { console.error(err); showToast('Couldn’t save the image', 'limit'); }
    } finally {
      setBusyShare(false);
    }
  };

  // ---- First-run tour ----------------------------------------------------------------------
  const [showTour, setShowTour] = useState(() => !tourDone());
  const tourSteps: TourStep[] = useMemo(() => [
    { selector: '.tabs', en: 'Refine any feature', th: 'ปรับได้ทุกส่วน',
      enBody: 'Tap a feature on your face, or a tab here. Each tab shows its main sliders first.',
      thBody: 'แตะส่วนใดบนใบหน้า หรือเลือกแท็บด้านนี้ แต่ละแท็บแสดงตัวปรับหลักก่อน' },
    { selector: '.planner', en: 'Plan by procedure', th: 'วางแผนตามหัตถการ',
      enBody: 'Compare techniques (for example I-shaped vs open rhinoplasty) with their downtime and how long they last.',
      thBody: 'เทียบเทคนิค เช่น ซิลิโคนทรง I กับ Open Recon พร้อมเวลาพักฟื้นและระยะเวลาที่อยู่ได้',
      onEnter: () => selectTab('looks', { rotate: false }) },
    { selector: '.analysis', en: 'Analysis and recovery', th: 'วิเคราะห์และดูการฟื้นตัว',
      enBody: 'See your proportions against reference ranges, draw guides on the photo, and preview swelling from day 2 to the final result.',
      thBody: 'ดูสัดส่วนเทียบช่วงอ้างอิง แสดงเส้นแนวบนรูป และดูอาการบวมตั้งแต่วันที่ 2 จนถึงผลลัพธ์สุดท้าย',
      onEnter: () => selectTab('analysis', { rotate: false }) },
    { selector: '.btn-report', en: 'Take it to your consultation', th: 'นำไปปรึกษาแพทย์',
      enBody: 'Save a one-page summary with before/after, matching procedures and prices to share with a clinic.',
      thBody: 'บันทึกสรุปหนึ่งหน้า พร้อมภาพก่อน/หลัง หัตถการที่เกี่ยวข้อง และราคา เพื่อส่งให้คลินิก',
      onEnter: () => selectTab('looks', { rotate: false }) },
  ], [selectTab]);

  // ---- Hand-off to the CHOM website (docs/face-studio-integration.md) -----------------------
  const chomWindow = useMemo(() => chomTarget(), []);
  const [confirmSend, setConfirmSend] = useState(false);
  const [sending, setSending] = useState(false);
  const sendToChom = async () => {
    setConfirmSend(false);
    if (!chomWindow || sending) return;
    setSending(true);
    try {
      const th = getLang() === 'th';
      const thumbnail = mode === 'photo' && photoEdited.current && model.frontal
        ? photoFaceThumbnail(photoEdited.current, model.frontal.landmarks)
        : viewer.current ? await makeThumbnail(await viewer.current.snapshot()) : undefined;
      const msg = buildLookMessage({
        procedures: procedures.matches.map((m) => m.procedure.id),
        controls: result.effective,
        thumbnail,
        note: procedures.matches.slice(0, 3).map((m) => (th ? m.procedure.nameTh : m.procedure.nameEn)).join(' · '),
        lookId: newLookId(),
      });
      if (!msg) { showToast(th ? 'ปรับใบหน้าก่อนส่ง' : 'Make an edit before sending', 'info'); return; }
      track('look_save', { to: 'chom' });
      const ack = await sendLookToChom(msg, chomWindow);
      showToast(ack ? (th ? 'ส่งให้ CHOM แล้ว · ดูต่อในหน้าเว็บ' : 'Sent to CHOM · continue on the website') : (th ? 'CHOM ไม่ตอบกลับ ลองอีกครั้ง' : 'CHOM did not respond, please try again'), ack ? 'success' : 'limit');
    } catch (err) {
      console.error(err);
      showToast('Couldn’t save this look', 'limit');
    } finally {
      setSending(false);
    }
  };

  // ---- Consultation summary (shareable image) ---------------------------------------------
  const [busyReport, setBusyReport] = useState(false);
  const makeReport = async () => {
    if (busyReport) return;
    setBusyReport(true);
    track('share', { kind: 'report' });
    try {
      let before: HTMLCanvasElement | null = null, after: HTMLCanvasElement | null = null;
      let crop: { x: number; y: number; w: number; h: number } | undefined;
      const fr = model.frontal;
      if (photo && fr) {
        // Fresh full-resolution renders (the visible canvases may be stale or a preview).
        const out = createImage(photo.width, photo.height);
        photo.render(model.positions, model.texture, out); before = toCanvas(out, document.createElement('canvas'));
        photo.render(result.positions, skinTex ?? model.texture, out); after = toCanvas(out, document.createElement('canvas'));
        let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
        for (let i = 0; i < 468; i++) {
          const x = fr.landmarks[i * 3] * photo.width, y = fr.landmarks[i * 3 + 1] * photo.height;
          x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
        }
        const h = (y1 - y0) * 1.5, w = h * (460 / 580);
        crop = { x: (x0 + x1) / 2 - w / 2, y: (y0 + y1) / 2 - h / 2, w, h };
      } else if (viewer.current) {
        const v = viewer.current;
        v.updatePositions(model.positions); v.updateTexture(model.texture);
        before = await blobToCanvas(await v.snapshot());
        v.updatePositions(shownPositions); v.updateTexture(shownTexture);
        after = await blobToCanvas(await v.snapshot());
      }
      const blob = await buildReport({
        before, after, crop, procedures: procedures.matches, metricsBefore, metricsAfter,
        naturalness: result.naturalness, th: getLang() === 'th',
      });
      await deliverImage(blob, `chom-consultation-${Date.now()}.png`, 'My CHOM consultation summary');
    } catch (err) {
      console.error(err);
      showToast('Couldn’t save the image', 'limit');
    } finally {
      setBusyReport(false);
    }
  };

  /** Share sheet on phones, download elsewhere (notes: deliver.ts); a cancelled sheet is silent. */
  const deliverImage = async (blob: Blob, name: string, title: string) => {
    const file = new File([blob], name, { type: 'image/png' });
    const how = await shareOrDownload(file, title, () => {
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url; a.download = name;
      document.body.appendChild(a); a.click(); a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 4000);
    });
    if (how === 'saved') showToast('Image saved', 'success');
  };

  // ---- Clinical 3D report (standard views x before / after / change map + measurement table) ------
  const makeClinicalReport = async () => {
    if (busyReport || !viewer.current) return;
    setBusyReport(true);
    track('share', { kind: 'clinical-report' });
    const prevMode = mode;
    try {
      if (mode !== '3d') {
        setMode('3d');
        await new Promise((r) => setTimeout(r, 400)); // let the 3D canvas take its size
      }
      // Nose edited: add close-ups (profile with angles, and from below), as a rhinoplasty consult would.
      const noseEdited = Object.entries(doc.params).some(([k, v]) => k.startsWith('nose.') && Math.abs(v) > 0.01);
      const th = getLang() === 'th';
      const noseFocus = Array.from(model.positions.slice(LM.noseTip * 3, LM.noseTip * 3 + 3));
      const tiles = await viewer.current.captureViews(noseEdited
        ? ['front', 'profileRight',
          { view: 'profileRight', zoom: 2.1, focus: noseFocus, measure: true, label: th ? 'จมูก ด้านข้าง (ใกล้)' : 'Nose profile (close-up)' },
          { view: 'base', zoom: 2.1, focus: noseFocus, label: th ? 'จมูก มุมล่าง (ใกล้)' : 'Nose from below (close-up)' }]
        : ['front', 'right', 'profileRight', 'base'], ['profileRight']);
      if (!tiles.length) throw new Error('nothing to capture');
      const blob = await buildClinicalReport({
        tiles, metricsBefore, metricsAfter, procedures: procedures.matches, naturalness: result.naturalness, th: getLang() === 'th',
      });
      await deliverImage(blob, `chom-3d-report-${Date.now()}.png`, 'My CHOM 3D consultation report');
    } catch (err) {
      console.error(err);
      showToast('Couldn’t save the image', 'limit');
    } finally {
      if (prevMode !== '3d') setMode(prevMode);
      setBusyReport(false);
    }
  };

  // Keyboard shortcuts: Ctrl/Cmd+Z undo, Shift+Ctrl+Z / Ctrl+Y redo, hold Space or "\" to compare,
  // 1-9 jump to a tab, R resets the camera.
  useEffect(() => {
    const isControl = (t: EventTarget | null) =>
      t instanceof Element && !!t.closest('button, input, textarea, select, [role="slider"], [role="switch"], [contenteditable="true"]');
    const down = (e: KeyboardEvent) => {
      if (confirm) return;
      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.key.toLowerCase() === 'z') { e.preventDefault(); if (e.shiftKey) redo(); else undo(); return; }
      if (mod && e.key.toLowerCase() === 'y') { e.preventDefault(); redo(); return; }
      if (mod || e.altKey) return;
      if (e.key === '\\' && !e.repeat) { setComparing(true); return; }
      // Space on a focused button/slider keeps its normal meaning.
      if (e.key === ' ' && !isControl(e.target)) { e.preventDefault(); if (!e.repeat) setComparing(true); return; }
      if (isControl(e.target) && e.target instanceof Element && e.target.closest('[role="slider"]')) return;
      if (/^[1-9]$/.test(e.key)) {
        const t = tabs[Number(e.key) - 1];
        if (t) { e.preventDefault(); selectTab(t); }
        return;
      }
      if (e.key.toLowerCase() === 'r' && !e.repeat) viewer.current?.resetView();
    };
    const up = (e: KeyboardEvent) => { if (e.key === '\\' || e.key === ' ') setComparing(false); };
    const blur = () => setComparing(false);
    window.addEventListener('keydown', down);
    window.addEventListener('keyup', up);
    window.addEventListener('blur', blur);
    return () => { window.removeEventListener('keydown', down); window.removeEventListener('keyup', up); window.removeEventListener('blur', blur); };
  }, [undo, redo, tabs, selectTab, confirm]);

  // ---- CHOM: saved looks + procedures ----------------------------------------------------
  const looksStore = useMemo(() => new LocalLooksStore(), []);
  const [savedLooks, setSavedLooks] = useState<SavedLook[]>([]);
  const [savingLook, setSavingLook] = useState(false);
  const [procedureInfo, setProcedureInfo] = useState<ProcedureMatch | null>(null);
  useEffect(() => { looksStore.list().then(setSavedLooks).catch(() => {}); }, [looksStore]);

  const saveLook = useCallback(async () => {
    const v = viewer.current;
    if (!v || savingLook) return;
    setSavingLook(true);
    try {
      const d = liveDoc.current;
      // Thumbnail of what the user is looking at: the edited photo (face crop) or the 3D view.
      const thumb = mode === 'photo' && photoEdited.current && model.frontal
        ? photoFaceThumbnail(photoEdited.current, model.frontal.landmarks)
        : await makeThumbnail(await v.snapshot());
      const look: SavedLook = {
        id: newLookId(),
        name: `Look ${savedLooks.length + 1}`,
        createdAt: new Date().toISOString(),
        params: { ...d.params },
        skin: { clearBlemishes: d.skin.clearBlemishes, smooth: d.skin.smooth, evenTone: d.skin.evenTone, wrinkles: d.skin.wrinkles ?? 0, pigment: d.skin.pigment ?? 0, healCount: d.skin.heals.length },
        naturalness: result.naturalness,
        thumbnail: thumb,
        source: model.source,
      };
      const dropped = (await looksStore.save(look)) || 0;
      setSavedLooks(await looksStore.list());
      track('look_save', { naturalness: Math.round(result.naturalness) });
      showToast(dropped > 0 ? 'Look saved. The oldest look was removed to make room.' : 'Look saved on this phone', 'success');
    } catch (err) {
      console.error(err);
      showToast('Couldn’t save this look', 'limit');
    } finally {
      setSavingLook(false);
    }
  }, [savingLook, savedLooks.length, result.naturalness, model, looksStore, showToast, mode]);

  const applySaved = useCallback((l: SavedLook) => {
    cancelTween();
    const from = liveDoc.current.params;
    // Heal taps belong to one face, so a saved look restores the sliders only.
    const skin = { ...liveDoc.current.skin, clearBlemishes: l.skin.clearBlemishes, smooth: l.skin.smooth, evenTone: l.skin.evenTone, wrinkles: l.skin.wrinkles ?? 0, pigment: l.skin.pigment ?? 0 };
    setInteracting(true);
    tween.current = runParamTween(from, l.params, reduced ? 0 : PRESET_MS,
      (params) => preview({ params, skin }),
      (params) => { tween.current = null; setInteracting(false); commit({ params, skin }); });
    showToast(`${l.name} applied`, 'success');
  }, [reduced, preview, commit, showToast, setInteracting]);

  const removeSaved = useCallback(async (l: SavedLook) => {
    await looksStore.remove(l.id);
    setSavedLooks(await looksStore.list());
    showToast(`${l.name} deleted`, 'info');
  }, [looksStore, showToast]);

  const procedures = useMemo(() => matchProcedures(result.effective, doc.skin), [result.effective, doc.skin]);

  // ---- Derived UI data ----------------------------------------------------------------
  const valueOf = useCallback((id: string) => {
    const v = result.effective[id] ?? doc.params[id] ?? 0;
    return Math.abs(v) < 1e-4 ? 0 : v;
  }, [result.effective, doc.params]);

  const editedTabs = useMemo(() => {
    const s = new Set<TabId>();
    for (const [f, ids] of featureControls) if (ids.some((id) => Math.abs(doc.params[id] ?? 0) > 0.01)) s.add(f);
    const sk = doc.skin;
    if (sk.clearBlemishes > 0.01 || sk.smooth > 0.01 || sk.evenTone > 0.01 || (sk.wrinkles ?? 0) > 0.01 || (sk.pigment ?? 0) > 0.01 || sk.heals.length) s.add('skin');
    return s;
  }, [featureControls, doc]);

  const pristine = isPristine(doc);
  const activeControls = tab !== 'looks' && tab !== 'skin' && tab !== 'analysis'
    ? (featureControls.get(tab) ?? []).map((id) => controlsById.get(id)!).filter(Boolean)
    : [];

  const onSplitDrag = (e: RPointerEvent<HTMLDivElement>) => {
    if (e.type === 'pointerdown') e.currentTarget.setPointerCapture(e.pointerId);
    else if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
    const r = e.currentTarget.getBoundingClientRect();
    setSplitPos(Math.min(0.95, Math.max(0.05, (e.clientX - r.left) / r.width)));
  };

  /** Drag the 3D before/after divider (positions relative to the whole stage). */
  const onSplit3dDrag = (e: RPointerEvent<HTMLDivElement>) => {
    if (e.type === 'pointerdown') e.currentTarget.setPointerCapture(e.pointerId);
    else if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
    const r = stageRef.current?.getBoundingClientRect();
    if (!r) return;
    setSplitPos(Math.min(0.95, Math.max(0.05, (e.clientX - r.left) / r.width)));
  };

  const techName = (t: Technique) => (getLang() === 'th' ? t.th : t.en);
  const splitLeftLabel = techCompare ? `A · ${techName(techCompare.a)}` : tr('Before');
  const splitRightLabel = techCompare ? `B · ${techName(techCompare.b)}` : tr('After');
  const endCompare = (use?: Technique) => {
    setTechCompare(null); setCompareSel([]); setSplit(false);
    if (use) applyPreset({ id: use.id, label: techName(use), description: use.noteEn, params: use.params });
  };

  const photoAvailable = !!photo;
  const showPhoto = mode === 'photo' && photoAvailable;

  return (
    <div className={`atelier-studio screen-enter${sheetCollapsed ? ' is-collapsed' : ''}`} role="main" aria-label={tr('Face studio')}>
      <h1 className="sr-only">{tr('Face studio')}</h1>

      <header className="atelier-bar">
        <div className="atelier-bar__left">
          <button type="button" className="atelier-ghost-btn" onClick={requestExit} aria-label={tr('Back to start')}>
            <IconBack size={16} />
            <span>{getLang() === 'th' ? 'สแกนใหม่' : 'New Scan'}</span>
          </button>
        </div>
        <div className="atelier-bar__steps" aria-label={getLang() === 'th' ? 'ขั้นตอน' : 'Workflow steps'}>
          <span className="atelier-bar__step is-done">01 {getLang() === 'th' ? 'บันทึกภาพ' : 'Capture'}</span>
          <span className="atelier-bar__dash" aria-hidden="true" />
          <span className="atelier-bar__step is-active">02 {getLang() === 'th' ? 'สตูดิโอ 3 มิติ' : '3D Studio'}</span>
        </div>
        <div className="atelier-bar__right">
          <LangSwitch />
          {debug && getLastScanLog() && (
            <button
              className="atelier-ghost-btn"
              onClick={() => { const l = getLastScanLog(); if (l) downloadScanLog({ ...l, model: { source: model.source, ...model.stats } } as typeof l); }}
            >
              <span>Export log</span>
            </button>
          )}
          <button type="button" className="atelier-ghost-btn" aria-label={tr('Reset all')} onClick={resetAll} disabled={pristine}>
            <IconReset size={15} /><span className="reset-label">{tr('Reset all')}</span>
          </button>
          <button type="button" className="atelier-ghost-btn" onClick={() => setLiveOn(true)} aria-label={tr('See it live')}>
            <IconCamera size={15} /><span className="reset-label">{tr('See it live')}</span>
          </button>
          <button type="button" className="icon-btn icon-btn-accent" onClick={share} disabled={busyShare} aria-label={tr('Save or share image')}>
            <IconShare />
          </button>
        </div>
      </header>

      <div className="atelier-studio__body">
      <section className="atelier-stage" ref={stageRef} aria-label={tr('Preview')}>
        <div className={`viewer${showPhoto ? ' is-hidden' : ''}`} ref={viewerHost}>
          {viewerError && <div className="viewer-error">{viewerError}</div>}
        </div>

        {photoAvailable && (
          <div className={`photo-view${showPhoto ? '' : ' is-hidden'}${split ? ' is-split' : ''}${comparing ? ' is-comparing' : ''}`}
            onClick={onPhotoTap}
            onPointerDown={onPhotoPointerDown}
            onPointerMove={onPhotoPointerMove}
            onPointerUp={onPhotoPointerUp}
            onPointerCancel={onPhotoPointerUp}
            onPointerLeave={(e) => { if (e.pointerType === 'mouse' && !photoDrag.current) setHoverTip(null); }}
          >
            <div className="photo-zoom" style={photoZoomStyle}>
              <canvas ref={photoOriginal} className="photo-canvas photo-original" aria-label={tr('Original photo')} />
              <canvas
                ref={photoEdited}
                className="photo-canvas photo-edited"
                aria-label={tr('Edited photo')}
                style={split && !comparing ? { clipPath: `inset(0 0 0 ${splitPos * 100}%)` } : undefined}
              />
              {guidePx && photo && <GuidesOverlay px={guidePx} width={photo.width} height={photo.height} thirdsRatio={metricsAfter.find((m) => m.id === 'thirds')?.value ?? 1} />}
            </div>
            {photoZoomStyle && (
              <button
                type="button"
                className="pill-btn photo-zoom-out"
                onClick={(e) => { e.stopPropagation(); setPhotoZoomOff(true); }}
              >
                {tr('Whole face')}
              </button>
            )}
            {split && !comparing && (
              <div
                className="split-hit"
                onPointerDown={onSplitDrag}
                onPointerMove={onSplitDrag}
                role="slider"
                aria-label={tr('Before and after divider')}
                aria-valuemin={5}
                aria-valuemax={95}
                aria-valuenow={Math.round(splitPos * 100)}
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === 'ArrowLeft') setSplitPos((p) => Math.max(0.05, p - 0.05));
                  if (e.key === 'ArrowRight') setSplitPos((p) => Math.min(0.95, p + 0.05));
                }}
              >
                <div className="split-line" style={{ left: `${splitPos * 100}%` }}>
                  <span className="split-knob"><IconSplit size={18} /></span>
                </div>
                <span className="split-tag split-tag-l">{splitLeftLabel}</span>
                <span className="split-tag split-tag-r">{splitRightLabel}</span>
              </div>
            )}
          </div>
        )}

        {split && !showPhoto && !comparing && !viewerError && (
          <>
            <div
              className="split3d-handle"
              style={{ left: `${splitPos * 100}%` }}
              onPointerDown={onSplit3dDrag}
              onPointerMove={onSplit3dDrag}
              role="slider"
              aria-label={tr('Before and after divider')}
              aria-valuemin={5}
              aria-valuemax={95}
              aria-valuenow={Math.round(splitPos * 100)}
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'ArrowLeft') setSplitPos((p) => Math.max(0.05, p - 0.05));
                if (e.key === 'ArrowRight') setSplitPos((p) => Math.min(0.95, p + 0.05));
              }}
            >
              <span className="split-knob"><IconSplit size={18} /></span>
            </div>
            <span className="split-tag split-tag-l split3d-tag">{splitLeftLabel}</span>
            <span className="split-tag split-tag-r split3d-tag">{splitRightLabel}</span>
          </>
        )}

        {ripples.map((r) => <span key={r.id} className="heal-ripple" style={{ left: r.x, top: r.y }} aria-hidden="true" />)}

        {liveOn && (
          <Suspense fallback={null}>
            <LiveMirror base={model.positions} edited={result.positions} triangles={model.triangles} skin={{ smooth: doc.skin.smooth, evenTone: doc.skin.evenTone }} scan={{ uvs: model.uvs, texture: model.texture }} onClose={() => setLiveOn(false)}
              looks={engine.presets.map((p) => ({ id: p.id, label: tr(p.label), active: presetActive(p.params, doc.params) }))}
              onPickLook={(id) => { const p = engine.presets.find((x) => x.id === id); if (p) applyPreset({ ...p, label: tr(p.label) }); }} />
          </Suspense>
        )}

        <div className="stage-row" ref={stageRowRef}>
          {(!pristine || meterOpen) && (
            <NaturalnessMeter value={result.naturalness} limitsOn={natural} expanded={meterOpen} onClick={() => setMeterOpen((o) => !o)} />
          )}
          {mode === '3d' && (
            <button type="button" className={`atelier-stage-chip view-toggle${viewOpen ? ' is-on' : ''}`} aria-expanded={viewOpen}
              aria-controls="view-panel" onClick={() => setViewOpen((o) => !o)}>
              <IconCube size={14} /> {tr('View')}
            </button>
          )}
          {mode === '3d' && viewOpen && (
            <div className="view-panel" id="view-panel" role="dialog" aria-label={getLang() === 'th' ? 'ตัวเลือกโมเดล 3 มิติ' : '3D view options'}>
              <div className="view-panel__section">
                <span className="view-panel__kicker">{getLang() === 'th' ? 'โมเดล 3 มิติ' : '3D Model'}</span>
                <div className="view-panel__row" role="group" aria-label={getLang() === 'th' ? 'การแสดงศีรษะ' : 'Head visibility'}>
                  <button type="button" className={`dock-btn${!showHead ? ' is-on' : ''}`} aria-pressed={!showHead}
                    onClick={() => setShowHead(false)}>
                    {getLang() === 'th' ? 'ใบหน้าเท่านั้น' : 'Face only'}
                  </button>
                  <button type="button" className={`dock-btn${showHead ? ' is-on' : ''}`} aria-pressed={showHead}
                    onClick={() => setShowHead(true)}>
                    {getLang() === 'th' ? 'ศีรษะและผม' : 'Head & hair'}
                  </button>
                </div>
              </div>
              {showHead && (
                <div className="view-panel__section">
                  <span className="view-panel__kicker">{getLang() === 'th' ? 'ทรงผม' : 'Hair'}</span>
                  <div className="view-panel__row view-panel__wrap" role="group" aria-label={getLang() === 'th' ? 'ทรงผม' : 'Hairstyle'}>
                    {(hairScan === 'ready' || viewer.current?.hasHairScan()) && (
                      <button type="button" className={`dock-btn${hairStyle === 'scan' ? ' is-on' : ''}`} aria-pressed={hairStyle === 'scan'}
                        onClick={() => pickHairStyle('scan')}>
                        {getLang() === 'th' ? 'ผมของฉัน' : 'My hair'}
                      </button>
                    )}
                    {HAIR_STYLES.map((st) => {
                      const label = getLang() === 'th'
                        ? ({ scan: 'ผมของฉัน', short: 'สั้น', bob: 'บ็อบ', long: 'ยาว', tied: 'มัดผม', none: 'ไม่ใส่' }[st])
                        : ({ scan: 'My hair', short: 'Short', bob: 'Bob', long: 'Long', tied: 'Tied', none: 'None' }[st]);
                      return (
                        <button key={st} type="button" className={`dock-btn${hairStyle === st ? ' is-on' : ''}`} aria-pressed={hairStyle === st}
                          onClick={() => pickHairStyle(st)}>
                          {label}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          )}
          {photoAvailable && (
            <Segmented<ViewMode>
              label="Preview type"
              value={mode}
              onChange={(m) => { setMode(m); if (m === 'photo') setHealMode(false); }}
              options={[
                { value: '3d', label: '3D', icon: <IconCube size={15} /> },
                { value: 'photo', label: tr('Photo'), icon: <IconPhoto size={15} /> },
              ]}
            />
          )}
        </div>

        {mode === '3d' && (
          <div className="viewport-dock" role="toolbar" aria-label={tr('Display')}>
            <div className="viewport-dock__group">
              {([['front', 'Front'], ['left', 'Left ¾'], ['right', 'Right ¾'], ['profile', 'Profile'], ['base', 'Basal']] as const).map(([v, label]) => (
                <button key={v} type="button" className="dock-btn" onClick={() => viewer.current?.setView(v)}>{label}</button>
              ))}
            </div>
            <span className="viewport-dock__sep" aria-hidden="true" />
            <div className="viewport-dock__group">
              {([['photo', 'Photo'], ['clay', 'Sculpted Plaster'], ['wire', 'Wireframe'], ['points', 'Points'], ['heat', 'Change Map']] as const).map(([m, label]) => (
                <button key={m} type="button" className={`dock-btn${displayMode === m ? ' is-on' : ''}`} aria-pressed={displayMode === m}
                  onClick={() => setDisplayMode(m)}>{label}</button>
              ))}
              <button type="button" className={`dock-btn${measureOn ? ' is-on' : ''}`} aria-pressed={measureOn}
                onClick={() => { const on = !measureOn; setMeasureOn(on); if (on && viewer.current && Math.abs(viewer.current.getYaw()) < 35) viewer.current.setView('profile'); }}>
                {tr('Measure')}
              </button>
            </div>
          </div>
        )}
        {mode === '3d' && displayMode === 'heat' && (
          <div className="heat-legend" aria-label={tr('Change map: blue = reduced, red = added')}>
            <span>−4 mm</span><i className="heat-legend__bar" /><span>+4 mm</span>
          </div>
        )}
        {mode === '3d' && !pristine && (
          <label className="morph-bar">
            <span>{tr('Before')}</span>
            <input type="range" min={0} max={100} value={morph} onChange={(e) => setMorph(Number(e.target.value))}
              onPointerUp={() => { /* keep position */ }} aria-label={tr('Before to after')} />
            <span>{tr('After')}</span>
          </label>
        )}

        {meterOpen && (
          <div className="meter-pop" role="dialog" aria-label={tr('Naturalness')} ref={meterPopRef}>
            <button className="meter-pop-close" onClick={() => setMeterOpen(false)} aria-label={tr('Close')}><IconClose size={18} /></button>
            <p className="meter-pop-title">{tr('Naturalness')} <strong>{Math.round(result.naturalness)}</strong>/100</p>
            <p className="meter-pop-text">{tr('How believable your result looks. Above 75 reads as a natural, achievable change.')}</p>
            <label className="meter-pop-row" htmlFor="limits-switch">
              <span>
                <strong>{tr('Natural limits')}</strong>
                <small>{tr('Keeps proportions realistic')}</small>
              </span>
              <Switch id="limits-switch" label="Natural limits" checked={natural} onChange={setLimits} />
            </label>
          </div>
        )}

        {coach && !showTour && !viewerError && (
          <div className="coach" aria-hidden="true">
            <IconRotate size={22} />
            <span>{showPhoto
              ? tr('Tap a feature to edit · Hold Compare for the original')
              : finePointer ? tr('Drag a feature to reshape it · Right-drag to turn · Scroll to zoom') : tr('Drag to turn · Tap a feature to edit')}</span>
          </div>
        )}

        {hoverTip && !sculptReadout && (
          <div className="hover-tip" style={{ left: hoverTip.x, top: hoverTip.y }} aria-hidden="true">
            {hoverTip.label}<small>{tr('drag to reshape')}</small>
          </div>
        )}
        {sculptReadout && <div className="sculpt-readout" aria-live="polite">{sculptReadout}</div>}

        {comparing && <div className="before-badge" aria-live="polite">{tr('Original')}</div>}
        {techCompare && (
          <div className="compare-bar" role="status">
            <button type="button" className="chip-btn" onClick={() => endCompare(techCompare.a)}>{getLang() === 'th' ? 'ใช้ A' : 'Use A'}</button>
            <button type="button" className="chip-btn" onClick={() => endCompare(techCompare.b)}>{getLang() === 'th' ? 'ใช้ B' : 'Use B'}</button>
            <button type="button" className="icon-btn icon-btn-sm" onClick={() => endCompare()} aria-label={getLang() === 'th' ? 'ปิดการเปรียบเทียบ' : 'Close comparison'}><IconClose size={16} /></button>
          </div>
        )}
        <div className="stage-actions" ref={stageActionsRef}>
          {healMode && tab === 'skin' && !showPhoto ? (
            <div className="heal-bar" role="status">
              <span className="heal-bar-text">
                <strong>{tr('Healing brush')}</strong>
                <small>Tap a spot to heal it · <b>{doc.skin.heals.length}</b> healed</small>
              </span>
              <button className="icon-btn" onClick={undo} disabled={!canUndo(hist)} aria-label={tr('Undo last heal')}><IconUndo /></button>
              <button className="chip-btn chip-btn-solid" onClick={() => setHeal(false)}>{tr('Done')}</button>
            </div>
          ) : (
            <>
              <div className="history-group">
                <button className="icon-btn" onClick={undo} disabled={!canUndo(hist)} aria-label={tr('Undo')}><IconUndo /></button>
                <button className="icon-btn" onClick={redo} disabled={!canRedo(hist)} aria-label={tr('Redo')}><IconRedo /></button>
              </div>
              <HoldButton onHold={(on) => { setComparing(on); if (on) track('compare'); }} label="Hold to compare with your original" className={comparing ? 'is-held' : ''}>
                <IconCompare size={20} />
                <span>{comparing ? tr('Original') : tr('Compare')}</span>
              </HoldButton>
              <button className={`pill-btn${split ? ' is-on' : ''}`} onClick={() => { setSplit((s) => !s); setSideBySide(false); }} aria-pressed={split} aria-label={tr('Split before and after')}>
                <IconSplit size={18} /><span className="pill-label">{tr('Split')}</span>
              </button>
            </>
          )}
        </div>

        <Toast toast={toast} onClose={hideToast} />
      </section>

      <section className="atelier-dossier" aria-label={tr('Edit tools')}>
        <button
          className="sheet-grip"
          onClick={() => setSheetCollapsed((c) => !c)}
          aria-label={sheetCollapsed ? 'Show edit tools' : 'Hide edit tools for a bigger preview'}
          aria-expanded={!sheetCollapsed}
        >
          <span />
        </button>
        <nav className="dossier-nav" aria-label={getLang() === 'th' ? 'โหมดหน้าต่าง' : 'Studio mode'}>
          <button
            type="button"
            id="tab-analysis"
            className={`dossier-nav__btn${tab === 'analysis' ? ' is-on' : ''}`}
            aria-pressed={tab === 'analysis'}
            onClick={() => selectTab('analysis')}
          >
            <span className="dossier-nav__num">01</span>
            <span>{getLang() === 'th' ? 'สัดส่วน' : 'Proportions'}</span>
          </button>
          <button
            type="button"
            className={`dossier-nav__btn${tab !== 'analysis' ? ' is-on' : ''}`}
            aria-pressed={tab !== 'analysis'}
            onClick={() => selectTab(lastRefineTab)}
          >
            <span className="dossier-nav__num">02</span>
            <span>{getLang() === 'th' ? 'ปรับแต่งและวางแผน' : 'Refine & Plan'}</span>
            {editedTabs.size > 0 && <span className="dossier-nav__dot" aria-hidden="true" />}
          </button>
        </nav>
        {tab !== 'analysis' && (
          <RefineSubnav tabs={refineTabs} active={tab} edited={editedTabs} onSelect={(t) => selectTab(t)} />
        )}
        <div className="sheet-panel" id="sheet-panel" role="tabpanel" aria-labelledby={`tab-${tab}`} key={tab}>
          {tab === 'looks' ? (
            <>
              <LooksPanel presets={engine.presets} params={doc.params} onPick={applyPreset} />
              <PlannerSection
                params={doc.params}
                compareIds={compareSel.map((t) => t.id)}
                onToggleCompare={(t) => setCompareSel((sel) => (sel.some((x) => x.id === t.id) ? sel.filter((x) => x.id !== t.id) : [...sel, t].slice(-2)))}
                onCompare={() => {
                  if (compareSel.length < 2) return;
                  track('look_apply', { compare: `${compareSel[0].id}|${compareSel[1].id}` });
                  setTechCompare({ a: compareSel[0], b: compareSel[1] });
                  setSplit(true); setSplitPos(0.5);
                  if (photo) setMode('photo');
                }}
                onApply={(t) => { track('look_apply', { technique: t.id }); applyPreset({ id: t.id, label: getLang() === 'th' ? t.th : t.en, description: t.noteEn, params: t.params }); }}
              />
              <SavedLooksSection
                looks={savedLooks}
                canSave={!pristine && !viewerError}
                saving={savingLook}
                onSave={() => void saveLook()}
                onApply={applySaved}
                onRemove={(l) => void removeSaved(l)}
              />
              {procedures.matches.length > 0 && (
                chomWindow ? (
                  <button type="button" className="atelier-btn-obsidian btn-chom" onClick={() => setConfirmSend(true)} disabled={sending}>
                    {sending ? tr('Saving…') : getLang() === 'th' ? 'ส่งลุคนี้ให้ CHOM' : 'Send this look to CHOM'}
                  </button>
                ) : (
                  <a className="atelier-btn-obsidian btn-chom"
                    href={chomPlanUrl(procedures.matches.map((m) => m.procedure.id))}
                    target="_blank" rel="noopener"
                    onClick={() => track('procedure_view', { to: 'chom-plan' })}>
                    {getLang() === 'th' ? 'วางแผนลุคนี้บน CHOM' : 'Plan this look on CHOM'}
                  </a>
                )
              )}
              <ProceduresSection
                matches={procedures.matches}
                notAchievable={procedures.notAchievable}
                onOpen={(m) => { setProcedureInfo(m); track('procedure_view', { procedure: m.procedure.id }); }}
              />
            </>
          ) : tab === 'analysis' ? (
            <AnalysisPanel
              before={metricsBefore}
              after={metricsAfter}
              stats={model.stats}
              onRetake={onRetake}
              onHighlightMeasurement={(verts) => viewer.current?.setHighlight(verts)}
              onCaliperChange={(span) => viewer.current?.setCaliperSpan(span)}
              onSelectView={(v) => { setMode('3d'); viewer.current?.setView(v); }}
              depthNote={depthEvidenceText(depthEvidence(model), getLang() === 'th')}
              recovery={{
                idx: recoveryIdx,
                onIdx: setRecoveryIdx,
                note: stageNote(recoveryDay, [...editedMap.keys()], getLang() === 'th'),
                enabled: editedMap.size > 0,
              }}
              guides={{
                available: !!photo,
                on: showGuides,
                toggle: () => { const on = !showGuides; setShowGuides(on); if (on) { setMode('photo'); setSplit(false); } },
              }}
            />
          ) : tab === 'skin' ? (
            <>
              <PanelHeader tab="skin" canReset={editedTabs.has('skin')} onReset={() => resetFeature('skin')} />
              <SkinPanel
                skin={doc.skin}
                healMode={healMode}
                blemishCount={blemishCount}
                autoBusy={autoBusy}
                onChange={handleSkin}
                onAuto={() => void autoSkin()}
                onToggleHeal={toggleHeal}
                onClearHeals={clearHeals}
              />
            </>
          ) : (
            <>
              <PanelHeader tab={tab} canReset={editedTabs.has(tab)} onReset={() => resetFeature(tab)} />
              {tab === 'nose' && (
                <div className="shape-presets" role="group" aria-label={tr('Nose shapes')}>
                  <button type="button" className="hair-chip hair-chip--accent" title={tr('Smallest natural change that brings the nose measurements into their typical ranges. The ranges are general and the nose depth is estimated, so treat it as a starting point, not a plan')}
                    onClick={() => applyBalanced(NOSE_BALANCE.controls, NOSE_BALANCE.targets, tr('Balanced proportions'), 'nose-balance')}>
                    {tr('Balance proportions')}
                  </button>
                  {NOSE_SHAPES.map((p) => {
                    const on = presetActive(p.params, doc.params);
                    return (
                      <button key={p.id} type="button" className={`hair-chip${on ? ' is-on' : ''}`} aria-pressed={on} title={tr(p.description)}
                        onClick={() => applyPreset({ ...p, label: tr(p.label) })}>{tr(p.label)}</button>
                    );
                  })}
                </div>
              )}
              {tab === 'jaw' && (
                <div className="shape-presets">
                  <button type="button" className="hair-chip hair-chip--accent" title={tr('Smallest natural change that brings the E-line and facial thirds into their typical ranges. The ranges are general and the profile is estimated, so treat it as a starting point, not a plan')}
                    onClick={() => applyBalanced(PROFILE_BALANCE.controls, PROFILE_BALANCE.targets, tr('Balanced profile'), 'profile-balance')}>
                    {tr('Balance profile')}
                  </button>
                </div>
              )}
              <ShapePanel controls={activeControls} valueOf={valueOf} flash={flash} onChange={handleParam} />
              <FeatureProcedures
                matches={procedures.matches.filter((m) => m.controls.some((c) => controlsById.get(c)?.feature === tab))}
                onOpen={(m) => { setProcedureInfo(m); track('procedure_view', { procedure: m.procedure.id, from: 'feature' }); }}
              />
            </>
          )}
        </div>
        <footer className="dossier-footer" aria-label={getLang() === 'th' ? 'ส่งออก' : 'Export'}>
          <span className="dossier-footer__label">{getLang() === 'th' ? 'ส่งออก' : 'Export'}</span>
          <div className="dossier-footer__actions">
            <button type="button" className="dossier-export-btn" onClick={() => void makeReport()} disabled={busyReport || pristine}
              title={pristine ? (getLang() === 'th' ? 'ปรับใบหน้าก่อนเพื่อเปรียบเทียบก่อน-หลัง' : 'Make an edit first for a before/after summary') : undefined}>
              {getLang() === 'th' ? 'สรุป' : 'Summary'}
            </button>
            <button type="button" className="dossier-export-btn" onClick={() => void makeClinicalReport()} disabled={busyReport || pristine}
              title={pristine ? (getLang() === 'th' ? 'ปรับใบหน้าก่อนเพื่อเปรียบเทียบก่อน-หลัง' : 'Make an edit first for a before/after 3D report') : undefined}>
              {getLang() === 'th' ? 'รายงาน 3D' : '3D Report'}
            </button>
            <button type="button" className="dossier-export-btn is-mono"
              onClick={() => downloadText(faceMeshPly(result.positions, model.triangles), 'face-studio-mesh.ply', 'application/octet-stream')}>
              .PLY
            </button>
            <button type="button" className="dossier-export-btn is-mono"
              onClick={() => downloadText(faceMeasurementsJson({ ...model, positions: result.positions }, metricsAfter), 'face-studio-measurements.json', 'application/json')}>
              .JSON
            </button>
          </div>
        </footer>
        {finePointer && (
          <p className="shortcuts" aria-label={tr('Keyboard and mouse shortcuts')}>
            <span><kbd>Drag</kbd> feature to reshape</span>
            <span><kbd>Right-drag</kbd> turn</span>
            <span><kbd>Shift</kbd>+<kbd>drag</kbd> move</span>
            <span><kbd>Scroll</kbd> zoom</span>
            <span><kbd>Space</kbd> compare</span>
            <span><kbd>1</kbd>–<kbd>{Math.min(9, tabs.length)}</kbd> tabs</span>
            <span><kbd>Ctrl</kbd>+<kbd>Z</kbd> undo</span>
            <span><kbd>R</kbd> reset view</span>
          </p>
        )}
      </section>
      </div>

      <Dialog
        open={confirm === 'limits'}
        title="Turn off natural limits?"
        confirmLabel="Turn off"
        cancelLabel="Keep limits"
        tone="danger"
        onCancel={() => setConfirm(null)}
        onConfirm={() => { setConfirm(null); setNatural(false); setMeterOpen(false); showToast('Limits off · results may look unrealistic', 'limit'); }}
      >
        {'Without limits, changes can go beyond what looks natural or what a real procedure could achieve. You can turn them back on anytime.'}
      </Dialog>
      <Dialog
        open={!!procedureInfo}
        title={(getLang() === 'th' ? procedureInfo?.procedure.nameTh : procedureInfo?.procedure.nameEn) ?? ''}
        confirmLabel="Done"
        onCancel={() => setProcedureInfo(null)}
        onConfirm={() => setProcedureInfo(null)}
      >
        {procedureInfo && (getLang() === 'th' ? (
          <>
            <span lang="en">{procedureInfo.procedure.nameEn}</span><br />
            {procedureInfo.procedure.inCatalog
              ? <>ช่วงราคาโดยประมาณที่คลินิกพันธมิตร CHOM: {formatPrice(procedureInfo.procedure)} </>
              : <>ยังไม่มีในแคตตาล็อก CHOM (ราคาตามการปรึกษาแพทย์) </>}
            พักฟื้นประมาณ {procedureInfo.procedure.downtimeDays} วัน เกี่ยวข้องกับการปรับ:{' '}
            {procedureInfo.controls.map((c) => (c === 'skin' ? 'ผิว' : tr(controlsById.get(c)?.label ?? c))).join(', ')}
            {' '}ในแอป CHOM ปุ่มนี้จะพาไปยังคลินิกที่ผ่านการรับรองและการนัดปรึกษาแพทย์
          </>
        ) : (
          <>
            <span lang="th">{procedureInfo.procedure.nameTh}</span><br />
            {procedureInfo.procedure.inCatalog
              ? <>Typical range at CHOM partner clinics: {formatPrice(procedureInfo.procedure)}, </>
              : <>Not yet listed in the CHOM catalogue (price on consultation), </>}
            about {procedureInfo.procedure.downtimeDays} day(s) downtime. Related to your edits:{' '}
            {procedureInfo.controls.map((c) => (c === 'skin' ? 'skin' : controlsById.get(c)?.label ?? c)).join(', ')}.
            In the CHOM app this opens verified clinics and a consultation booking.
          </>
        ))}
      </Dialog>
      <Dialog
        open={confirmSend}
        title={getLang() === 'th' ? 'ส่งลุคนี้ไปยังบัญชี CHOM ของคุณ?' : 'Send this look to your CHOM account?'}
        confirmLabel={getLang() === 'th' ? 'ส่ง' : 'Send'}
        cancelLabel={getLang() === 'th' ? 'ไม่ส่ง' : 'Don’t send'}
        onCancel={() => setConfirmSend(false)}
        onConfirm={() => void sendToChom()}
      >
        {getLang() === 'th'
          ? 'ภาพตัวอย่างลุคที่ปรับแล้ว ค่าการปรับ และหัตถการที่เกี่ยวข้อง จะถูกบันทึกเป็น Blueprint ส่วนตัวใน Beauty Passport ของคุณ ไม่มีการแชร์ให้คลินิกจนกว่าคุณจะยินยอมอีกครั้ง และยกเลิกได้ทุกเมื่อ'
          : 'A preview of your edited look, its slider settings and the matching procedures will be saved as a private Blueprint in your Beauty Passport. Nothing is shared with a clinic until you agree again, and you can revoke it anytime.'}
      </Dialog>
      <Dialog
        open={confirm === 'exit'}
        title="Start over?"
        confirmLabel="Start over"
        cancelLabel="Keep editing"
        tone="danger"
        onCancel={() => setConfirm(null)}
        onConfirm={() => { setConfirm(null); onExit(); }}
      >
        {'Your edits on this face will be lost. Save an image first if you want to keep it.'}
      </Dialog>
      {showTour && <Tour steps={tourSteps} onClose={() => { setShowTour(false); selectTab(tabs[0]); }} />}
      <span className="sr-only" aria-live="polite">{tabLabelText(tab)} {tr('selected')}</span>
    </div>
  );
}

/** Edited photo (optionally side-by-side with the original) with a small wordmark, as PNG. */
async function photoSnapshot(edited: HTMLCanvasElement, original: HTMLCanvasElement | null): Promise<Blob> {
  await ensureCanvasFonts(['500 24px Mitr'], 'Before After CHOM Face Studio simulation'); // a canvas does not wait for fonts (note 67)
  const w = edited.width, h = edited.height;
  const pair = !!original && original.width === w && original.height === h;
  const gap = pair ? Math.round(w * 0.02) : 0;
  const c = document.createElement('canvas');
  c.width = pair ? w * 2 + gap : w;
  c.height = h;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#0F1218';
  ctx.fillRect(0, 0, c.width, c.height);
  const fs = Math.max(14, Math.round(h * 0.028));
  ctx.font = `500 ${fs}px Mitr, system-ui, sans-serif`;
  ctx.textBaseline = 'top';
  if (pair) {
    ctx.drawImage(original!, 0, 0);
    ctx.drawImage(edited, w + gap, 0);
    ctx.fillStyle = 'rgba(15,18,24,0.55)';
    ctx.fillRect(fs * 0.6, fs * 0.6, ctx.measureText('Before').width + fs, fs * 1.6);
    ctx.fillRect(w + gap + fs * 0.6, fs * 0.6, ctx.measureText('After').width + fs, fs * 1.6);
    ctx.fillStyle = '#ECD2A0';
    ctx.fillText('Before', fs * 1.1, fs * 0.9);
    ctx.fillText('After', w + gap + fs * 1.1, fs * 0.9);
  } else {
    ctx.drawImage(edited, 0, 0);
  }
  ctx.textAlign = 'right';
  ctx.textBaseline = 'bottom';
  ctx.fillStyle = 'rgba(236,210,160,0.8)';
  ctx.fillText('CHOM Face Studio · simulation', c.width - fs, c.height - fs * 0.8);
  return new Promise((resolve, reject) => c.toBlob((b) => (b ? resolve(b) : reject(new Error('Snapshot failed'))), 'image/png'));
}


/** 3:4 JPEG crop of the face from the edited photo canvas (256 px wide), for saved-look cards. */
function photoFaceThumbnail(canvas: HTMLCanvasElement, landmarks: Float32Array): string {
  const W = canvas.width, H = canvas.height;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < 468; i++) {
    const x = landmarks[i * 3] * W, y = landmarks[i * 3 + 1] * H;
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const h = Math.min(H, (y1 - y0) * 1.45), w = Math.min(W, h * 0.75);
  const sx = Math.max(0, Math.min(W - w, cx - w / 2)), sy = Math.max(0, Math.min(H - h, cy - h / 2));
  const out = document.createElement('canvas');
  out.width = 256; out.height = Math.round(256 / 0.75);
  out.getContext('2d')!.drawImage(canvas, sx, sy, w, h, 0, 0, out.width, out.height);
  return out.toDataURL('image/jpeg', 0.8);
}

/** Tab name in the active language. */
function tabLabelText(t: TabId): string {
  const l = tabLabel(t);
  return getLang() === 'th' ? l.th : l.en;
}

async function blobToCanvas(b: Blob): Promise<HTMLCanvasElement> {
  const bmp = await createImageBitmap(b);
  const c = document.createElement('canvas');
  c.width = bmp.width; c.height = bmp.height;
  c.getContext('2d')!.drawImage(bmp, 0, 0);
  bmp.close();
  return c;
}
