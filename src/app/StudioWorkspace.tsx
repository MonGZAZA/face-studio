/**
 * Full-Feature Gallery Portrait Studio (`src/app/StudioWorkspace.tsx`).
 * Restores 100% of Face Studio's capabilities inside the clean Gallery Portrait shell:
 *  - Edge-to-edge `FaceViewer` (Plaster default / Photo / Wire / Points / Heat Map + Face-Only default & opt-in Head/Hair)
 *  - Photo view with Proportion Guides + Split before/after divider + Healing brush
 *  - 5 clean floating-sheet tabs: Explore · Refine · Skin · Looks · Export
 *  - All shape sliders (Face, Eyes, Brows, Nose, Lips, Jaw), Balance buttons, Nose shapes, direct 3D sculpting
 *  - Skin retouch worker (Auto retouch, Healing brush, 5 sliders)
 *  - Mixable Presets, Saved Looks (local), Procedure Planner (A/B compare), CHOM bridge
 *  - Recovery Preview timeline (live 3D swelling), all 9 proportion metrics, clinical & summary reports, PLY/JSON exports
 *  - See it live (LiveMirror lazy-loaded) + Undo/Redo/Compare/Split/Morph + hidden `<>` Raw Data drawer
 */
import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useReducer,
  useRef,
  useState,
  type PointerEvent as RPointerEvent,
} from 'react';
import type { ApplyResult, EditEngine, EditParams, FaceModel, FeatureId, HealSpot, Preset } from '../core/types';
import { createImage, toCanvas, type RGBAImage } from '../core/image';
import { LM } from '../core/landmarks';
import type { Lang } from '../i18n';
import { createEditEngine, NOSE_SHAPES } from '../edit';
import { balanceFeature, NOSE_BALANCE, PROFILE_BALANCE } from '../edit/suggest';
import { createPhotoRenderer } from '../photo';
import { FaceViewer } from '../studio/FaceViewer';
import { HAIR_STYLES, type HairStyle } from '../studio/head';
import {
  canRedo,
  canUndo,
  currentDoc,
  emptyDoc,
  historyReducer,
  initHistory,
  isPristine,
  type StudioDoc,
} from '../studio/history';
import { runParamTween, type TweenHandle } from '../studio/tween';
import { createSkinRunner, type SkinRunner } from '../studio/skinRunner';
import { FEATURE_LABEL, FEATURE_ORDER, type ViewName } from '../studio/featureViews';
import { describeStrength, describeValue, formatAmount, naturalnessBand } from '../studio/descriptors';
import { sculptMapping, sculptParams } from '../studio/sculpt';
import { containToImage, nearestLandmark } from '../studio/photoPick';
import { shareOrDownload } from '../studio/deliver';
import { buildReport } from '../studio/report';
import { buildClinicalReport } from '../studio/clinicalReport';
import { downloadText, faceMeasurementsJson, faceMeshPly } from '../studio/meshExport';
import { LocalLooksStore, makeThumbnail, newLookId, type SavedLook } from '../chom/looksStore';
import { formatPrice, matchProcedures, NOT_SIMULATED, type ProcedureMatch } from '../chom/procedures';
import { CONSULT_QUESTIONS } from '../chom/consultQuestions';
import { PLANNER, type Technique } from '../chom/techniques';
import { RECOVERY_STAGES, applySwelling, editedFeatures, stageNote } from '../chom/recovery';
import { buildLookMessage, chomPlanUrl, chomTarget, sendLookToChom } from '../chom/bridge';
import { computeMetrics, metricStatus, setMetricsCalibration, type Metric } from '../analysis/metrics';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { thaiProfilePrior } from '../reconstruct/populationPrior';
import type { EngineMode } from '../reconstruct/cgfProduction';
import { safeStorage, useReducedMotion } from '../ui/hooks';
import { Slider } from '../ui/Slider';
import { extractPortraitMetrics, balanceScalePercent } from './measurements';
import {
  bakeSeamlessSkinTexture,
  compareScansUpperCranium,
  downloadWatertightGlb,
  downloadWatertightObj,
  type ScanComparisonSummary,
} from './modulesV2Bridge';

const LiveMirror = lazy(() => import('../live/LiveMirror').then((m) => ({ default: m.LiveMirror })));

type DockTab = 'explore' | 'refine' | 'skin' | 'looks' | 'export';
type ViewMode = '3d' | 'photo';
type SurfaceMode = 'photo' | 'clay' | 'wire' | 'points' | 'heat';
type SkinKey = 'clearBlemishes' | 'smooth' | 'evenTone' | 'wrinkles' | 'pigment';

const AUTO_SKIN = { clearBlemishes: 0.9, smooth: 0.35, evenTone: 0.3, wrinkles: 0.35, pigment: 0.4 };
const SKIN_SLIDERS: readonly { key: SkinKey; en: string; th: string; hintEn: string; hintTh: string }[] = [
  { key: 'clearBlemishes', en: 'Clear blemishes', th: 'ลบรอยสิว', hintEn: 'Removes spots automatically', hintTh: 'ลบสิวและจุดด่างดำอัตโนมัติ' },
  { key: 'smooth', en: 'Smooth texture', th: 'ผิวเรียบเนียน', hintEn: 'Softens texture, keeps pores', hintTh: 'ทำให้ผิวเรียบโดยคงรูขุมขนจริง' },
  { key: 'evenTone', en: 'Even tone', th: 'สีผิวสม่ำเสมอ', hintEn: 'Calms redness and blotches', hintTh: 'ลดรอยแดงและสีผิวไม่สม่ำเสมอ' },
  { key: 'wrinkles', en: 'Smooth wrinkles', th: 'ลดริ้วรอย', hintEn: 'Softens lines and creases', hintTh: 'ลดริ้วรอยหน้าผากและหางตา' },
  { key: 'pigment', en: 'Fade dark spots', th: 'ลดจุดด่างดำ', hintEn: 'Lightens sun spots & melasma', hintTh: 'ช่วยให้ฝ้า กระ จุดด่างดำจางลง' },
];

const fmtMetric = (m: Metric, x: number) =>
  m.unit === '' ? x.toFixed(2) : m.unit === '°' ? `${Math.round(x)}°` : `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(1)} mm`;

function safeApply(engine: EditEngine, params: EditParams, natural: boolean, model: FaceModel): ApplyResult {
  try {
    return engine.apply(params, { natural });
  } catch (err) {
    console.error('Edit engine failed', err);
    return { positions: model.positions, effective: params, naturalness: 100, notes: [] };
  }
}

function presetActive(target: EditParams, params: EditParams): boolean {
  const keys = Object.keys(target);
  return keys.length > 0 && keys.every((k) => Math.abs((target[k] ?? 0) - (params[k] ?? 0)) <= 0.02);
}

async function blobToCanvas(blob: Blob): Promise<HTMLCanvasElement> {
  const bmp = await createImageBitmap(blob);
  const c = document.createElement('canvas');
  c.width = bmp.width;
  c.height = bmp.height;
  c.getContext('2d')?.drawImage(bmp, 0, 0);
  bmp.close();
  return c;
}

export function StudioWorkspace({
  lang,
  model,
  previousModel,
  engineMode,
  onSetLang,
  onSwitchEngine,
  onNewScan,
  onRetake,
}: {
  lang: Lang;
  model: FaceModel;
  previousModel?: FaceModel | null;
  engineMode: EngineMode;
  onSetLang(l: Lang): void;
  onSwitchEngine(mode: EngineMode): void;
  onNewScan(): void;
  onRetake(): void;
}) {
  const th = lang === 'th';
  const reduced = useReducedMotion();
  const [exportNote, setExportNote] = useState<string | null>(null);
  const [scanBaseline, setScanBaseline] = useState<Float32Array | null>(() => previousModel?.positions ?? null);
  const [scanCompare, setScanCompare] = useState<ScanComparisonSummary | null>(null);
  const [skinBakedNote, setSkinBakedNote] = useState<string | null>(null);

  const handleSelectSurface = useCallback((next: SurfaceMode) => {
    setSurface(next);
    if (next === 'photo' && !skinBakedNote) {
      void bakeSeamlessSkinTexture(model).then((r) => {
        if (r.usedV2Worker) setSkinBakedNote(`${r.elapsedMs.toFixed(1)} ms`);
      });
    }
  }, [model, skinBakedNote]);

  const handleExportGlb = useCallback(() => {
    try {
      const r = downloadWatertightGlb(result.positions, model.triangles, 'face-studio-watertight.glb');
      setExportNote(th ? `ส่งออก .GLB แล้ว (${Math.round(r.bytes / 1024)} KB · ${r.elapsedMs} ms)` : `Exported .GLB (${Math.round(r.bytes / 1024)} KB · ${r.elapsedMs} ms)`);
    } catch {
      setExportNote(th ? 'ไม่สามารถส่งออก .GLB ได้' : 'Could not export .GLB');
    }
  }, [model.triangles, th]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleExportObj = useCallback(() => {
    try {
      const r = downloadWatertightObj(result.positions, model.triangles, 'face-studio-watertight.obj');
      setExportNote(th ? `ส่งออก .OBJ แล้ว (${Math.round(r.bytes / 1024)} KB · ${r.elapsedMs} ms)` : `Exported .OBJ (${Math.round(r.bytes / 1024)} KB · ${r.elapsedMs} ms)`);
    } catch {
      setExportNote(th ? 'ไม่สามารถส่งออก .OBJ ได้' : 'Could not export .OBJ');
    }
  }, [model.triangles, th]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleCompareScan = useCallback(() => {
    if (!scanBaseline) {
      setScanBaseline(new Float32Array(result.positions));
      setScanCompare(null);
      setExportNote(th ? 'บันทึกสแกนฐานเรียบร้อยแล้ว' : 'Saved current scan as baseline');
      return;
    }
    try {
      const cmp = compareScansUpperCranium(scanBaseline, result.positions, model.triangles);
      setScanCompare(cmp);
    } catch {
      setExportNote(th ? 'ไม่สามารถเปรียบเทียบสแกนได้' : 'Could not compare scans');
    }
  }, [scanBaseline, model.triangles, th]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- Core engines (once per model) ----
  const editEngine = useMemo(() => createEditEngine(model), [model]);
  const photo = useMemo(() => {
    try { return createPhotoRenderer(model); } catch { return null; }
  }, [model]);
  const controlsById = useMemo(() => new Map(editEngine.controls.map((c) => [c.id, c])), [editEngine]);
  const featureControls = useMemo(() => {
    const m = new Map<FeatureId, string[]>();
    for (const f of editEngine.features) m.set(f.id, f.controlIds.filter((id) => controlsById.has(id)));
    return m;
  }, [editEngine, controlsById]);
  const shapeFeatures = useMemo(
    () => FEATURE_ORDER.filter((f) => f !== 'skin' && (featureControls.get(f)?.length ?? 0) > 0),
    [featureControls],
  );

  // ---- Document & history ----
  const [hist, dispatch] = useReducer(historyReducer, undefined, () => initHistory());
  const doc = currentDoc(hist);
  const pristine = isPristine(doc);
  const [natural, setNatural] = useState(true);
  const result = useMemo(() => safeApply(editEngine, doc.params, natural, model), [editEngine, doc.params, natural, model]);

  useMemo(() => setMetricsCalibration(model.stats.profilePrior === 'thai' ? thaiProfilePrior() : CANONICAL_POSITIONS), [model]);
  const metricsBefore = useMemo(() => computeMetrics(model.positions), [model]);
  const metricsAfter = useMemo(() => computeMetrics(result.positions), [result.positions]);
  const portraitMetrics = useMemo(() => extractPortraitMetrics({ ...model, positions: result.positions }), [model, result.positions]);

  const liveDoc = useRef<StudioDoc>(doc);
  liveDoc.current = doc;
  const tweenRef = useRef<TweenHandle | null>(null);
  const cancelTween = () => { tweenRef.current?.cancel(); tweenRef.current = null; };
  useEffect(() => () => cancelTween(), []);

  // ---- UI state ----
  const [dockTab, setDockTab] = useState<DockTab>('explore');
  const [sheetOpen, setSheetOpen] = useState(true);
  const [activeFeature, setActiveFeature] = useState<FeatureId>(() => (shapeFeatures.includes('nose') ? 'nose' : shapeFeatures[0] ?? 'face'));
  const [mode, setMode] = useState<ViewMode>('3d');
  const [surface, setSurface] = useState<SurfaceMode>('clay');
  const [showHead, setShowHead] = useState(false);
  const [hairStyle, setHairStyle] = useState<HairStyle>(() => {
    const v = safeStorage.get('fs.hairStyle') as HairStyle | null;
    return v && HAIR_STYLES.includes(v) ? v : 'short';
  });
  const [viewOpen, setViewOpen] = useState(false);
  const [rawOpen, setRawOpen] = useState(false);
  const [measureOn, setMeasureOn] = useState(false);
  const [showGuides, setShowGuides] = useState(false);
  const [comparing, setComparing] = useState(false);
  const [split, setSplit] = useState(false);
  const [splitPos, setSplitPos] = useState(0.5);
  const [morph, setMorph] = useState(100);
  const [healMode, setHealMode] = useState(false);
  const [liveOn, setLiveOn] = useState(false);
  const [busy, setBusy] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const toastTimer = useRef<number | null>(null);
  const showToast = useCallback((msg: string) => {
    setToast(msg);
    if (toastTimer.current !== null) window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), 2400);
  }, []);
  useEffect(() => () => { if (toastTimer.current !== null) window.clearTimeout(toastTimer.current); }, []);

  // Recovery preview timeline
  const [recoveryIdx, setRecoveryIdx] = useState(RECOVERY_STAGES.length - 1);
  const editedMap = useMemo(() => editedFeatures(doc.params, (id) => controlsById.get(id)?.feature), [doc.params, controlsById]);
  const recoveryDay = RECOVERY_STAGES[recoveryIdx].day;
  const recoveryOn = dockTab === 'explore' && recoveryDay < 365 && editedMap.size > 0;
  const displayPositions = useMemo(
    () => (recoveryOn ? applySwelling(result.positions, model.triangles, (i) => editEngine.featureOfVertex(i), editedMap, recoveryDay) : result.positions),
    [recoveryOn, result.positions, model.triangles, editEngine, editedMap, recoveryDay],
  );

  // Saved looks & procedures
  const looksStore = useMemo(() => new LocalLooksStore(), []);
  const [savedLooks, setSavedLooks] = useState<SavedLook[]>([]);
  const [plannerProcId, setPlannerProcId] = useState(PLANNER[0].id);
  const [compareSel, setCompareSel] = useState<Technique[]>([]);
  const [techCompare, setTechCompare] = useState<{ a: Technique; b: Technique } | null>(null);
  const [procedureInfo, setProcedureInfo] = useState<ProcedureMatch | null>(null);
  useEffect(() => { looksStore.list().then(setSavedLooks).catch(() => {}); }, [looksStore]);
  const procedures = useMemo(() => matchProcedures(result.effective, doc.skin), [result.effective, doc.skin]);
  const chomWindow = useMemo(() => (typeof window !== 'undefined' ? chomTarget() : null), []);

  // Skin retouch worker
  const [skinTex, setSkinTex] = useState<RGBAImage | null>(null);
  const [blemishCount, setBlemishCount] = useState<number | null>(null);
  const runnerRef = useRef<SkinRunner | null>(null);
  useEffect(() => {
    const r = createSkinRunner(model, (img) => setSkinTex(img), (msg) => console.warn('Skin:', msg));
    runnerRef.current = r;
    let alive = true;
    r.ready.then((b) => { if (alive) setBlemishCount(b.length); });
    return () => { alive = false; r.dispose(); runnerRef.current = null; };
  }, [model]);
  const creaseVal = Math.max(0, doc.params['eyes.crease'] ?? 0);
  const dimpleVal = Math.max(0, doc.params['lips.dimples'] ?? 0);
  useEffect(() => {
    runnerRef.current?.request({ ...doc.skin, eyelidCrease: creaseVal, dimples: dimpleVal });
  }, [doc.skin, creaseVal, dimpleVal]);

  // ---- FaceViewer mount & sync ----
  const viewerHostRef = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<FaceViewer | null>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const sculptRef = useRef<{ feature: FeatureId; vertex: { x: number; y: number }; chinY: number; start: EditParams } | null>(null);

  const preview = useCallback((d: StudioDoc) => {
    liveDoc.current = d;
    dispatch({ type: 'preview', doc: d });
  }, []);
  const commit = useCallback((d: StudioDoc) => {
    liveDoc.current = d;
    dispatch({ type: 'commit', doc: d });
  }, []);

  const pickHair = useCallback((style: HairStyle) => {
    setHairStyle(style);
    safeStorage.set('fs.hairStyle', style);
  }, []);

  useEffect(() => {
    if (!viewerHostRef.current) return;
    const v = new FaceViewer(viewerHostRef.current, {
      reducedMotion: reduced,
      onTap: (x, y) => {
        const hit = viewerRef.current?.pickVertex(x, y);
        if (hit == null) return;
        const f = editEngine.featureOfVertex(hit);
        if (f === 'skin') { setDockTab('skin'); setSheetOpen(true); }
        else if (shapeFeatures.includes(f)) { setActiveFeature(f); setDockTab('refine'); setSheetOpen(true); }
      },
      onSculptStart: (vertex) => {
        if (healMode) return false;
        const feature = editEngine.featureOfVertex(vertex);
        if (feature === 'skin') return false;
        const pos = liveDoc.current ? model.positions : model.positions;
        const vx = { x: pos[vertex * 3], y: pos[vertex * 3 + 1] };
        const chinY = pos[LM.chin * 3 + 1];
        const map = sculptMapping(feature, vx, chinY);
        if (!Object.keys(map).length) return false;
        sculptRef.current = { feature, vertex: vx, chinY, start: { ...liveDoc.current.params } };
        return true;
      },
      onSculptMove: (dx, dy) => {
        const s = sculptRef.current;
        if (!s) return;
        const yaw = viewerRef.current?.getYaw() ?? 0;
        const { params } = sculptParams(s.start, s.feature, s.vertex, s.chinY, yaw, dx, dy);
        preview({ ...liveDoc.current, params });
      },
      onSculptEnd: () => {
        if (!sculptRef.current) return;
        sculptRef.current = null;
        commit(liveDoc.current);
      },
    });
    v.setHeadVisible(false);
    v.setDisplayMode('clay');
    v.setModel(model);
    viewerRef.current = v;
    return () => { v.dispose(); viewerRef.current = null; };
  // Mount once per model
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model, editEngine, reduced]);

  useEffect(() => { viewerRef.current?.setDisplayMode(surface); }, [surface]);
  useEffect(() => { viewerRef.current?.setHeadVisible(showHead); }, [showHead]);
  useEffect(() => { viewerRef.current?.setHairStyle(hairStyle); }, [hairStyle]);
  useEffect(() => { viewerRef.current?.setMeasureOverlay(measureOn && mode === '3d', th); }, [measureOn, mode, th]);
  useEffect(() => { viewerRef.current?.setMorph(morph >= 100 ? null : morph / 100); }, [morph]);
  useEffect(() => {
    const v = viewerRef.current;
    if (!v) return;
    v.setSplit(split && mode === '3d' && !comparing ? splitPos : null);
  }, [split, mode, comparing, splitPos]);
  useEffect(() => {
    const v = viewerRef.current;
    if (!v) return;
    v.updatePositions(comparing ? model.positions : displayPositions);
    v.updateTexture(comparing ? model.texture : (skinTex ?? model.texture));
  }, [comparing, model, displayPositions, skinTex]);

  // Close `View` popover on outside click
  useEffect(() => {
    if (!viewOpen) return;
    const onDown = (e: PointerEvent) => {
      if ((e.target as HTMLElement | null)?.closest('.gp-view-pop, .gp-view-btn')) return;
      setViewOpen(false);
    };
    document.addEventListener('pointerdown', onDown, true);
    return () => document.removeEventListener('pointerdown', onDown, true);
  }, [viewOpen]);

  // Keyboard shortcuts
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        dispatch({ type: e.shiftKey ? 'redo' : 'undo' });
        return;
      }
      if (mod && e.key.toLowerCase() === 'y') { e.preventDefault(); dispatch({ type: 'redo' }); return; }
      if (mod || e.altKey) return;
      if (e.key === '\\' && !e.repeat) setComparing(true);
      if (e.key.toLowerCase() === 'r' && !e.repeat) viewerRef.current?.resetView();
    };
    const up = (e: KeyboardEvent) => { if (e.key === '\\') setComparing(false); };
    window.addEventListener('keydown', down);
    window.addEventListener('keyup', up);
    return () => { window.removeEventListener('keydown', down); window.removeEventListener('keyup', up); };
  }, []);

  // ---- Photo mode canvases ----
  const photoOrigRef = useRef<HTMLCanvasElement>(null);
  const photoEditRef = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (!photo || mode !== 'photo') return;
    if (photoOrigRef.current) {
      const out = createImage(photo.width, photo.height);
      photo.render(model.positions, model.texture, out);
      toCanvas(out, photoOrigRef.current);
    }
    if (photoEditRef.current) {
      const out = createImage(photo.width, photo.height);
      photo.render(comparing ? model.positions : displayPositions, comparing ? model.texture : (skinTex ?? model.texture), out);
      toCanvas(out, photoEditRef.current);
    }
  }, [photo, mode, model, comparing, displayPositions, skinTex]);

  const onPhotoTap = (e: RPointerEvent<HTMLDivElement>) => {
    if (!photo || !model.frontal) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const pt = containToImage(rect, photo.width, photo.height, e.clientX, e.clientY);
    if (!pt) return;
    if (healMode) {
      const spot: HealSpot = { u: pt.x / photo.width, v: 1 - pt.y / photo.height, radius: 0.014 };
      commit({ ...liveDoc.current, skin: { ...liveDoc.current.skin, heals: [...liveDoc.current.skin.heals, spot] } });
      showToast(th ? 'แต้มลบจุดเรียบร้อย' : 'Spot healed');
      return;
    }
    const idx = nearestLandmark(model.frontal.landmarks, photo.width, photo.height, pt.x, pt.y);
    if (idx !== null && idx >= 0) {
      const f = editEngine.featureOfVertex(idx);
      if (f === 'skin') { setDockTab('skin'); setSheetOpen(true); }
      else if (shapeFeatures.includes(f)) { setActiveFeature(f); setDockTab('refine'); setSheetOpen(true); }
    }
  };

  // ---- Actions ----
  const applyParam = (id: string, value: number, phase: 'start' | 'move' | 'end') => {
    const next: StudioDoc = { ...liveDoc.current, params: { ...liveDoc.current.params, [id]: value } };
    if (phase === 'end') commit(next);
    else preview(next);
  };
  const applySkin = (key: SkinKey, value: number, phase: 'start' | 'move' | 'end') => {
    const next: StudioDoc = { ...liveDoc.current, skin: { ...liveDoc.current.skin, [key]: value } };
    if (phase === 'end') commit(next);
    else preview(next);
  };
  const applyPreset = (p: Preset | null) => {
    cancelTween();
    if (!p) {
      commit({ ...liveDoc.current, params: {} });
      showToast(th ? 'รีเซ็ตเป็นธรรมชาติแล้ว' : 'Back to natural you');
      return;
    }
    const on = presetActive(p.params, doc.params);
    const target = { ...liveDoc.current.params };
    for (const [k, v] of Object.entries(p.params)) target[k] = on ? 0 : v;
    tweenRef.current = runParamTween(
      liveDoc.current.params,
      target,
      reduced ? 0 : 380,
      (params) => preview({ ...liveDoc.current, params }),
      (params) => { tweenRef.current = null; commit({ ...liveDoc.current, params }); },
    );
  };
  const applyBalanced = (controls: readonly string[], targets: readonly string[], label: string) => {
    const suggested = balanceFeature(editEngine, liveDoc.current.params, [...controls], [...targets]);
    commit({ ...liveDoc.current, params: suggested.params });
    showToast(label);
  };
  const resetFeature = (f: FeatureId) => {
    if (f === 'skin') { commit({ ...liveDoc.current, skin: emptyDoc().skin }); return; }
    const ids = new Set(featureControls.get(f) ?? []);
    const nextParams: EditParams = {};
    for (const [k, v] of Object.entries(liveDoc.current.params)) if (!ids.has(k)) nextParams[k] = v;
    commit({ ...liveDoc.current, params: nextParams });
  };
  const resetAll = () => {
    cancelTween();
    setHealMode(false);
    setMorph(100);
    commit(emptyDoc());
    showToast(th ? 'รีเซ็ตทั้งหมดแล้ว' : 'All edits reset');
  };
  const autoRetouch = () => {
    commit({ ...liveDoc.current, skin: { ...liveDoc.current.skin, ...AUTO_SKIN } });
    showToast(th ? 'ปรับผิวอัตโนมัติแล้ว' : 'Auto retouch applied');
  };

  const saveLook = async () => {
    if (!viewerRef.current) return;
    try {
      const thumb = await makeThumbnail(await viewerRef.current.snapshot());
      const look: SavedLook = {
        id: newLookId(),
        name: `Look ${savedLooks.length + 1}`,
        createdAt: new Date().toISOString(),
        params: { ...doc.params },
        skin: {
          clearBlemishes: doc.skin.clearBlemishes,
          smooth: doc.skin.smooth,
          evenTone: doc.skin.evenTone,
          wrinkles: doc.skin.wrinkles ?? 0,
          pigment: doc.skin.pigment ?? 0,
          healCount: doc.skin.heals.length,
        },
        naturalness: result.naturalness,
        thumbnail: thumb,
        source: model.source,
      };
      await looksStore.save(look);
      setSavedLooks(await looksStore.list());
      showToast(th ? 'บันทึกลุคไว้ในเครื่องแล้ว' : 'Look saved on this device');
    } catch {
      showToast(th ? 'บันทึกลุคไม่สำเร็จ' : "Couldn't save look");
    }
  };

  const applySavedLook = (l: SavedLook) => {
    commit({
      params: { ...l.params },
      skin: {
        ...doc.skin,
        clearBlemishes: l.skin.clearBlemishes,
        smooth: l.skin.smooth,
        evenTone: l.skin.evenTone,
        wrinkles: l.skin.wrinkles ?? 0,
        pigment: l.skin.pigment ?? 0,
      },
    });
    showToast(`${l.name}`);
  };

  const shareImage = async () => {
    if (busy || !viewerRef.current) return;
    setBusy(true);
    try {
      const blob = await viewerRef.current.snapshot();
      const file = new File([blob], `face-studio-${Date.now()}.png`, { type: 'image/png' });
      await shareOrDownload(file, 'Face Studio', () => {
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url; a.download = file.name;
        document.body.appendChild(a); a.click(); a.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 4000);
      });
      showToast(th ? 'บันทึกภาพแล้ว' : 'Image saved');
    } finally {
      setBusy(false);
    }
  };

  const exportSummary = async () => {
    if (busy || !viewerRef.current) return;
    setBusy(true);
    try {
      const v = viewerRef.current;
      v.updatePositions(model.positions); v.updateTexture(model.texture);
      const before = await blobToCanvas(await v.snapshot());
      v.updatePositions(displayPositions); v.updateTexture(skinTex ?? model.texture);
      const after = await blobToCanvas(await v.snapshot());
      const blob = await buildReport({ before, after, procedures: procedures.matches, metricsBefore, metricsAfter, naturalness: result.naturalness, th });
      const file = new File([blob], `face-studio-summary-${Date.now()}.png`, { type: 'image/png' });
      await shareOrDownload(file, 'Consultation Summary', () => {
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url; a.download = file.name;
        document.body.appendChild(a); a.click(); a.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 4000);
      });
      showToast(th ? 'บันทึกรายงานสรุปแล้ว' : 'Summary saved');
    } finally {
      setBusy(false);
    }
  };

  const exportClinicalReport = async () => {
    if (busy || !viewerRef.current) return;
    setBusy(true);
    try {
      const noseEdited = Object.entries(doc.params).some(([k, v]) => k.startsWith('nose.') && Math.abs(v) > 0.01);
      const noseFocus = Array.from(model.positions.slice(LM.noseTip * 3, LM.noseTip * 3 + 3));
      const tiles = await viewerRef.current.captureViews(
        noseEdited
          ? ['front', 'profileRight',
            { view: 'profileRight', zoom: 2.1, focus: noseFocus, measure: true, label: th ? 'จมูก ด้านข้าง (ใกล้)' : 'Nose profile' },
            { view: 'base', zoom: 2.1, focus: noseFocus, label: th ? 'จมูก มุมล่าง (ใกล้)' : 'Nose base' }]
          : ['front', 'right', 'profileRight', 'base'],
        ['profileRight'],
      );
      const blob = await buildClinicalReport({ tiles, metricsBefore, metricsAfter, procedures: procedures.matches, naturalness: result.naturalness, th });
      const file = new File([blob], `face-studio-3d-report-${Date.now()}.png`, { type: 'image/png' });
      await shareOrDownload(file, '3D Report', () => {
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url; a.download = file.name;
        document.body.appendChild(a); a.click(); a.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 4000);
      });
      showToast(th ? 'บันทึกรายงาน 3 มิติแล้ว' : '3D report saved');
    } finally {
      setBusy(false);
    }
  };

  const sendChom = async () => {
    if (!chomWindow || !viewerRef.current || procedures.matches.length === 0) return;
    setBusy(true);
    try {
      const blob = await viewerRef.current.snapshot();
      const url = await new Promise<string>((res) => { const r = new FileReader(); r.onload = () => res(String(r.result)); r.readAsDataURL(blob); });
      const msg = buildLookMessage({
        procedures: procedures.matches.map((m) => m.procedure.id),
        controls: result.effective,
        thumbnail: url,
      });
      if (msg) {
        await sendLookToChom(msg, chomWindow);
        showToast(th ? 'ส่งลุคให้ CHOM แล้ว' : 'Sent to CHOM');
      }
    } finally {
      setBusy(false);
    }
  };

  const onSplitDrag = (e: RPointerEvent<HTMLDivElement>) => {
    if (e.type === 'pointerdown') e.currentTarget.setPointerCapture(e.pointerId);
    else if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
    const r = stageRef.current?.getBoundingClientRect();
    if (r) setSplitPos(Math.min(0.95, Math.max(0.05, (e.clientX - r.left) / r.width)));
  };

  const activeControls = (featureControls.get(activeFeature) ?? []).map((id) => controlsById.get(id)!).filter(Boolean);
  const cm = model.stats.clinicalMetrics;
  const band = naturalnessBand(result.naturalness);
  const activePlannerProc = PLANNER.find((p) => p.id === plannerProcId) ?? PLANNER[0];

  const moveCamera = (v: ViewName) => { setMode('3d'); viewerRef.current?.setView(v); };

  return (
    <div className="fs-screen gp-studio">
      <h1 className="fs-sr-only">{th ? 'สตูดิโอใบหน้า' : 'Face studio'}</h1>
      {/* Edge-to-edge full-bleed 3D / Photo Stage */}
      <div className="gp-stage" ref={stageRef}>
        <div className={`gp-viewer${mode === 'photo' && photo ? ' is-hidden' : ''}`} ref={viewerHostRef} />

        {photo && mode === 'photo' && (
          <div className="gp-photo-wrap" onPointerDown={onPhotoTap}>
            <canvas ref={photoOrigRef} className="gp-photo-canvas" />
            <canvas
              ref={photoEditRef}
              className="gp-photo-canvas"
              style={split && !comparing ? { clipPath: `inset(0 0 0 ${splitPos * 100}%)` } : undefined}
            />
          </div>
        )}

        {split && !comparing && (
          <div className="gp-split-line" style={{ left: `${splitPos * 100}%` }} onPointerDown={onSplitDrag} onPointerMove={onSplitDrag}>
            <span className="gp-split-knob">↔</span>
          </div>
        )}

        {comparing && <span className="gp-badge">{th ? 'ต้นฉบับ' : 'Original'}</span>}
        {toast && <div className="gp-toast" role="status">{toast}</div>}

        {/* Minimal floating top bar */}
        <header className="top-bar is-floating">
          <div className="top-bar__actions">
            <span className="wordmark">face studio</span>
            {photo && (
              <div className="surface-toggle" role="group" aria-label="View mode">
                <button type="button" className={mode === '3d' ? 'is-on' : ''} onClick={() => setMode('3d')}>3D</button>
                <button type="button" className={mode === 'photo' ? 'is-on' : ''} onClick={() => setMode('photo')}>{th ? 'ภาพ' : 'Photo'}</button>
              </div>
            )}
            {mode === '3d' && (
              <div className="gp-view-wrap">
                <button type="button" className={`bar-chip gp-view-btn${viewOpen ? ' is-on' : ''}`} onClick={() => setViewOpen((o) => !o)}>
                  {th ? 'มุมมอง' : 'View'}
                </button>
                {viewOpen && (
                  <div className="gp-view-pop" role="dialog" aria-label="3D view options">
                    <span className="readout-card__kicker">{th ? 'โมเดล' : '3D Model'}</span>
                    <div className="gp-pop-row">
                      <button type="button" className={`gp-pill${!showHead ? ' is-on' : ''}`} onClick={() => setShowHead(false)}>{th ? 'ใบหน้าเท่านั้น' : 'Face only'}</button>
                      <button type="button" className={`gp-pill${showHead ? ' is-on' : ''}`} onClick={() => setShowHead(true)}>{th ? 'ศีรษะและผม' : 'Head & hair'}</button>
                    </div>
                    {showHead && (
                      <>
                        <span className="readout-card__kicker" style={{ marginTop: 8 }}>{th ? 'ทรงผม' : 'Hair'}</span>
                        <div className="gp-pop-row is-wrap">
                          {HAIR_STYLES.map((st) => (
                            <button key={st} type="button" className={`gp-pill${hairStyle === st ? ' is-on' : ''}`} onClick={() => pickHair(st)}>
                              {st.charAt(0).toUpperCase() + st.slice(1)}
                            </button>
                          ))}
                        </div>
                      </>
                    )}
                    <span className="readout-card__kicker" style={{ marginTop: 8 }}>{th ? 'พื้นผิว' : 'Surface'}</span>
                    <div className="gp-pop-row is-wrap">
                      {([
                        ['clay', th ? 'ปูนปลาสเตอร์' : 'Plaster'],
                        ['photo', th ? 'ผิวจริง' : 'True Skin'],
                        ['wire', th ? 'ตาข่าย' : 'Wire'],
                        ['points', th ? 'จุด' : 'Points'],
                        ['heat', th ? 'แผนที่เปลี่ยนแปลง' : 'Change Map'],
                      ] as const).map(([s, label]) => (
                        <button key={s} type="button" className={`gp-pill${surface === s ? ' is-on' : ''}`} onClick={() => handleSelectSurface(s)}>
                          {label}
                        </button>
                      ))}
                    </div>
                    <span className="readout-card__kicker" style={{ marginTop: 8 }}>{th ? 'มุมกล้อง' : 'Angles'}</span>
                    <div className="gp-pop-row is-wrap">
                      {([['front', 'Front'], ['left', 'Left ¾'], ['right', 'Right ¾'], ['profile', 'Profile'], ['base', 'Basal']] as const).map(([v, label]) => (
                        <button key={v} type="button" className="gp-pill" onClick={() => moveCamera(v)}>{label}</button>
                      ))}
                      <button type="button" className={`gp-pill${measureOn ? ' is-on' : ''}`} onClick={() => setMeasureOn((m) => !m)}>
                        {th ? 'ไม้บรรทัด 3D' : 'Measure'}
                      </button>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="top-bar__actions">
            {!pristine && (
              <span className={`gp-natural is-${band}`} title="Naturalness score">
                {Math.round(result.naturalness)}/100
              </span>
            )}
            <div className="lang-pill" role="group" aria-label="Language">
              <button type="button" className={lang === 'th' ? 'is-on' : ''} onClick={() => onSetLang('th')}>ไทย</button>
              <button type="button" className={lang === 'en' ? 'is-on' : ''} onClick={() => onSetLang('en')}>EN</button>
            </div>
            <button type="button" className="bar-icon-btn" onClick={() => setRawOpen(true)} aria-label="Developer & raw data" title="Raw data">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <polyline points="8 7 3 12 8 17" />
                <polyline points="16 7 21 12 16 17" />
              </svg>
            </button>
            <button type="button" className="bar-chip" onClick={onNewScan}>{th ? 'สแกนใหม่' : 'New scan'}</button>
          </div>
        </header>

        {/* Quiet floating bottom-left stage actions */}
        <div className="gp-stage-actions">
          <button type="button" className="bar-chip" disabled={!canUndo(hist)} onClick={() => dispatch({ type: 'undo' })}>{th ? 'ย้อนกลับ' : 'Undo'}</button>
          <button type="button" className="bar-chip" disabled={!canRedo(hist)} onClick={() => dispatch({ type: 'redo' })}>{th ? 'ทำซ้ำ' : 'Redo'}</button>
          <button
            type="button"
            className={`bar-chip${comparing ? ' is-on' : ''}`}
            onPointerDown={() => setComparing(true)}
            onPointerUp={() => setComparing(false)}
            onPointerLeave={() => setComparing(false)}
          >
            {th ? 'เทียบต้นฉบับ' : 'Compare'}
          </button>
          <button type="button" className={`bar-chip${split ? ' is-on' : ''}`} onClick={() => setSplit((s) => !s)}>{th ? 'แบ่งครึ่ง' : 'Split'}</button>
          {!pristine && (
            <button type="button" className="bar-chip" onClick={resetAll}>{th ? 'รีเซ็ต' : 'Reset'}</button>
          )}
        </div>

        {!pristine && mode === '3d' && (
          <label className="gp-morph-bar">
            <span>{th ? 'ก่อน' : 'Before'}</span>
            <input type="range" min={0} max={100} value={morph} onChange={(e) => setMorph(Number(e.target.value))} aria-label="Before to after" />
            <span>{th ? 'หลัง' : 'After'}</span>
          </label>
        )}
      </div>

      {/* Collapsible floating Gallery Sheet (zero permanent heavy sidebar) */}
      <aside className={`gp-sheet${sheetOpen ? ' is-open' : ' is-collapsed'}`} aria-label="Studio tools">
        <button type="button" className="gp-sheet-handle" onClick={() => setSheetOpen((o) => !o)} aria-expanded={sheetOpen}>
          <span>{sheetOpen ? (th ? 'ซ่อนแผง' : 'Hide panel') : (th ? 'เปิดเครื่องมือ' : 'Open tools')}</span>
        </button>

        <nav className="gp-tabs" role="tablist" aria-label="Studio sections">
          {([
            ['explore', th ? 'วิเคราะห์' : 'Explore'],
            ['refine', th ? 'ปรับทรง' : 'Refine'],
            ['skin', th ? 'ผิว' : 'Skin'],
            ['looks', th ? 'ลุค' : 'Looks'],
            ['export', th ? 'ส่งออก' : 'Export'],
          ] as const).map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={dockTab === id}
              className={`gp-tab${dockTab === id ? ' is-on' : ''}`}
              onClick={() => { setDockTab(id); setSheetOpen(true); }}
            >
              {label}
            </button>
          ))}
        </nav>

        <div className="gp-sheet-body">
          {dockTab === 'explore' && (
            <div className="gp-stack">
              <div className="gp-hero-block">
                <div className="readout-card__head">
                  <div>
                    <span className="readout-card__kicker">{th ? 'สัดส่วนหลัก' : 'Proportion balance'}</span>
                    <h2 className="readout-card__title">{th ? 'ฐานจมูกเทียบหัวตา' : 'Nose width vs. inner eyes'}</h2>
                  </div>
                  <strong className="readout-card__num">{portraitMetrics.balanceRatio.toFixed(2)}×</strong>
                </div>
                <div className="balance-scale" aria-hidden="true">
                  <span className="balance-scale__band" />
                  <span className="balance-scale__pin" style={{ left: `${balanceScalePercent(portraitMetrics.balanceRatio)}%` }} />
                </div>
              </div>

              <div className="gp-row-list">
                <button type="button" className="gp-row" onClick={() => { moveCamera('front'); setMeasureOn(true); }}>
                  <span>01 · {th ? 'ความกว้างฐานจมูก' : 'Nose base width'}</span>
                  <strong>{portraitMetrics.noseWidthMm.toFixed(1)} mm</strong>
                </button>
                <button type="button" className="gp-row" onClick={() => { moveCamera('front'); setMeasureOn(true); }}>
                  <span>02 · {th ? 'ระยะห่างหัวตา' : 'Inner eye spacing'}</span>
                  <strong>{portraitMetrics.innerEyeMm.toFixed(1)} mm</strong>
                </button>
                <button type="button" className="gp-row" onClick={() => { moveCamera('profile'); setMeasureOn(true); }}>
                  <span>03 · {th ? 'ความยาวสันจมูก' : 'Bridge length'}</span>
                  <strong>{portraitMetrics.bridgeLengthMm.toFixed(1)} mm</strong>
                </button>
                <button type="button" className="gp-row" onClick={() => { moveCamera('profile'); setMeasureOn(true); }}>
                  <span>04 · {th ? 'ความโด่งปลายจมูก' : 'Tip projection'}</span>
                  <strong>{portraitMetrics.tipProjectionMm.toFixed(1)} mm</strong>
                </button>
              </div>

              {photo && (
                <button type="button" className={`gp-pill-wide${showGuides ? ' is-on' : ''}`} onClick={() => { setShowGuides((g) => !g); setMode('photo'); }}>
                  {showGuides ? (th ? 'ซ่อนเส้นสัดส่วนบนรูป' : 'Hide proportion guides') : (th ? 'แสดงเส้นสัดส่วนบนรูป' : 'Show proportion guides on photo')}
                </button>
              )}

              <div className="gp-section">
                <span className="readout-card__kicker">{th ? 'จำลองการฟื้นตัว' : 'Recovery preview'}</span>
                <div className="gp-pop-row is-wrap">
                  {RECOVERY_STAGES.map((s, i) => (
                    <button key={s.day} type="button" disabled={editedMap.size === 0} className={`gp-pill${i === recoveryIdx ? ' is-on' : ''}`} onClick={() => setRecoveryIdx(i)}>
                      {th ? s.th : s.en}
                    </button>
                  ))}
                </div>
                <p className="gp-note">{stageNote(recoveryDay, [...editedMap.keys()], th)}</p>
              </div>

              <div className="gp-section">
                <span className="readout-card__kicker">{th ? 'อัตราส่วนใบหน้าทั้งหมด' : 'All proportion metrics'}</span>
                {metricsAfter.map((m, i) => {
                  const st = metricStatus(m);
                  const b = metricsBefore[i];
                  const changed = Math.abs(m.value - b.value) > (m.unit === '' ? 0.005 : 0.3);
                  return (
                    <div key={m.id} className="gp-metric-row">
                      <div>
                        <span className="gp-metric-name">{th ? m.th : m.en}</span>
                        <small className={`gp-metric-tag is-${st}`}>
                          {st === 'in' ? (th ? 'ทั่วไป' : 'Typical') : st === 'low' ? (th ? 'ต่ำกว่าช่วง' : 'Below') : (th ? 'สูงกว่าช่วง' : 'Above')}
                          {' · '}{fmtMetric(m, m.range[0])}–{fmtMetric(m, m.range[1])}
                        </small>
                      </div>
                      <strong className="gp-metric-val">
                        {changed ? `${fmtMetric(m, b.value)} → ${fmtMetric(m, m.value)}` : fmtMetric(m, m.value)}
                      </strong>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {dockTab === 'refine' && (
            <div className="gp-stack">
              <div className="gp-pop-row is-wrap">
                {shapeFeatures.map((f) => (
                  <button
                    key={f}
                    type="button"
                    className={`gp-pill${activeFeature === f ? ' is-on' : ''}`}
                    onClick={() => setActiveFeature(f)}
                  >
                    {th ? FEATURE_LABEL[f].th : FEATURE_LABEL[f].en}
                  </button>
                ))}
              </div>

              <div className="gp-inline-head">
                <h3 className="gp-serif-sub">{th ? FEATURE_LABEL[activeFeature].th : FEATURE_LABEL[activeFeature].en}</h3>
                <button type="button" className="link-upload" onClick={() => resetFeature(activeFeature)}>
                  {th ? 'รีเซ็ตส่วนนี้' : 'Reset'}
                </button>
              </div>

              {activeFeature === 'nose' && (
                <div className="gp-pop-row is-wrap">
                  <button type="button" className="gp-pill is-accent" onClick={() => applyBalanced(NOSE_BALANCE.controls, NOSE_BALANCE.targets, th ? 'ปรับสมดุลจมูกแล้ว' : 'Balanced proportions')}>
                    {th ? 'ปรับสมดุลอัตโนมัติ' : 'Balance proportions'}
                  </button>
                  {NOSE_SHAPES.map((p) => (
                    <button key={p.id} type="button" className={`gp-pill${presetActive(p.params, doc.params) ? ' is-on' : ''}`} onClick={() => applyPreset(p)}>
                      {p.label}
                    </button>
                  ))}
                </div>
              )}
              {activeFeature === 'jaw' && (
                <div className="gp-pop-row is-wrap">
                  <button type="button" className="gp-pill is-accent" onClick={() => applyBalanced(PROFILE_BALANCE.controls, PROFILE_BALANCE.targets, th ? 'ปรับสมดุลด้านข้างแล้ว' : 'Balanced profile')}>
                    {th ? 'ปรับสมดุลด้านข้าง' : 'Balance profile'}
                  </button>
                </div>
              )}

              <div className="gp-sliders">
                {activeControls.map((c) => {
                  const v = result.effective[c.id] ?? doc.params[c.id] ?? 0;
                  return (
                    <Slider
                      key={c.id}
                      id={`gp-${c.id}`}
                      label={c.label}
                      hint={c.hint}
                      value={c.positiveOnly ? Math.max(0, v) : v}
                      bipolar={!c.positiveOnly}
                      softLimit={c.softLimit}
                      descriptor={c.positiveOnly ? describeStrength(Math.max(0, v)) : describeValue(c, v)}
                      detail={c.positiveOnly ? (v >= 0.02 ? `${Math.round(v * 100)}%` : '') : formatAmount(c, v)}
                      onChange={(nv, phase) => applyParam(c.id, nv, phase)}
                    />
                  );
                })}
              </div>

              <label className="gp-switch-row">
                <span>{th ? 'คงขีดจำกัดตามธรรมชาติ' : 'Keep natural limits'}</span>
                <input type="checkbox" checked={natural} onChange={(e) => setNatural(e.target.checked)} />
              </label>

              {procedures.matches.filter((m) => m.controls.some((c) => controlsById.get(c)?.feature === activeFeature)).length > 0 && (
                <div className="gp-section">
                  <span className="readout-card__kicker">{th ? 'หัตถการที่เกี่ยวข้อง' : 'Achievable with'}</span>
                  {procedures.matches
                    .filter((m) => m.controls.some((c) => controlsById.get(c)?.feature === activeFeature))
                    .slice(0, 3)
                    .map((m) => (
                      <button key={m.procedure.id} type="button" className="gp-row" onClick={() => setProcedureInfo(m)}>
                        <span>{th ? m.procedure.nameTh : m.procedure.nameEn}</span>
                        <small>{formatPrice(m.procedure)}</small>
                      </button>
                    ))}
                </div>
              )}
            </div>
          )}

          {dockTab === 'skin' && (
            <div className="gp-stack">
              <div className="gp-pop-row">
                <button type="button" className="gp-pill is-accent" onClick={autoRetouch}>
                  {th ? 'ปรับผิวอัตโนมัติ' : 'Auto retouch'}
                  {blemishCount != null ? ` (${blemishCount})` : ''}
                </button>
                <button type="button" className={`gp-pill${healMode ? ' is-on' : ''}`} onClick={() => { setHealMode((h) => !h); if (photo) setMode('photo'); }}>
                  {th ? 'แปรงแต้มลบจุด' : 'Healing brush'}
                </button>
                {doc.skin.heals.length > 0 && (
                  <button type="button" className="link-upload" onClick={() => commit({ ...doc, skin: { ...doc.skin, heals: [] } })}>
                    {th ? 'ล้างจุดแต้ม' : 'Clear heals'}
                  </button>
                )}
              </div>

              <div className="gp-sliders">
                {SKIN_SLIDERS.map((s) => (
                  <Slider
                    key={s.key}
                    id={`gp-skin-${s.key}`}
                    label={th ? s.th : s.en}
                    hint={th ? s.hintTh : s.hintEn}
                    value={doc.skin[s.key] ?? 0}
                    bipolar={false}
                    descriptor={describeStrength(doc.skin[s.key] ?? 0)}
                    detail={(doc.skin[s.key] ?? 0) >= 0.02 ? `${Math.round((doc.skin[s.key] ?? 0) * 100)}%` : ''}
                    onChange={(nv, phase) => applySkin(s.key, nv, phase)}
                  />
                ))}
              </div>
            </div>
          )}

          {dockTab === 'looks' && (
            <div className="gp-stack">
              <div className="gp-row-list">
                <button type="button" className={`gp-row${Object.values(doc.params).every((v) => Math.abs(v) <= 0.02) ? ' is-on' : ''}`} onClick={() => applyPreset(null)}>
                  <span>00 · {th ? 'ใบหน้าธรรมชาติของคุณ' : 'Natural you'}</span>
                  <small>{th ? 'ต้นฉบับ' : 'Original'}</small>
                </button>
                {editEngine.presets.map((p, idx) => (
                  <button key={p.id} type="button" className={`gp-row${presetActive(p.params, doc.params) ? ' is-on' : ''}`} onClick={() => applyPreset(p)}>
                    <span>{String(idx + 1).padStart(2, '0')} · {p.label}</span>
                    <small>{p.description}</small>
                  </button>
                ))}
              </div>

              <details className="gp-accordion">
                <summary>{th ? 'วางแผนตามหัตถการ (เปรียบเทียบ A/B)' : 'Plan by procedure (A/B compare)'}</summary>
                <div className="gp-pop-row is-wrap" style={{ marginTop: 8 }}>
                  {PLANNER.map((p) => (
                    <button key={p.id} type="button" className={`gp-pill${p.id === plannerProcId ? ' is-on' : ''}`} onClick={() => setPlannerProcId(p.id)}>
                      {th ? p.th : p.en}
                    </button>
                  ))}
                </div>
                <div className="gp-row-list" style={{ marginTop: 8 }}>
                  {activePlannerProc.techniques.map((t) => (
                    <div key={t.id} className="gp-tech-row">
                      <button
                        type="button"
                        className={`gp-pill${compareSel.some((x) => x.id === t.id) ? ' is-on' : ''}`}
                        onClick={() => setCompareSel((prev) => (prev.some((x) => x.id === t.id) ? prev.filter((x) => x.id !== t.id) : [...prev, t].slice(-2)))}
                      >
                        {compareSel.some((x) => x.id === t.id) ? (compareSel.findIndex((x) => x.id === t.id) === 0 ? 'A' : 'B') : (th ? 'เทียบ' : 'Cmp')}
                      </button>
                      <button type="button" className="gp-tech-btn" onClick={() => applyPreset({ id: t.id, label: th ? t.th : t.en, description: t.noteEn, params: t.params })}>
                        <strong>{th ? t.th : t.en}</strong>
                        <small>{th ? t.downtimeTh : t.downtimeEn} · {th ? t.lastsTh : t.lastsEn}</small>
                      </button>
                    </div>
                  ))}
                </div>
                {compareSel.length === 2 && (
                  <button type="button" className="btn-quiet-pill is-compact" style={{ marginTop: 8 }} onClick={() => { setTechCompare({ a: compareSel[0], b: compareSel[1] }); setSplit(true); }}>
                    {th ? 'เปรียบเทียบ A และ B' : 'Compare A vs B'}
                  </button>
                )}
              </details>

              <div className="gp-section">
                <div className="gp-inline-head">
                  <span className="readout-card__kicker">{th ? 'ลุคที่บันทึกไว้' : 'Saved looks'}</span>
                  <button type="button" className="gp-pill is-accent" disabled={pristine} onClick={() => void saveLook()}>
                    {th ? 'บันทึกลุคนี้' : 'Save this look'}
                  </button>
                </div>
                {savedLooks.length === 0 ? (
                  <p className="gp-note">{th ? 'ยังไม่มีลุคที่บันทึก ลุคทั้งหมดเก็บไว้บนเครื่องนี้เท่านั้น' : 'No saved looks yet. Saved locally on this device.'}</p>
                ) : (
                  savedLooks.map((l) => (
                    <div key={l.id} className="gp-tech-row">
                      <button type="button" className="gp-tech-btn" onClick={() => applySavedLook(l)}>
                        <strong>{l.name}</strong>
                        <small>{Math.round(l.naturalness)}/100 natural</small>
                      </button>
                      <button type="button" className="bar-icon-btn" onClick={() => void looksStore.remove(l.id).then(() => looksStore.list().then(setSavedLooks))}>×</button>
                    </div>
                  ))
                )}
              </div>

              {procedures.matches.length > 0 && (
                <div className="gp-section">
                  <span className="readout-card__kicker">{th ? 'หัตถการที่เหมาะกับลุคนี้' : 'Matching procedures'}</span>
                  {procedures.matches.slice(0, 4).map((m) => (
                    <button key={m.procedure.id} type="button" className="gp-row" onClick={() => setProcedureInfo(m)}>
                      <span>{th ? m.procedure.nameTh : m.procedure.nameEn}</span>
                      <small>{formatPrice(m.procedure)}</small>
                    </button>
                  ))}
                  {chomWindow ? (
                    <button type="button" className="btn-obsidian" style={{ width: '100%', minHeight: 42, marginTop: 10 }} onClick={() => void sendChom()}>
                      {th ? 'ส่งลุคนี้ให้ CHOM' : 'Send this look to CHOM'}
                    </button>
                  ) : (
                    <a className="btn-obsidian" style={{ width: '100%', minHeight: 42, marginTop: 10, textDecoration: 'none' }} href={chomPlanUrl(procedures.matches.map((m) => m.procedure.id))} target="_blank" rel="noopener">
                      {th ? 'วางแผนลุคนี้บน CHOM' : 'Plan this look on CHOM'}
                    </a>
                  )}
                </div>
              )}

              <details className="gp-accordion">
                <summary>{th ? 'คำถามที่ควรถามแพทย์ & ข้อจำกัด' : 'Consultation questions & limits'}</summary>
                <p className="gp-note"><strong>{th ? 'สิ่งที่จำลองไม่ได้' : "What this simulation can't show"}</strong></p>
                <ul className="gp-mini-list">{NOT_SIMULATED.map((n) => <li key={n.name}>{n.name}: {n.reason}</li>)}</ul>
                <p className="gp-note" style={{ marginTop: 8 }}><strong>{th ? 'คำถามสำหรับแพทย์' : 'Questions to ask'}</strong></p>
                <ul className="gp-mini-list">{CONSULT_QUESTIONS.map((q) => <li key={q.en}>{th ? q.th : q.en}</li>)}</ul>
              </details>
            </div>
          )}

          {dockTab === 'export' && (
            <div className="gp-stack">
              <button type="button" className="btn-obsidian" style={{ width: '100%', minHeight: 46 }} onClick={() => setLiveOn(true)}>
                {th ? 'ลองดูแบบเรียลไทม์ (Live Mirror)' : 'See it live (Live Mirror)'}
              </button>
              <button type="button" className="gp-row" disabled={busy} onClick={() => void shareImage()}>
                <span>{th ? 'บันทึกหรือแชร์ภาพ' : 'Save / Share image'}</span>
                <small>.PNG</small>
              </button>
              <button type="button" className="gp-row" disabled={busy} onClick={() => void exportSummary()}>
                <span>{th ? 'สรุปก่อนปรึกษาแพทย์' : 'Consultation summary'}</span>
                <small>.PNG</small>
              </button>
              <button type="button" className="gp-row" disabled={busy} onClick={() => void exportClinicalReport()}>
                <span>{th ? 'รายงาน 3 มิติ (หลายมุม + การวัด)' : '3D clinical report'}</span>
                <small>.PNG</small>
              </button>
              <button type="button" className="gp-row" onClick={handleExportGlb}>
                <span>{th ? 'ดาวน์โหลดโมเดล 3 มิติ (กันน้ำ)' : 'Download 3D (.GLB)'}</span>
                <small>.GLB</small>
              </button>
              <button type="button" className="gp-row" onClick={handleExportObj}>
                <span>{th ? 'ดาวน์โหลดโมเดล 3 มิติ (.OBJ)' : 'Download 3D (.OBJ)'}</span>
                <small>.OBJ</small>
              </button>
              <button type="button" className="gp-row" onClick={() => downloadText(faceMeshPly(result.positions, model.triangles), 'face-studio-mesh.ply', 'application/octet-stream')}>
                <span>{th ? 'ส่งออกโมเดลใบหน้า 3 มิติ' : 'Export 3D mesh'}</span>
                <small>.PLY</small>
              </button>
              <button type="button" className="gp-row" onClick={() => downloadText(faceMeasurementsJson({ ...model, positions: result.positions }, metricsAfter), 'face-studio-measurements.json', 'application/json')}>
                <span>{th ? 'ส่งออกค่าสัดส่วนและการวัด' : 'Export measurements'}</span>
                <small>.JSON</small>
              </button>
              <button type="button" className="gp-row" onClick={handleCompareScan}>
                <span>{scanBaseline ? (th ? 'เปรียบเทียบกับสแกนก่อนหน้า' : 'Compare previous scan') : (th ? 'บันทึกเป็นสแกนฐาน' : 'Save baseline scan')}</span>
                <small>ICP</small>
              </button>
              {scanCompare && (
                <div className="gp-note" style={{ fontVariantNumeric: 'tabular-nums' }}>
                  <span>{th ? 'ค่าคลาดเคลื่อนฐาน' : 'ICP RMS'}: {scanCompare.rmsMm.toFixed(2)} mm</span>
                  {' · '}
                  <span>{th ? 'สันจมูก' : 'Bridge'}: {scanCompare.bridgeDeltaMm >= 0 ? '+' : ''}{scanCompare.bridgeDeltaMm.toFixed(2)} mm</span>
                  {' · '}
                  <span>{th ? 'ปลายจมูก' : 'Tip'}: {scanCompare.tipDeltaMm >= 0 ? '+' : ''}{scanCompare.tipDeltaMm.toFixed(2)} mm</span>
                  {' · '}
                  <span>{th ? 'เฉลี่ย' : 'Mean Δ'}: {scanCompare.meanAbsMm.toFixed(2)} mm</span>
                </div>
              )}
              {exportNote && (
                <p className="gp-note" role="status" aria-live="polite">{exportNote}</p>
              )}
              <button type="button" className="link-upload" style={{ alignSelf: 'flex-start', marginTop: 6 }} onClick={onRetake}>
                {th ? 'ถ่ายสแกน 5 มุมใหม่อีกครั้ง' : 'Retake 5-angle scan'}
              </button>
            </div>
          )}
        </div>
      </aside>

      {/* Technique A/B comparison bar */}
      {techCompare && (
        <div className="gp-cmp-bar">
          <button type="button" className="gp-pill" onClick={() => { applyPreset({ id: techCompare.a.id, label: techCompare.a.en, description: techCompare.a.noteEn, params: techCompare.a.params }); setTechCompare(null); setSplit(false); }}>
            Use A · {th ? techCompare.a.th : techCompare.a.en}
          </button>
          <button type="button" className="gp-pill" onClick={() => { applyPreset({ id: techCompare.b.id, label: techCompare.b.en, description: techCompare.b.noteEn, params: techCompare.b.params }); setTechCompare(null); setSplit(false); }}>
            Use B · {th ? techCompare.b.th : techCompare.b.en}
          </button>
          <button type="button" className="bar-icon-btn" onClick={() => { setTechCompare(null); setSplit(false); }}>×</button>
        </div>
      )}

      {/* Procedure detail modal */}
      {procedureInfo && (
        <div className="consent-backdrop" role="dialog" aria-modal="true" onClick={() => setProcedureInfo(null)}>
          <div className="consent-modal" onClick={(e) => e.stopPropagation()}>
            <h2>{th ? procedureInfo.procedure.nameTh : procedureInfo.procedure.nameEn}</h2>
            <p>
              {formatPrice(procedureInfo.procedure)} ·{' '}
              {procedureInfo.procedure.downtimeDays === 0 ? (th ? 'ไม่ต้องพักฟื้น' : 'No downtime') : (th ? `พักฟื้น ~${procedureInfo.procedure.downtimeDays} วัน` : `~${procedureInfo.procedure.downtimeDays} days downtime`)}
            </p>
            <div className="consent-modal__actions">
              <button type="button" className="btn-obsidian" style={{ minHeight: 38, padding: '0 20px', fontSize: 13.5 }} onClick={() => setProcedureInfo(null)}>
                {th ? 'ปิด' : 'Done'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Live Mirror lazy-loaded */}
      {liveOn && (
        <Suspense fallback={null}>
          <LiveMirror
            base={model.positions}
            edited={result.positions}
            triangles={model.triangles}
            skin={{ smooth: doc.skin.smooth, evenTone: doc.skin.evenTone }}
            scan={{ uvs: model.uvs, texture: model.texture }}
            onClose={() => setLiveOn(false)}
            looks={editEngine.presets.map((p) => ({ id: p.id, label: p.label, active: presetActive(p.params, doc.params) }))}
            onPickLook={(id) => { const p = editEngine.presets.find((x) => x.id === id); if (p) applyPreset(p); }}
          />
        </Suspense>
      )}

      {/* Hidden Developer / Raw Data drawer */}
      {rawOpen && (
        <div className="drawer-backdrop" role="dialog" aria-modal="true" aria-label="Developer & raw data" onClick={() => setRawOpen(false)}>
          <aside className="raw-drawer" onClick={(e) => e.stopPropagation()}>
            <div className="raw-drawer__head">
              <h3>{th ? 'ข้อมูลทางเทคนิค' : 'Developer / Raw Data'}</h3>
              <button type="button" className="bar-icon-btn" onClick={() => setRawOpen(false)} aria-label="Close">×</button>
            </div>
            <div className="raw-drawer__list">
              <div className="raw-kv"><span>Engine</span><strong>{model.stats.engine === 'cgf-net-v10' ? 'CGF-Net v11.2' : 'Baseline (B0)'}</strong></div>
              <div className="raw-kv"><span>Source</span><strong>{model.source}</strong></div>
              <div className="raw-kv"><span>Views used</span><strong>{model.stats.viewsUsed}</strong></div>
              <div className="raw-kv"><span>Mean residual</span><strong>{model.stats.meanResidualCm.toFixed(4)} cm</strong></div>
              {cm && (
                <>
                  <div className="raw-kv"><span>baryRef</span><strong>{(cm.baryRatio ?? cm.alarIcdRatio).toFixed(4)}</strong></div>
                  <div className="raw-kv"><span>PN-Curved</span><strong>{cm.pnCurvedRatio.toFixed(4)}</strong></div>
                  <div className="raw-kv"><span>LTS clean views</span><strong>{cm.cleanViewsUsed} / 5</strong></div>
                  <div className="raw-kv"><span>alpha_null</span><strong>{cm.alphaNull.toFixed(3)}</strong></div>
                  <div className="raw-kv"><span>PI90 conformal</span><strong>±{cm.conformalQ90Mm.toFixed(2)} mm</strong></div>
                  <div className="raw-kv"><span>RGB distiller</span><strong>{cm.usedRgbDistiller ? 'Active' : 'Landmark-only'}</strong></div>
                  <div className="raw-kv"><span>Latency</span><strong>{cm.latencyMs.toFixed(1)} ms</strong></div>
                </>
              )}
            </div>
            <div className="raw-drawer__actions">
              <button type="button" className="btn-quiet-pill is-compact" onClick={() => onSwitchEngine(engineMode === 'baseline' ? 'cgf-net-v10' : 'baseline')}>
                {engineMode === 'baseline' ? 'Switch to CGF-Net v11.2' : 'Switch to Baseline (B0)'}
              </button>
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}
