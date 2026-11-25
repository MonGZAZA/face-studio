/**
 * CAS-style shape edit engine with naturalness guarantees.
 *
 *   positions = base + Smooth( sum_c e_c * B_c )
 *
 * where B_c are personalised displacement fields (basis.ts), e_c the effective control values and
 * Smooth a light, overlap-weighted Laplacian pass on the DISPLACEMENT field.
 *
 * NATURAL MODE limiter. It is built to be a CONTINUOUS, LOCAL and IDEMPOTENT function of the sliders:
 *   - continuous: a 0.01 slider step never makes the face "pop" or another feature jump;
 *   - local: once a feature is at its limit, dragging a DIFFERENT feature does not retract it, unless a
 *     proportion guard actually involves both features (e.g. nose width vs eye spacing);
 *   - idempotent: the result is a projection onto the natural set, so feeding the reported values back
 *     (apply(result.effective)) reproduces the same face. `effective` is reported in SLIDER units (the
 *     soft knee is inverted), so the UI can show it on the thumb and write it back safely.
 *
 * Pipeline (each stage only ever moves controls toward 0 and is continuous in its input):
 *   K  soft knee per control (gentle resistance near the slider end; C1 identity up to SOFT_KNEE)
 *   P  proportion caps: a proportion outside its hard band scales back, uniformly, only the controls
 *      that push it outward (continuous membership), to the largest scale that is inside the band
 *   F  per-feature budget: each feature's control energy is radially projected onto its own budget
 *      (closed form). Features never pay for each other here, which is what keeps edits local.
 *   P  again (F can unbalance a compensating pair)
 *   A  surface strain: if any triangle exceeds the natural strain margins (stricter than the hard
 *      validity limits, so natural can never look more squeezed than free mode), the controls that
 *      displace the strained triangles are scaled back to the largest scale with strain <= 1
 *   S  safety net: if the naturalness score is still below the floor or the mesh is invalid, a global
 *      radial scale (rarely active: only when nearly every feature is at its budget at once)
 *
 * Naturalness score = 100 * exp(-E), E = max_f E_f + LAMBDA * sum_{other f} E_f, with
 * E_f = control energy of feature f + its share of proportion-excess energy. Many small edits on
 * different features therefore cost far less than one feature pushed hard (they look less different).
 *
 * FREE MODE only backs off for hard mesh validity (unchanged behaviour).
 */
import type { ApplyResult, EditEngine, EditParams, FaceModel, FeatureId } from '../core/types';
import { CANONICAL_TRIANGLES, VERTEX_COUNT } from '../data/canonicalFace';
import { buildBasisFields, vertexNormals } from './basis';
import { CONTROL_SPECS, FEATURE_LABELS, FEATURE_ORDER, PRESETS } from './controls';
import { buildFrame, fieldToModel, symmetrise, toFrameCoords } from './frame';
import { clamp, softKnee, softKneeInverse } from './math';
import { PROPORTIONS, initProportions, measureAll, proportionExcess } from './proportions';
import { assignRegions, type ShapeFeature } from './regions';
import { countInvalid, initStrain, initValidity, strain } from './validity';

/** Naturalness floor enforced in natural mode. */
export const NATURAL_FLOOR = 55;
/** Soft knee used by natural mode: identity up to KNEE, asymptotic to CAP (so |e| < ~0.9 at |v| = 1). */
export const SOFT_KNEE = 0.65;
export const SOFT_CAP = 1.1;

// Naturalness energy (score = 100 * exp(-E)).
const W_CTRL = 0.22;        // per-control squared deviation (times its sensitivity)
const W_PROP = 0.25;        // squared normalised proportion excess
const W_PROP_OVER = 3;      // extra cost of excess beyond the hard band (free mode only)
const LAMBDA = 0.2;         // weight of the non-dominant features in the aggregate
/**
 * Per-feature energy budget in natural mode (control energy + attributed proportion energy).
 * Every single control at full slider fits (worst: eyes.size, 0.219 + 0.06), and all six features
 * at their budget aggregate to 0.29 * (1 + 5 * 0.2) = 0.58 (score 56), just above the floor, so the
 * global safety net practically never acts and features never pay for each other.
 */
const FEATURE_BUDGET = 0.29;
/** Quadratic extra cost of a feature pushed beyond its natural budget (free mode only reaches it). */
const W_OVER_BUDGET = 4;
/** Hard proportion excess allowed in natural mode (normalised by half the population band). */
const PROP_CAP = 1;
/** Contributions >= this fraction of the largest one make a control a full member of a scale-back. */
const MEMBER_FRACTION = 0.3;
/** Natural mode never moves any point of the face further than this (cm, average face; scales with IPD). */
const DISP_MAX_CM = 0.7;
const SMOOTH_LAMBDA = 0.5;
/** Displayed score: visible change may discount a feature's slider energy down to this fraction. */
const VIS_MIN_RATIO = 0.35;
const BISECT_STEPS = 14;
// Tight root tolerances keep the result reproducible to ~1e-7 (e.g. across scaled copies of a face).
const ROOT_TOL = 1e-7;
const ROOT_G = 1e-9;

export function createEditEngine(model: FaceModel): EditEngine {
  const n = VERTEX_COUNT;
  if (!model.positions || model.positions.length < n * 3) {
    throw new Error(`createEditEngine: expected ${n * 3} positions, got ${model.positions?.length ?? 0}`);
  }
  const tris = model.triangles && model.triangles.length ? model.triangles : CANONICAL_TRIANGLES;
  const base = new Float64Array(n * 3);
  for (let i = 0; i < n * 3; i++) base[i] = model.positions[i];

  // ---- Precompute: frame, symmetric mesh, basis, adjacency, regions, guards ---------------------
  const frame = buildFrame(base);
  const q = symmetrise(toFrameCoords(base, frame, n), n);
  const nrm = vertexNormals(q, tris, n);
  const fields = buildBasisFields({ q, nrm, s: frame.scale }, n);
  // Asymmetry correction: the displacement that takes the scanned face to its own mirror average
  // (in frame coordinates). Unlike the anatomical fields it is NOT left/right symmetric, and it is
  // zero for a perfectly symmetric face. Natural limits and mesh validity still apply.
  {
    const raw = toFrameCoords(base, frame, n);
    const sym = new Float64Array(n * 3);
    for (let k = 0; k < n * 3; k++) sym[k] = q[k] - raw[k];
    fields.set('face.symmetry', sym);
  }

  const specs = CONTROL_SPECS;
  const C = specs.length;
  const N3 = n * 3;
  const B = new Float64Array(C * N3);          // model-space fields, control-major
  const mag = new Float64Array(C * n);         // |B_c,i|
  for (let c = 0; c < C; c++) {
    const f = fields.get(specs[c].id);
    if (!f) throw new Error(`edit: missing basis for ${specs[c].id}`);
    fieldToModel(f, frame, B, c * N3, n);
    for (let i = 0; i < n; i++) {
      const o = c * N3 + 3 * i;
      mag[c * n + i] = Math.hypot(B[o], B[o + 1], B[o + 2]);
    }
  }
  const FN = FEATURE_ORDER.length;
  const featIdx = new Int32Array(specs.map((s) => FEATURE_ORDER.indexOf(s.feature as ShapeFeature)));

  // Vertex adjacency (CSR) for the displacement Laplacian.
  const nbrSets: Set<number>[] = Array.from({ length: n }, () => new Set<number>());
  for (let t = 0; t < tris.length; t += 3) {
    const a = tris[t], b = tris[t + 1], c = tris[t + 2];
    nbrSets[a].add(b); nbrSets[a].add(c);
    nbrSets[b].add(a); nbrSets[b].add(c);
    nbrSets[c].add(a); nbrSets[c].add(b);
  }
  const nbrStart = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) nbrStart[i + 1] = nbrStart[i] + nbrSets[i].size;
  const nbr = new Int32Array(nbrStart[n]);
  for (let i = 0; i < n; i++) nbr.set([...nbrSets[i]], nbrStart[i]);

  const regions = assignRegions(q, frame.scale, n);
  const validity = initValidity(base, tris, frame.ez, frame.scale);
  const strainRef = initStrain(base, validity);
  const T = validity.area0.length;
  const propState = initProportions(base, frame);
  const P = PROPORTIONS.length;
  const propFeature = new Int32Array(PROPORTIONS.map((p) => FEATURE_ORDER.indexOf(p.feature)));
  const sens = new Float64Array(specs.map((s) => s.sensitivity));

  // ---- Scratch buffers ---------------------------------------------------------------------------
  const D = new Float64Array(N3);
  const D2 = new Float64Array(N3);
  const absSum = new Float64Array(n);
  const absMax = new Float64Array(n);
  const pos = new Float64Array(N3);
  const measured = new Float64Array(P);
  const excess = new Float64Array(P);
  const triStrain = new Float64Array(T);
  const vertW = new Float64Array(n);
  const featE = new Float64Array(FN);
  /** Proportion part of featE (filled by featureEnergies). */
  const propE = new Float64Array(FN);

  /** pos = base + Smooth(sum e_c B_c). */
  function computePositions(e: Float64Array): void {
    D.fill(0);
    absSum.fill(0);
    absMax.fill(0);
    let active = 0;
    for (let c = 0; c < C; c++) {
      const v = e[c];
      if (v === 0) continue;
      active++;
      const off = c * N3, moff = c * n, av = Math.abs(v);
      for (let i = 0; i < n; i++) {
        const m = mag[moff + i];
        if (m === 0) continue;
        const o = off + 3 * i;
        D[3 * i] += v * B[o];
        D[3 * i + 1] += v * B[o + 1];
        D[3 * i + 2] += v * B[o + 2];
        const a = av * m;
        absSum[i] += a;
        if (a > absMax[i]) absMax[i] = a;
      }
    }
    if (active > 1) {
      // Overlap weight: share of the local displacement NOT explained by the dominant control.
      // Single-control areas (ov = 0) keep their designed shape exactly.
      D2.set(D);
      for (let i = 0; i < n; i++) {
        const S = absSum[i];
        if (S <= 1e-12) continue;
        const ov = 1 - absMax[i] / S;
        if (ov <= 1e-6) continue;
        const s0 = nbrStart[i], s1 = nbrStart[i + 1];
        if (s1 === s0) continue;
        let ax = 0, ay = 0, az = 0;
        for (let k = s0; k < s1; k++) {
          const j = nbr[k];
          ax += D[3 * j]; ay += D[3 * j + 1]; az += D[3 * j + 2];
        }
        const inv = 1 / (s1 - s0), w = SMOOTH_LAMBDA * ov;
        D2[3 * i] += w * (ax * inv - D[3 * i]);
        D2[3 * i + 1] += w * (ay * inv - D[3 * i + 1]);
        D2[3 * i + 2] += w * (az * inv - D[3 * i + 2]);
      }
      for (let k = 0; k < N3; k++) pos[k] = base[k] + D2[k];
    } else {
      for (let k = 0; k < N3; k++) pos[k] = base[k] + D[k];
    }
  }

  /** Proportion measures + excesses of the positions currently in `pos`. */
  function measureProportions(): void {
    measureAll(pos, frame, measured);
    proportionExcess(measured, propState, excess);
  }

  // Linear sensitivity of every proportion to every control at the base face (finite difference).
  // Only its SIGN pattern matters: it tells which controls push a violated proportion further out.
  const J = new Float64Array(P * C);
  {
    const m0 = measureAll(base, frame, new Float64Array(P));
    const e = new Float64Array(C);
    const h = 0.1;
    for (let c = 0; c < C; c++) {
      e.fill(0);
      e[c] = h;
      computePositions(e);
      measureAll(pos, frame, measured);
      for (let k = 0; k < P; k++) J[k * C + c] = Number.isFinite(measured[k] - m0[k]) ? (measured[k] - m0[k]) / h : 0;
    }
  }

  /** Signed outward direction of a violated proportion: +1 above its allowed zone, -1 below. */
  const outwardDir = (k: number) => (measured[k] > propState.allowHi[k] ? 1 : -1);

  /**
   * Per-feature energies E_f into `featE` from controls `e` and the excesses in `excess` (which must
   * belong to `e`). Proportion energy is attributed to the features of the controls pushing it outward.
   */
  function featureEnergies(e: Float64Array): void {
    featE.fill(0);
    propE.fill(0);
    for (let c = 0; c < C; c++) featE[featIdx[c]] += W_CTRL * sens[c] * e[c] * e[c];
    for (let k = 0; k < P; k++) {
      const x = excess[k];
      if (x <= 0) continue;
      // Beyond the hard band (only reachable in free mode) the cost rises steeply.
      const xc = Math.min(x, 10), over = Math.max(0, xc - PROP_CAP);
      const pen = W_PROP * xc * xc + W_PROP_OVER * over * over;
      const dir = outwardDir(k);
      let tot = 0;
      for (let c = 0; c < C; c++) { const p = dir * J[k * C + c] * e[c]; if (p > 0) tot += p; }
      if (tot <= 1e-12) { featE[propFeature[k]] += pen; propE[propFeature[k]] += pen; continue; }
      for (let c = 0; c < C; c++) {
        const p = dir * J[k * C + c] * e[c];
        if (p > 0) { featE[featIdx[c]] += pen * (p / tot); propE[featIdx[c]] += pen * (p / tot); }
      }
    }
  }

  /** Naturalness score of `e`; `pos`, `measured` and `excess` must already belong to `e`. */
  function scoreOf(e: Float64Array): number {
    featureEnergies(e);
    let sum = 0, mx = 0;
    for (let f = 0; f < FN; f++) {
      // Beyond the natural budget a feature's cost grows quadratically: one feature pushed far past
      // anything a natural edit allows (free mode) must read as clearly unnatural.
      const over = featE[f] - FEATURE_BUDGET;
      const ef = over > 0 ? featE[f] + (W_OVER_BUDGET * over * over) / FEATURE_BUDGET : featE[f];
      sum += ef;
      if (ef > mx) mx = ef;
    }
    return 100 * Math.exp(-(mx + LAMBDA * (sum - mx)));
  }

  // ---- Displayed naturalness: how different the face LOOKS ------------------------------------
  // The limiter above budgets slider energy. The score shown to the user also measures the visible
  // change: RMS surface displacement of each feature, normalised by the largest change any single
  // natural slider of that feature can make (calibrated below, so it adapts to every face). Where
  // the face changes less than the sliders suggest (opposing edits, near-invisible sliders) the
  // feature's energy is discounted accordingly.
  const featVerts: number[][] = Array.from({ length: FN }, () => []);
  for (let i = 0; i < n; i++) {
    const f = FEATURE_ORDER.indexOf(regions[i] as ShapeFeature);
    if (f >= 0) featVerts[f].push(i);
  }
  const visRef = new Float64Array(FN).fill(Infinity);
  const visE = new Float64Array(FN);

  /** Per-feature visual energy into visE from the current `pos`. */
  function visualEnergies(): void {
    for (let f = 0; f < FN; f++) {
      const vs = featVerts[f];
      if (!vs.length || !Number.isFinite(visRef[f])) { visE[f] = 0; continue; }
      let acc = 0;
      for (const i of vs) {
        const dx = pos[i * 3] - base[i * 3], dy = pos[i * 3 + 1] - base[i * 3 + 1], dz = pos[i * 3 + 2] - base[i * 3 + 2];
        acc += dx * dx + dy * dy + dz * dz;
      }
      const rms = Math.sqrt(acc / vs.length);
      visE[f] = FEATURE_BUDGET * (rms / visRef[f]) ** 2;
    }
  }

  /** Displayed score for `e`; `pos`, `measured` and `excess` must already belong to `e`. */
  function displayScoreOf(e: Float64Array, natural: boolean): number {
    if (!natural) return scoreOf(e); // limits off: keep the strict slider-energy score
    featureEnergies(e);
    visualEnergies();
    let sum = 0, mx = 0;
    for (let f = 0; f < FN; f++) {
      // Visible change can only FORGIVE slider energy (edits that cancel out or barely show), never
      // add to it, so the natural-mode floor the limiter guarantees still holds for this score.
      const ctrl = featE[f] - propE[f];
      const ratio = ctrl > 1e-9 ? Math.min(1, Math.max(VIS_MIN_RATIO, visE[f] / ctrl)) : 1;
      const raw = ctrl * ratio + propE[f];
      const over = raw - FEATURE_BUDGET;
      const ef = over > 0 ? raw + (W_OVER_BUDGET * over * over) / FEATURE_BUDGET : raw;
      sum += ef;
      if (ef > mx) mx = ef;
    }
    return 100 * Math.exp(-(mx + LAMBDA * (sum - mx)));
  }

  /**
   * Largest s in [0, 1] with g(s) <= 0, for g continuous and increasing in s, g(0) <= 0 < g(1).
   * Illinois (modified regula falsi) on the bracket; always returns the FEASIBLE end of the bracket.
   */
  function largestFeasible(g: (s: number) => number, g1: number): number {
    let a = 0, b = 1, ga = g(0), gb = g1;
    if (ga > 0) return 0;
    let side = 0;
    for (let it = 0; it < 40 && b - a > ROOT_TOL && ga < -ROOT_G; it++) {
      let s = b - gb * (b - a) / (gb - ga);
      if (!(s > a && s < b)) s = 0.5 * (a + b);
      const gs = g(s);
      if (gs <= 0) {
        a = s; ga = gs;
        if (side === -1) gb *= 0.5;
        side = -1;
      } else {
        b = s; gb = gs;
        if (side === 1) ga *= 0.5;
        side = 1;
      }
    }
    return a;
  }

  /** out = e scaled toward 0 by s on members (membership m in [0, 1]). */
  function scaleMembers(e: Float64Array, m: Float64Array, s: number, out: Float64Array): Float64Array {
    for (let c = 0; c < C; c++) out[c] = e[c] * (1 - (1 - s) * m[c]);
    return out;
  }

  /** Continuous membership from non-negative contributions (full member at >= MEMBER_FRACTION of the max). */
  function membership(contrib: Float64Array, m: Float64Array): boolean {
    let mx = 0;
    for (let c = 0; c < C; c++) if (contrib[c] > mx) mx = contrib[c];
    if (mx <= 1e-15) return false;
    for (let c = 0; c < C; c++) m[c] = contrib[c] > 0 ? Math.min(1, contrib[c] / (MEMBER_FRACTION * mx)) : 0;
    return true;
  }

  // Stage-local scratch.
  const contrib = new Float64Array(C);
  const memb = new Float64Array(C);
  const trial = new Float64Array(C);
  const before = new Float64Array(C);

  /** Stage P: brings every violated proportion back to PROP_CAP. Mutates e. */
  function proportionStage(e: Float64Array): void {
    computePositions(e);
    measureProportions();
    for (let k = 0; k < P; k++) {
      if (!(excess[k] > PROP_CAP)) continue;
      const dir = outwardDir(k);
      for (let c = 0; c < C; c++) { const p = dir * J[k * C + c] * e[c]; contrib[c] = p > 0 ? p : 0; }
      if (!membership(contrib, memb)) continue;
      const x1 = excess[k];
      const g = (s: number) => {
        computePositions(scaleMembers(e, memb, s, trial));
        measureProportions();
        return excess[k] - PROP_CAP;
      };
      const s = largestFeasible(g, x1 - PROP_CAP);
      scaleMembers(e, memb, s, trial);
      e.set(trial);
      computePositions(e);
      measureProportions();
    }
  }

  const ownMask = new Float64Array(C);
  /** True when, at the last budget check, proportion energy made up a large part of a feature's energy. */
  const propDriven = new Uint8Array(FN);

  /**
   * Stage F: each feature's energy (its controls + its share of proportion excess) is brought onto its
   * own budget by scaling ONLY that feature's controls, uniformly. Uniform scaling of the feature keeps
   * the dragged control monotone (a radial projection), and other features are untouched.
   */
  function budgetStage(e: Float64Array): void {
    propDriven.fill(0);
    const E0 = new Float64Array(FN);
    const ctrl = new Float64Array(FN);
    let dirty = true;
    for (let f = 0; f < FN; f++) {
      // Fresh energies for the CURRENT e (earlier features may just have been scaled; using stale
      // values here would make the stage jump when a feature crosses its budget).
      if (dirty) {
        computePositions(e);
        measureProportions();
        featureEnergies(e);
        E0.set(featE);
        ctrl.fill(0);
        for (let c = 0; c < C; c++) ctrl[featIdx[c]] += W_CTRL * sens[c] * e[c] * e[c];
        dirty = false;
      }
      if (!(E0[f] > FEATURE_BUDGET)) continue;
      dirty = true;
      if (E0[f] - ctrl[f] >= 0.3 * E0[f]) propDriven[f] = 1;
      for (let c = 0; c < C; c++) ownMask[c] = featIdx[c] === f ? 1 : 0;
      let s: number;
      if (E0[f] - ctrl[f] <= 1e-12) {
        s = Math.sqrt(FEATURE_BUDGET / ctrl[f]); // pure control energy: closed form
      } else {
        const g = (x: number) => {
          computePositions(scaleMembers(e, ownMask, x, trial));
          measureProportions();
          featureEnergies(trial);
          return featE[f] - FEATURE_BUDGET;
        };
        s = largestFeasible(g, E0[f] - FEATURE_BUDGET);
      }
      for (let c = 0; c < C; c++) if (featIdx[c] === f) e[c] *= s;
    }
  }

  /** Largest displacement of any vertex in `pos`, relative to DISP_MAX; per-vertex ratios into `out`. */
  const dispMax = DISP_MAX_CM * frame.scale;
  const vertDisp = new Float64Array(n);
  function displacementRatio(out?: Float64Array): number {
    let worst = 0;
    for (let i = 0; i < n; i++) {
      const r = Math.hypot(pos[3 * i] - base[3 * i], pos[3 * i + 1] - base[3 * i + 1], pos[3 * i + 2] - base[3 * i + 2]) / dispMax;
      if (out) out[i] = r;
      if (r > worst) worst = r;
    }
    return worst;
  }

  /**
   * Stage A: keeps every triangle inside the natural strain margins and every vertex within DISP_MAX
   * of the scan (overlapping fields of different features add up, e.g. lower face + chin length +
   * chin projection all move the chin). Mutates e.
   */
  function strainStage(e: Float64Array): void {
    computePositions(e);
    const s1 = Math.max(strain(pos, strainRef, triStrain), displacementRatio(vertDisp));
    if (s1 <= 1) return;
    // Weight strained triangles / displaced vertices smoothly (0 below 0.6 of the limit) and attribute
    // them to the controls that displace those vertices.
    vertW.fill(0);
    for (let t = 0; t < T; t++) {
      const w = triStrain[t] - 0.6;
      if (w <= 0) continue;
      const ww = w * w;
      vertW[tris[3 * t]] += ww; vertW[tris[3 * t + 1]] += ww; vertW[tris[3 * t + 2]] += ww;
    }
    for (let i = 0; i < n; i++) { const w = vertDisp[i] - 0.6; if (w > 0) vertW[i] += w * w; }
    for (let c = 0; c < C; c++) {
      const a = Math.abs(e[c]);
      let s = 0;
      if (a > 0) for (let i = 0; i < n; i++) if (vertW[i] > 0) s += vertW[i] * mag[c * n + i];
      contrib[c] = a * s;
    }
    if (!membership(contrib, memb)) return;
    const g = (s: number) => {
      computePositions(scaleMembers(e, memb, s, trial));
      return Math.max(strain(pos, strainRef), displacementRatio()) - 1;
    };
    const s = largestFeasible(g, s1 - 1);
    scaleMembers(e, memb, s, trial);
    e.set(trial);
  }

  /** Hard natural feasibility used by the safety net. Leaves pos/excess for e. */
  function naturalOk(e: Float64Array): boolean {
    computePositions(e);
    if (countInvalid(pos, validity, undefined, 1) > 0) return false;
    measureProportions();
    for (let k = 0; k < P; k++) if (excess[k] > PROP_CAP + 0.05) return false;
    return scoreOf(e) >= NATURAL_FLOOR;
  }

  /** Stage S: global radial scale if anything is still out of bounds (mu = 0 is the scan itself). */
  function safetyStage(e: Float64Array): void {
    if (naturalOk(e)) return;
    const work = new Float64Array(C);
    let a = 0, b = 1;
    for (let it = 0; it < BISECT_STEPS; it++) {
      const m = 0.5 * (a + b);
      for (let c = 0; c < C; c++) work[c] = e[c] * m;
      if (naturalOk(work)) a = m; else b = m;
    }
    for (let c = 0; c < C; c++) e[c] *= a;
  }

  // Per-control reduction bookkeeping for the notes (knee units).
  const RED_PROP = 0, RED_BUDGET = 1, RED_MESH = 2, RED_SAFETY = 3;
  const reduction = new Float64Array(C * 4);
  function track(e: Float64Array, stage: number): void {
    for (let c = 0; c < C; c++) {
      const d = Math.abs(before[c]) - Math.abs(e[c]);
      if (d > 0) reduction[c * 4 + stage] += d;
    }
    before.set(e);
  }

  function limitNatural(target: Float64Array): Float64Array {
    const e = new Float64Array(target);
    reduction.fill(0);
    before.set(e);
    proportionStage(e); track(e, RED_PROP);
    budgetStage(e); track(e, RED_BUDGET);
    proportionStage(e); track(e, RED_PROP);
    strainStage(e); track(e, RED_MESH);
    safetyStage(e); track(e, RED_SAFETY);
    return e;
  }

  /** Free mode: back off only for hard mesh validity (largest offenders near bad triangles first). */
  function limitFree(target: Float64Array): Float64Array {
    computePositions(target);
    const bad = new Uint8Array(n);
    if (countInvalid(pos, validity, bad) === 0) return target;
    const disp = new Float64Array(C);
    for (let c = 0; c < C; c++) {
      const a = Math.abs(target[c]);
      if (a === 0) continue;
      let sum = 0;
      for (let i = 0; i < n; i++) if (bad[i]) sum += mag[c * n + i];
      disp[c] = a * sum;
    }
    let mx = 0;
    for (let c = 0; c < C; c++) mx = Math.max(mx, disp[c]);
    const share = new Float64Array(C);
    if (mx > 0) for (let c = 0; c < C; c++) share[c] = disp[c] / mx;
    const valid = (e: Float64Array) => { computePositions(e); return countInvalid(pos, validity, undefined, 1) === 0; };
    const path1 = (l: number) => target.map((v, c) => v * (1 - (1 - l) * share[c]));
    const e0 = path1(0);
    let a = 0, b = 1;
    if (valid(e0)) {
      for (let it = 0; it < BISECT_STEPS; it++) {
        const m = 0.5 * (a + b);
        if (valid(path1(m))) a = m; else b = m;
      }
      return path1(a);
    }
    for (let it = 0; it < BISECT_STEPS; it++) {
      const m = 0.5 * (a + b);
      if (valid(e0.map((v) => v * m))) a = m; else b = m;
    }
    return e0.map((v) => v * a);
  }

  const featureLabel = (f: FeatureId) => (f === 'skin' ? 'Skin' : FEATURE_LABELS[f]);

  function notesFor(target: Float64Array, e: Float64Array): string[] {
    // One note per feature that was noticeably held back; the most specific reason wins
    // (surface > proportions > overall budget).
    const reason = new Int8Array(FN).fill(-1); // 2 = mesh, 1 = proportions, 0 = overall
    for (let c = 0; c < C; c++) {
      if (Math.abs(target[c]) - Math.abs(e[c]) < 0.03) continue;
      const f = featIdx[c];
      const r = reduction[c * 4 + RED_MESH] >= 0.02 ? 2
        : reduction[c * 4 + RED_PROP] >= 0.02 || (propDriven[f] && reduction[c * 4 + RED_BUDGET] >= 0.02) ? 1 : 0;
      if (r > reason[f]) reason[f] = r;
    }
    const notes: string[] = [];
    for (let f = 0; f < FN; f++) {
      const r = reason[f];
      if (r < 0) continue;
      const label = featureLabel(FEATURE_ORDER[f]);
      notes.push(
        r === 2 ? `${label} softened to keep the surface smooth`
          : r === 1 ? `${label} limited to keep proportions natural`
            : `${label} eased back so the overall look stays natural`,
      );
    }
    return notes;
  }

  function apply(params: EditParams, opts?: { natural?: boolean }): ApplyResult {
    const natural = opts?.natural ?? true;
    const target = new Float64Array(C);
    for (let c = 0; c < C; c++) {
      const raw = params[specs[c].id];
      const v = typeof raw === 'number' && Number.isFinite(raw) ? clamp(raw, -1, 1) : 0;
      const vv = specs[c].positiveOnly ? Math.max(0, v) : v;
      // One-sided controls (symmetry, crease, dimples) are not kneed: 100% means fully applied.
      target[c] = natural && !specs[c].positiveOnly ? softKnee(vv, SOFT_KNEE, SOFT_CAP) : vv;
    }

    const e = natural ? limitNatural(target) : limitFree(target);
    computePositions(e);
    measureProportions();
    const score = displayScoreOf(e, natural);
    const notes = natural ? notesFor(target, e) : [];

    const effective: EditParams = {};
    for (let c = 0; c < C; c++) {
      // Natural mode reports SLIDER units (inverse knee) so apply(effective) reproduces this result.
      effective[specs[c].id] = natural && !specs[c].positiveOnly ? clamp(softKneeInverse(e[c], SOFT_KNEE, SOFT_CAP), -1, 1) : e[c];
    }
    const positions = new Float32Array(N3);
    for (let k = 0; k < N3; k++) positions[k] = pos[k];
    return { positions, effective, naturalness: Math.round(score * 10) / 10, notes };
  }

  // Calibrate visRef: largest RMS change of each feature from any single slider at either end
  // (natural mode), so "one feature pushed to its natural max" scores like the limiter's budget.
  {
    const t = new Float64Array(C);
    for (let c = 0; c < C; c++) {
      for (const v of [-1, 1]) {
        t.fill(0);
        t[c] = softKnee(v, SOFT_KNEE, SOFT_CAP);
        computePositions(limitNatural(t));
        const f = featIdx[c];
        let acc = 0;
        for (const i of featVerts[f]) {
          const dx = pos[i * 3] - base[i * 3], dy = pos[i * 3 + 1] - base[i * 3 + 1], dz = pos[i * 3 + 2] - base[i * 3 + 2];
          acc += dx * dx + dy * dy + dz * dz;
        }
        const rms = featVerts[f].length ? Math.sqrt(acc / featVerts[f].length) : 0;
        if (rms > 1e-6) visRef[f] = Number.isFinite(visRef[f]) ? Math.max(visRef[f], rms) : rms;
      }
    }
    computePositions(new Float64Array(C));
  }

  const features = FEATURE_ORDER.map((id) => ({
    id: id as FeatureId,
    label: FEATURE_LABELS[id],
    controlIds: specs.filter((s) => s.feature === id).map((s) => s.id),
  }));

  return {
    controls: specs.map(({ id, feature, label, hint, rangeLabel, softLimit, textureOnly, positiveOnly, advanced, group }) => ({
      id, feature, label, hint, rangeLabel, softLimit,
      ...(textureOnly ? { textureOnly } : {}), ...(positiveOnly ? { positiveOnly } : {}), ...(advanced ? { advanced } : {}), ...(group ? { group } : {}),
    })),
    features,
    presets: PRESETS.map((p) => ({ ...p, params: { ...p.params } })),
    apply,
    featureOfVertex: (i: number): FeatureId => (regions[i] ?? 'face') as ShapeFeature,
  };
}

/** Exposed for tests: index of a control id in the engine's catalogue. */
export const CONTROL_INDEX = new Map(CONTROL_SPECS.map((s, i) => [s.id, i]));
