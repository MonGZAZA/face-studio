/** Train/test a five-view jackknife-uncertainty conditioned 468-point corrector. */
import { createServer } from 'vite';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const data = resolve('research-data');
const targetData = JSON.parse(await readFile(resolve(data, 'realdenseface-shape-correction-targets.json'), 'utf8'));
const train = targetData.datasets.train.rows, validation = targetData.datasets.validation.rows;
const server = await createServer({ configFile: resolve('vite.config.ts'), server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
try {
  const { fuseShape } = await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const { thaiProfilePrior, THIN_PRIOR_DEPTH } = await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const { trainSingleImageCorrection, correctSingleImage } = await server.ssrLoadModule('/src/research/singleImageCorrection.ts');
  const { buildShapeModel } = await server.ssrLoadModule('/src/research/shapeModel.ts');
  const { solveLinear } = await server.ssrLoadModule('/src/reconstruct/math.ts');
  const { hornSimilarity, applySim } = await server.ssrLoadModule('/src/reconstruct/align.ts');
  const { CANONICAL_TRIANGLES } = await server.ssrLoadModule('/src/data/canonicalFace.ts');
  const { LM } = await server.ssrLoadModule('/src/core/landmarks.ts');
  const landmarkFiles = {
    train: JSON.parse(await readFile(resolve(data, 'realdenseface-train-face-studio-landmarks.json'), 'utf8')),
    validation: JSON.parse(await readFile(resolve(data, 'realdenseface-face-studio-landmarks.json'), 'utf8')),
  };
  const alignIds = [LM.eyeOuterRight, LM.eyeInnerRight, LM.eyeOuterLeft, LM.eyeInnerLeft,
    LM.subnasale, LM.mouthCornerRight, LM.mouthCornerLeft];
  const alignRigid = (source, target) => {
    const weights = new Float64Array(468); for (const i of alignIds) weights[i] = 1;
    const fit = hornSimilarity(source, target, weights);
    let sx = 0, sy = 0, sz = 0, tx = 0, ty = 0, tz = 0;
    for (const i of alignIds) { sx += source[i*3]; sy += source[i*3+1]; sz += source[i*3+2]; tx += target[i*3]; ty += target[i*3+1]; tz += target[i*3+2]; }
    sx /= alignIds.length; sy /= alignIds.length; sz /= alignIds.length; tx /= alignIds.length; ty /= alignIds.length; tz /= alignIds.length;
    const R = fit.R, t = [tx-(R[0]*sx+R[1]*sy+R[2]*sz), ty-(R[3]*sx+R[4]*sy+R[5]*sz), tz-(R[6]*sx+R[7]*sy+R[8]*sz)];
    const out = new Float64Array(1404), sim = { s: 1, R, t };
    for (let i = 0; i < 468; i++) out.set(applySim(sim, source, i), i*3);
    return out;
  };
  const getObservations = (dataset, row) => {
    const bySubject = new Map(dataset.rows.filter(x => Number(x.subject) === Number(row.subject)).map(x => [Number(x.view), x]));
    const obs = [];
    for (let view = 0; view < 5; view++) {
      const r = bySubject.get(view);
      if (!r?.detected || r.landmarks?.length !== 478) throw new Error(`${row.subject}: incomplete five-view landmark replay`);
      obs.push({ landmarks: Float32Array.from(r.landmarks.flat()), width: r.width, height: r.height, weight: view === 0 ? 1.5 : 1 });
    }
    return obs;
  };
  const extract = (rows, dataset) => rows.map(row => {
    const obs = getObservations(dataset, row);
    const replay = fuseShape(obs, { perspective: false, priorShape: thaiProfilePrior(), priorDepth: THIN_PRIOR_DEPTH }).positions;
    let maxDiff = 0; for (let j = 0; j < 1404; j++) maxDiff = Math.max(maxDiff, Math.abs(replay[j] - row.positionsCm[j]));
    if (maxDiff > 2e-5) throw new Error(`${row.subject}: five-view replay mismatch ${maxDiff}`);
    const leaveOneOut = [];
    for (let omitted = 0; omitted < 5; omitted++) {
      const reduced = obs.filter((_, i) => i !== omitted);
      const p = fuseShape(reduced, { perspective: false, priorShape: thaiProfilePrior(), priorDepth: THIN_PRIOR_DEPTH }).positions;
      leaveOneOut.push(alignRigid(p, row.positionsCm));
    }
    const uncertainty = new Float64Array(1404);
    for (let j = 0; j < 1404; j++) {
      let mean = 0; for (const p of leaveOneOut) mean += p[j] / leaveOneOut.length;
      let variance = 0; for (const p of leaveOneOut) variance += (p[j] - mean) ** 2 / leaveOneOut.length;
      uncertainty[j] = Math.sqrt(variance);
    }
    return { ...row, uncertainty: Array.from(uncertainty), leaveOneOutRmsCm: Math.sqrt(uncertainty.reduce((s,v)=>s+v*v,0)/uncertainty.length) };
  });
  const trainRows = extract(train, landmarkFiles.train), valRows = extract(validation, landmarkFiles.validation);
  const x = trainRows.map(r => Float64Array.from(r.positionsCm));
  const y = trainRows.map(r => Float64Array.from(r.targetPositionsCm));
  const uncertainty = trainRows.map(r => Float64Array.from(r.uncertainty));
  const magnitude = uncertainty.map(u => Float64Array.from({ length: 468 }, (_, i) => Math.hypot(u[i*3], u[i*3+1], u[i*3+2])));
  const project = (shape, points) => Float64Array.from(shape.comps, comp => {
    let score = 0; for (let j = 0; j < points.length; j++) score += comp[j] * (points[j] - shape.mean[j]); return score;
  });
  const trainModel = (indices, ridge, mode) => {
    const shape = buildShapeModel(indices.map(i => y[i]), 50), k = shape.comps.length;
    const cue = mode === 'xyz' ? uncertainty : magnitude;
    const raw = indices.map(i => Float64Array.from([...project(shape, x[i]), ...cue[i]]));
    const target = indices.map(i => project(shape, y[i]));
    const f = raw[0].length, mean = new Float64Array(f), sd = new Float64Array(f);
    for (const row of raw) for (let j = 0; j < f; j++) mean[j] += row[j] / raw.length;
    for (const row of raw) for (let j = 0; j < f; j++) sd[j] += (row[j]-mean[j])**2 / raw.length;
    for (let j = 0; j < f; j++) sd[j] = Math.sqrt(sd[j]);
    const z = raw.map(row => Float64Array.from(row, (v,j) => sd[j] > 1e-9 ? (v-mean[j])/sd[j] : 0));
    const ty = new Float64Array(k); for (const row of target) for (let j = 0; j < k; j++) ty[j] += row[j]/target.length;
    const gram = new Float64Array(z.length*z.length), rhs = Array.from({length:k},()=>new Float64Array(z.length));
    for (let a=0;a<z.length;a++) for (let b=0;b<z.length;b++) { let v=0;for(let j=0;j<f;j++)v+=z[a][j]*z[b][j];gram[a*z.length+b]=v; }
    for(let j=0;j<z.length;j++)gram[j*z.length+j]+=ridge;
    const dual = rhs.map((_,out)=>{
      const targetColumn=Float64Array.from(target,row=>row[out]-ty[out]);
      return solveLinear(gram,targetColumn,z.length) ?? new Float64Array(z.length);
    });
    return { shape, mean, sd, z, ty, dual, featureCount:f };
  };
  const predict = (model, points, cue) => {
    const k=model.shape.comps.length, raw=Float64Array.from([...project(model.shape,points),...cue]);
    const z=Float64Array.from(raw,(v,j)=>model.sd[j]>1e-9?(v-model.mean[j])/model.sd[j]:0);
    const coeff=Float64Array.from(model.ty);
    for(let o=0;o<k;o++)for(let i=0;i<model.z.length;i++){let dot=0;for(let j=0;j<z.length;j++)dot+=z[j]*model.z[i][j];coeff[o]+=dot*model.dual[o][i];}
    const out=Float64Array.from(model.shape.mean);
    for(let o=0;o<k;o++)for(let j=0;j<out.length;j++)out[j]+=coeff[o]*model.shape.comps[o][j];
    return out;
  };
  const vertexError = (p, truth) => { let sum=0;for(let i=0;i<468;i++)sum+=Math.hypot(p[i*3]-truth[i*3],p[i*3+1]-truth[i*3+1],p[i*3+2]-truth[i*3+2]);return sum/468*10; };
  const candidates=[];
  const baselineOof=[];
  const baselinePrediction = new Map();
  for(let fold=0;fold<5;fold++) {
    const fit=trainRows.map((_,i)=>i).filter(i=>Number(trainRows[i].subject)%5!==fold);
    const held=trainRows.map((_,i)=>i).filter(i=>Number(trainRows[i].subject)%5===fold);
    const base=trainSingleImageCorrection(fit.map(i=>x[i]),fit.map(i=>y[i]),50,1);
    for(const i of held)baselinePrediction.set(i,correctSingleImage(base,x[i]));
  }
  for(const mode of ['magnitude','xyz']) for(const ridge of [0.1,1,10,100]) {
    const errors=[];
    for(let fold=0;fold<5;fold++) {
      const fit=trainRows.map((_,i)=>i).filter(i=>Number(trainRows[i].subject)%5!==fold);
      const held=trainRows.map((_,i)=>i).filter(i=>Number(trainRows[i].subject)%5===fold);
      const model=trainModel(fit,ridge,mode);
      for(const i of held) {
        const cue=mode==='xyz'?uncertainty[i]:magnitude[i];
        errors.push(vertexError(predict(model,x[i],cue),y[i]));
      }
    }
    candidates.push({mode,ridge,meanVertexErrorMm:errors.reduce((a,b)=>a+b,0)/errors.length});
  }
  for(let i=0;i<trainRows.length;i++)baselineOof.push(vertexError(baselinePrediction.get(i),y[i]));
  candidates.sort((a,b)=>a.meanVertexErrorMm-b.meanVertexErrorMm);
  const selected=candidates[0], model=trainModel(trainRows.map((_,i)=>i),selected.ridge,selected.mode);
  const baseModel=trainSingleImageCorrection(x,y,50,1);
  const outputRows=valRows.map(row=>{
    const raw=Float64Array.from(row.positionsCm), truth=Float64Array.from(row.targetPositionsCm);
    const u=Float64Array.from(row.uncertainty);
    const cue=selected.mode==='xyz'?u:Float64Array.from({length:468},(_,i)=>Math.hypot(u[i*3],u[i*3+1],u[i*3+2]));
    const predicted=predict(model,raw,cue);
    const baseline=correctSingleImage(baseModel,raw);
    return {...row,correctedPositionsCm:Array.from(baseline),blendedPositionsCm:Array.from(predicted),uncertainty:undefined,
      baseShapeErrorMm:vertexError(baseline,truth),uncertaintyShapeErrorMm:vertexError(predicted,truth)};
  });
  const result={dataset:'RealDenseFace-Ava256 held-out validation',trainingSubjects:trainRows.length,validationSubjects:outputRows.length,
    method:`PCA/ridge shape corrector augmented with the ${selected.mode==='xyz'?'1404-D per-vertex XYZ':'468-D per-vertex magnitude'} jackknife standard deviation of five leave-one-view-out fusions; each leave-one-view-out mesh is rigidly aligned to the five-view mesh using seven semantic anchors. The augmented feature head predicts target shape PCA scores.`,
    selectionProtocol:'Five-fold subject-held-out CV over 232 training identities selects uncertainty representation (XYZ or magnitude) and ridge penalty from {0.1,1,10,100}; rank fixed at 50 to isolate the uncertainty feature ablation. Official 11-person validation split excluded from model selection.',
    selected,candidates,baseline:{rank:50,lambda:1},rows:outputRows};
  const out=resolve(data,'realdenseface-view-uncertainty-predictions.json'); await writeFile(out,JSON.stringify(result)+'\n');
  console.log(JSON.stringify({output:out,trainingSubjects:trainRows.length,validationSubjects:outputRows.length,selected,candidates,
    meanViewLooRmsCm:trainRows.reduce((s,r)=>s+r.leaveOneOutRmsCm,0)/trainRows.length,
    baselineOofErrorMm:baselineOof.reduce((a,b)=>a+b,0)/baselineOof.length,
    uncertaintyRangeCm:[Math.min(...trainRows.map(r=>r.leaveOneOutRmsCm)),Math.max(...trainRows.map(r=>r.leaveOneOutRmsCm))]},null,2));
} finally { await server.close(); }
