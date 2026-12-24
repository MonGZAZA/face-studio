/** Subject-held-out prior-depth sweep for photo-mode multi-view reconstruction. */
import { createServer } from 'vite';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const data = resolve('research-data');
const outputPath = resolve(data, 'photo-prior-depth-ablation.json');
const server = await createServer({ configFile: resolve('vite.config.ts'), server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
try {
  const { fuseShape } = await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const { hornSimilarity, applySim } = await server.ssrLoadModule('/src/reconstruct/align.ts');
  const { thaiProfilePrior } = await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const digest = b => createHash('sha256').update(b).digest('hex');
  const N = 468, N3 = N * 3, R = 129, L = 358, ER = 133, EL = 362;
  const ratio = p => Math.hypot(p[R*3]-p[L*3],p[R*3+1]-p[L*3+1],p[R*3+2]-p[L*3+2]) /
    Math.hypot(p[ER*3]-p[EL*3],p[ER*3+1]-p[EL*3+1],p[ER*3+2]-p[EL*3+2]);
  const f32 = b => new Float32Array(b.buffer,b.byteOffset,b.byteLength/4);
  const config = [0, 0.1, 0.25, 0.35, 0.5, 0.75, 1, 1.5, 2, 4].flatMap(priorDepth =>
    ['thai', 'canonical'].map(prior => ({ priorDepth, prior })));
  const baselineBytes = await readFile(resolve(data,'ast-face-five-photo-ratio-baseline.json'));
  const replay = JSON.parse(await readFile(resolve(data,'ast-face-five-photo-ratio-replay.json'),'utf8'));
  const baseline = JSON.parse(baselineBytes);
  const dense = JSON.parse(await readFile(resolve(data,'dense-benchmark/uvfacefusion/all/inputs.json'),'utf8'));
  const frozen = new Map(dense.input_images.map(([s,v,h])=>[`${s}/${v}`,h]));
  if (replay.manifestSha256 !== dense.baseline_sha256) throw new Error('AST replay source manifest mismatch');
  const ast = [];
  const astTruthRaw=await readFile(resolve(data,'ast-face/registered.f32'));
  const astTruth=f32(astTruthRaw);
  for (const row of replay.rows) {
    if (row.landmarks?.length!==5 || row.landmarks.some(x=>x.length<N3)) continue;
    for (let v=0;v<5;v++) {
      const b=await readFile(resolve(data,'ratio-original-frames',String(row.subject),`${v}.png`));
      if(digest(b)!==frozen.get(`${row.subject}/${v}`) || digest(b)!==row.sha256[v]) throw new Error(`AST frame mismatch ${row.subject}/${v}`);
    }
    const views=row.landmarks.map((lm,i)=>({landmarks:Float32Array.from(lm),width:640,height:640,weight:i===0?1.5:1}));
    const truth=baseline.rows.find(x=>String(x.subject)===String(row.subject))?.reference?.ratio;
    if(truth==null) continue;
    ast.push({subject:Number(row.subject),views,truth,meshTruth:astTruth.subarray(Number(row.subject)*N3,(Number(row.subject)+1)*N3)});
  }
  const folds=[0,1,2,3,4];
  const candidates=[];
  for(const c of config){
    const pred=ast.map(x=>ratio(fuseShape(x.views,{perspective:false,priorShape:c.prior==='thai'?thaiProfilePrior():undefined,priorDepth:c.priorDepth}).positions));
    const errs=ast.map((x,i)=>Math.abs(pred[i]/x.truth-1)*100);
    const foldMape=folds.map(f=>ast.reduce((s,x,i)=>s+(x.subject%5===f?errs[i]:0),0)/ast.filter(x=>x.subject%5===f).length);
    candidates.push({...c,astMape:errs.reduce((a,b)=>a+b,0)/errs.length,astFoldMape:foldMape});
  }
  candidates.sort((a,b)=>a.astMape-b.astMape);
  const selected=candidates[0];
  const meshErrorMm=(prediction,truth)=>{
    const weights=new Float64Array(N).fill(1),sim=hornSimilarity(prediction,truth,weights);
    let sum=0; for(let i=0;i<N;i++){const p=applySim(sim,prediction,i);sum+=Math.hypot(p[0]-truth[i*3],p[1]-truth[i*3+1],p[2]-truth[i*3+2]);}
    return sum/N*10;
  };
  const geometryComparison=[];
  for(const subject of ast){
    const estimates={};
    for(const depth of [1,selected.prior==='thai'?selected.priorDepth:4]){
      const key=`thai-${depth}`;
      if(estimates[key]!==undefined)continue;
      const pred=fuseShape(subject.views,{perspective:false,priorShape:thaiProfilePrior(),priorDepth:depth}).positions;
      estimates[key]=meshErrorMm(pred,subject.meshTruth);
    }
    geometryComparison.push({subject:subject.subject,depth1Mm:estimates['thai-1'],selectedMm:estimates[`thai-${selected.prior==='thai'?selected.priorDepth:4}`]});
  }
  const geomDelta=geometryComparison.map(x=>x.selectedMm-x.depth1Mm);
  const geometrySummary={subjects:geometryComparison.length,depth1MeanVertexErrorMm:geometryComparison.reduce((s,x)=>s+x.depth1Mm,0)/geometryComparison.length,selectedMeanVertexErrorMm:geometryComparison.reduce((s,x)=>s+x.selectedMm,0)/geometryComparison.length,selectedMinusDepth1MeanMm:geomDelta.reduce((a,b)=>a+b,0)/geomDelta.length,pairedSubjectBootstrap95Mm:(()=>{let state=20261225;const rand=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296};const samples=[];for(let b=0;b<20000;b++){let s=0;for(let i=0;i<geomDelta.length;i++)s+=geomDelta[Math.floor(rand()*geomDelta.length)];samples.push(s/geomDelta.length)}samples.sort((a,b)=>a-b);return [samples[500],samples[19499]]})()};
  // Nested subject CV: choose the prior configuration using four AST subject folds,
  // then score it on the fifth. A fixed reconstruction has no fitted weights, but
  // its hyperparameter choice still must not see the held-out fold's labels.
  const astNested=[];
  for(const heldFold of folds){
    const trainScores=config.map(c=>{
      const es=ast.filter(x=>x.subject%5!==heldFold).map(x=>Math.abs(ratio(fuseShape(x.views,{perspective:false,priorShape:c.prior==='thai'?thaiProfilePrior():undefined,priorDepth:c.priorDepth}).positions)/x.truth-1)*100);
      return {...c,mape:es.reduce((a,b)=>a+b,0)/es.length};
    }).sort((a,b)=>a.mape-b.mape);
    const chosen=trainScores[0];
    const test=ast.filter(x=>x.subject%5===heldFold);
    const errors=test.map(x=>Math.abs(ratio(fuseShape(x.views,{perspective:false,priorShape:chosen.prior==='thai'?thaiProfilePrior():undefined,priorDepth:chosen.priorDepth}).positions)/x.truth-1)*100);
    astNested.push({heldFold,selected:{prior:chosen.prior,priorDepth:chosen.priorDepth},subjects:test.length,mape:errors.reduce((a,b)=>a+b,0)/errors.length});
  }
  const phoneResults={};
  for(const [dataset,manifestFile,replayFile,refsFile] of [
    ['pan-shot-final','pan-shot-final/input-manifest.json','pan-shot-final/face-studio-replay.json','pan-shot-final/ratio-results.json'],
    ['pan-shot-fresh','pan-shot-fresh/input-manifest.json','pan-shot-fresh/face-studio-replay.json','pan-shot-fresh/reference-results.json'],
    ['realdenseface-av256-validation','realdenseface-av256-validation/input-manifest.json','realdenseface-av256-validation/face-studio-replay.json','realdenseface-av256-validation/reference-ratios.json']]){
    const manifest=JSON.parse(await readFile(resolve(data,manifestFile),'utf8'));
    const rr=JSON.parse(await readFile(resolve(data,replayFile),'utf8'));
    const refs=JSON.parse(await readFile(resolve(data,refsFile),'utf8')).subjects;
    const manifestHash=digest(await readFile(resolve(data,manifestFile)));
    if(rr.manifestSha256!==manifestHash)throw new Error(`${dataset}: replay manifest mismatch`);
    const manifestRows=new Map(manifest.rows.map(x=>[String(x.subject),x]));
    const rows=[];
    for(const row of rr.rows){
      const ref=refs[String(row.subject)]?.reference??refs[String(row.subject)];
      if(!ref?.ratio||row.landmarks?.length!==5)continue;
      const mr=manifestRows.get(String(row.subject)); if(!mr||mr.photos.length!==5)throw new Error(`${dataset}/${row.subject}: missing views`);
      const views=[];
      for(let i=0;i<5;i++){
        const b=await readFile(resolve(data,dataset,'captures',String(row.subject),`${i}.png`));
        const manifestPhoto=mr.photos[i], manifestPhotoHash=typeof manifestPhoto==='string'?null:manifestPhoto.sha256;
        if(digest(b)!==row.sha256[i]||(manifestPhotoHash&&digest(b)!==manifestPhotoHash))throw new Error(`${dataset}/${row.subject}/${i} hash mismatch`);
        views.push({landmarks:Float32Array.from(row.landmarks[i]),width:b.readUInt32BE(16),height:b.readUInt32BE(20),weight:i===0?1.5:1});
      }
      const scores=config.map(c=>{
        const p=ratio(fuseShape(views,{perspective:false,priorShape:c.prior==='thai'?thaiProfilePrior():undefined,priorDepth:c.priorDepth}).positions);
        return {prior:c.prior,priorDepth:c.priorDepth,prediction:p,ape:Math.abs(p/ref.ratio-1)*100};
      });
      rows.push({subject:String(row.subject),reference:ref.ratio,referenceInterval:ref.ratio_interval,storedRatio:row.ratio,scores});
    }
    const summary=c=>{const es=rows.map(r=>r.scores.find(s=>s.prior===c.prior&&s.priorDepth===c.priorDepth).ape);return es.reduce((a,b)=>a+b,0)/es.length;};
    phoneResults[dataset]={subjects:rows.length,selectedAstConfigMape:summary(selected),baselineThaiDepth1Mape:summary({prior:'thai',priorDepth:1}),bestInCohortDiagnosticOnly:Math.min(...config.map(summary)),rows};
  }
  const output={protocol:'Photo-mode fuseShape with exact replayed landmarks, measured dimensions, reference-view weight 1.5, perspective disabled. AST nested CV selects prior configuration without held-fold labels; full AST fit-selection config is then frozen for Pan Shot transfer scoring. Mesh error is mean vertex distance after per-subject similarity alignment.',astSubjects:ast.length,astSourceManifestSha256:digest(baselineBytes),frozenImageCount:frozen.size,candidates,astNested,astNestedMape:astNested.reduce((a,b)=>a+b.mape,0)/astNested.length,selectedAstConfig:selected,geometrySummary,geometryComparison,phoneResults};
  await writeFile(outputPath,JSON.stringify(output,null,2)+'\n');
  process.stdout.write(JSON.stringify({astSubjects:ast.length,selectedAstConfig:selected,phoneResults:Object.fromEntries(Object.entries(phoneResults).map(([k,v])=>[k,{subjects:v.subjects,selectedAstConfigMape:v.selectedAstConfigMape,baselineThaiDepth1Mape:v.baselineThaiDepth1Mape,bestInCohortDiagnosticOnly:v.bestInCohortDiagnosticOnly}])),outputPath},null,2)+'\n');
} finally { await server.close(); }
