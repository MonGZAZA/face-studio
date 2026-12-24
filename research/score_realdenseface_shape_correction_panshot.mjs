/** Frozen RealDenseFace-trained full-mesh correction transfer to Pan Shot phone cohorts. */
import { createServer } from 'vite';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const data=resolve('research-data'), summaryPath=resolve(data,process.argv[2]??'realdenseface-shape-correction-predictions.json');
const outputPath=resolve(data,process.argv[3]??'realdenseface-shape-correction-panshot-transfer.json');
const server=await createServer({configFile:resolve('vite.config.ts'),server:{middlewareMode:true},appType:'custom',logLevel:'error'});
try{
  const {fuseShape}=await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const {CANONICAL_TRIANGLES}=await server.ssrLoadModule('/src/data/canonicalFace.ts');
  const {thaiProfilePrior,THIN_PRIOR_DEPTH}=await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const {trainSingleImageCorrection,correctSingleImage}=await server.ssrLoadModule('/src/research/singleImageCorrection.ts');
  const digest=b=>createHash('sha256').update(b).digest('hex');
  const summary=JSON.parse(await readFile(summaryPath,'utf8'));
  const targets=JSON.parse(await readFile(resolve(data,'realdenseface-shape-correction-targets.json'),'utf8')).datasets.train.rows;
  const rank=summary.selected.rank,lambda=summary.selected.lambda,blend=summary.selected.blend;
  const model=summary.runtimeModel?{
    shape:{...summary.runtimeModel.shape,mean:Float64Array.from(summary.runtimeModel.shape.mean),
      comps:summary.runtimeModel.shape.comps.map(x=>Float64Array.from(x)),sigma:Float64Array.from(summary.runtimeModel.shape.sigma)},
    head:summary.runtimeModel.head.map(x=>Float64Array.from(x)),
  }:trainSingleImageCorrection(targets.map(r=>Float64Array.from(r.positionsCm)),targets.map(r=>Float64Array.from(r.targetPositionsCm)),rank,lambda);
  const datasets={};
  for(const [name,manifestFile,replayFile,refsFile] of [
    ['pan-shot-final','pan-shot-final/input-manifest.json','pan-shot-final/face-studio-replay.json','pan-shot-final/ratio-results.json'],
    ['pan-shot-fresh','pan-shot-fresh/input-manifest.json','pan-shot-fresh/face-studio-replay.json','pan-shot-fresh/reference-results.json']]){
    const manifestBytes=await readFile(resolve(data,manifestFile)),manifest=JSON.parse(manifestBytes);
    const replay=JSON.parse(await readFile(resolve(data,replayFile),'utf8'));
    const refs=JSON.parse(await readFile(resolve(data,refsFile),'utf8')).subjects;
    if(replay.manifestSha256!==digest(manifestBytes))throw new Error(`${name}: replay/manifest mismatch`);
    const manifestRows=new Map(manifest.rows.map(r=>[String(r.subject),r])),rows=[];
    for(const row of replay.rows){
      const ref=refs[String(row.subject)]?.reference??refs[String(row.subject)];
      if(!ref?.ratio||row.landmarks?.length!==5)continue;
      const mr=manifestRows.get(String(row.subject));if(!mr||mr.photos.length!==5)throw new Error(`${name}/${row.subject}: missing five photos`);
      const observations=[];
      for(let i=0;i<5;i++){
        const bytes=await readFile(resolve(data,name,'captures',String(row.subject),`${i}.png`));
        const actual=digest(bytes),expected=typeof mr.photos[i]==='string'?null:mr.photos[i].sha256;
        if(actual!==row.sha256[i]||(expected&&actual!==expected))throw new Error(`${name}/${row.subject}/${i}: image hash mismatch`);
        observations.push({landmarks:Float32Array.from(row.landmarks[i]),width:bytes.readUInt32BE(16),height:bytes.readUInt32BE(20),weight:i===0?1.5:1});
      }
      const raw=fuseShape(observations,{perspective:false,priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH}).positions;
      const corrected=correctSingleImage(model,raw);
      const mix=Float64Array.from(raw,(v,i)=>v+blend*(corrected[i]-v));
      const measure=p=>Math.hypot(p[129*3]-p[358*3],p[129*3+1]-p[358*3+1],p[129*3+2]-p[358*3+2]) /
        Math.hypot(p[133*3]-p[362*3],p[133*3+1]-p[362*3+1],p[133*3+2]-p[362*3+2]);
  const topologyGuard=(base,proposal)=>{
    const faces=CANONICAL_TRIANGLES;
    const bnormals=new Float64Array(faces.length);
    const baseAreas=new Float64Array(faces.length/3);
    const normalBase=new Array(faces.length/3);
    for(let t=0;t<faces.length;t+=3){
      const a=faces[t]*3,b=faces[t+1]*3,c=faces[t+2]*3;
      const ux=base[b]-base[a],uy=base[b+1]-base[a+1],uz=base[b+2]-base[a+2];
      const vx=base[c]-base[a],vy=base[c+1]-base[a+1],vz=base[c+2]-base[a+2];
      const n=[uy*vz-uz*vy,uz*vx-ux*vz,ux*vy-uy*vx];normalBase[t/3]=n;baseAreas[t/3]=Math.hypot(...n);
    }
    for(let step=200;step>=0;step--){
      const alpha=step/200,q=Float64Array.from(base,(v,i)=>v+alpha*(proposal[i]-v));
      let valid=true,min=Infinity,max=0;
      for(let t=0;t<faces.length;t+=3){
        const a=faces[t]*3,b=faces[t+1]*3,c=faces[t+2]*3;
        const ux=q[b]-q[a],uy=q[b+1]-q[a+1],uz=q[b+2]-q[a+2];
        const vx=q[c]-q[a],vy=q[c+1]-q[a+1],vz=q[c+2]-q[a+2];
        const nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx;
        const n=normalBase[t/3],dot=n[0]*nx+n[1]*ny+n[2]*nz,area=Math.hypot(nx,ny,nz)/Math.max(baseAreas[t/3],1e-12);
        if(dot<=0||area<.1||area>10){valid=false;break} min=Math.min(min,area);max=Math.max(max,area);
      }
      if(valid)return {alpha,positions:q,minimumAreaRatio:min,maximumAreaRatio:max};
    }
    throw new Error('Raw input mesh failed the topology guard');
  };
      const rawRatio=measure(raw),correctedRatio=measure(mix);
      const guarded=topologyGuard(raw,mix),guardedRatio=measure(guarded.positions);
      rows.push({subject:Number(row.subject),reference:ref.ratio,referenceInterval:ref.ratio_interval,rawRatio,correctedRatio,
        guardedRatio,topologyGuardAlpha:guarded.alpha,minimumAreaRatio:guarded.minimumAreaRatio,maximumAreaRatio:guarded.maximumAreaRatio,
        rawApePercent:Math.abs(rawRatio/ref.ratio-1)*100,correctedApePercent:Math.abs(correctedRatio/ref.ratio-1)*100,
        guardedApePercent:Math.abs(guardedRatio/ref.ratio-1)*100});
    }
    if(!rows.length)throw new Error(`${name}: no reference-matched rows`);
    const delta=rows.map(r=>r.correctedApePercent-r.rawApePercent);
    const guardedDelta=rows.map(r=>r.guardedApePercent-r.rawApePercent);
    let state=20261240;const rand=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296};
    const boot=Array.from({length:20000},()=>{let sum=0;for(let i=0;i<delta.length;i++)sum+=delta[Math.floor(rand()*delta.length)];return sum/delta.length}).sort((a,b)=>a-b);
    let guardState=20261250;const guardRand=()=>{guardState=(Math.imul(guardState,1664525)+1013904223)>>>0;return guardState/4294967296};
    const guardBoot=Array.from({length:20000},()=>{let sum=0;for(let i=0;i<guardedDelta.length;i++)sum+=guardedDelta[Math.floor(guardRand()*guardedDelta.length)];return sum/guardedDelta.length}).sort((a,b)=>a-b);
    const interval=[];let intervalState=20261241;const iRand=()=>{intervalState=(Math.imul(intervalState,1664525)+1013904223)>>>0;return intervalState/4294967296};
    for(let b=0;b<20000;b++){let sum=0;for(const row of rows){const [lo,hi]=row.referenceInterval;const truth=lo+iRand()*(hi-lo);sum+=(Math.abs(row.correctedRatio/truth-1)-Math.abs(row.rawRatio/truth-1))*100}interval.push(sum/rows.length)}
    interval.sort((a,b)=>a-b);
    datasets[name]={subjects:rows.length,rawMape:rows.reduce((s,r)=>s+r.rawApePercent,0)/rows.length,
      correctedMape:rows.reduce((s,r)=>s+r.correctedApePercent,0)/rows.length,
      correctedMinusRawMapePp:delta.reduce((a,b)=>a+b,0)/delta.length,pairedSubjectBootstrapCi95Pp:[boot[500],boot[19499]],
      topologyGuardedMape:rows.reduce((s,r)=>s+r.guardedApePercent,0)/rows.length,
      topologyGuardedMinusRawMapePp:guardedDelta.reduce((a,b)=>a+b,0)/guardedDelta.length,
      topologyGuardedBootstrapCi95Pp:[guardBoot[500],guardBoot[19499]],
      meanTopologyGuardAlpha:rows.reduce((s,r)=>s+r.topologyGuardAlpha,0)/rows.length,
      topologyGuardedSubjectsImproved:rows.filter(r=>r.guardedApePercent<r.rawApePercent).length,
      intervalSampledMeanDeltaPp:interval.reduce((a,b)=>a+b,0)/interval.length,
      intervalSampledCi95Pp:[interval[500],interval[19499]],subjectsImproved:rows.filter(r=>r.correctedApePercent<r.rawApePercent).length,rows};
  }
  const result={method:summary.runtimeModel?'Mixed-domain AST-Face + RealDenseFace scan-supervised PCA/ridge full-shape correction':'RealDenseFace scan-supervised PCA/ridge full-shape correction',trainingSubjects:summary.trainingSubjects??targets.length,
    rank,lambda,blend,selectionSource:'five-fold subject-held-out per-vertex error on RealDenseFace official train split only',
    transferProtocol:'same frozen model on disjoint Pan Shot final and fresh phone cohorts; no phone labels used for fitting, model selection, or topology-guard alpha selection',
    topologyGuardProtocol:'per capture, select the largest correction blend on a fixed 201-point grid that preserves every canonical triangle orientation and keeps triangle area ratio in [0.1,10]; uses only the raw and corrected meshes',datasets};
  await writeFile(outputPath,JSON.stringify(result,null,2)+'\n');
  process.stdout.write(JSON.stringify({output:outputPath,rank,lambda,blend,datasets:Object.fromEntries(Object.entries(datasets).map(([k,v])=>[k,{subjects:v.subjects,rawMape:v.rawMape,correctedMape:v.correctedMape,guardedMape:v.topologyGuardedMape,guardedDelta:v.topologyGuardedMinusRawMapePp,guardedCi:v.topologyGuardedBootstrapCi95Pp,meanAlpha:v.meanTopologyGuardAlpha,improved:v.topologyGuardedSubjectsImproved}]))},null,2)+'\n');
}finally{await server.close();}
