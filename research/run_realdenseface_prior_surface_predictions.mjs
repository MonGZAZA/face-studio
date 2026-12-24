/** Export paired depth-1/depth-4 five-view predictions for fixed-anchor surface scoring. */
import { createServer } from 'vite';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const data=resolve('research-data'), cohort=resolve(data,'realdenseface-av256-validation');
const out=resolve(data,'realdenseface-prior-surface-predictions.json');
const server=await createServer({configFile:resolve('vite.config.ts'),server:{middlewareMode:true},appType:'custom',logLevel:'error'});
try{
  const {fuseShape}=await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const {thaiProfilePrior}=await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const {CANONICAL_TRIANGLES}=await server.ssrLoadModule('/src/data/canonicalFace.ts');
  const sha=b=>createHash('sha256').update(b).digest('hex');
  const manifestBytes=await readFile(resolve(cohort,'input-manifest.json'));
  const manifest=JSON.parse(manifestBytes), replay=JSON.parse(await readFile(resolve(cohort,'face-studio-replay.json'),'utf8'));
  const references=JSON.parse(await readFile(resolve(cohort,'reference-ratios.json'),'utf8')).subjects;
  if(replay.manifestSha256!==sha(manifestBytes))throw new Error('RealDenseFace replay manifest hash mismatch');
  const rowsBySubject=new Map(manifest.rows.map(r=>[String(r.subject),r]));
  const rows=[];
  for(const row of replay.rows){
    const ref=references[String(row.subject)], manifestRow=rowsBySubject.get(String(row.subject));
    if(!ref||!manifestRow||row.landmarks?.length!==5||manifestRow.photos.length!==5)continue;
    const views=[];
    for(let i=0;i<5;i++){
      const bytes=await readFile(resolve(cohort,'captures',String(row.subject),`${i}.png`));
      if(sha(bytes)!==row.sha256[i])throw new Error(`Image hash mismatch ${row.subject}/${i}`);
      views.push({landmarks:Float32Array.from(row.landmarks[i]),width:bytes.readUInt32BE(16),height:bytes.readUInt32BE(20),weight:i===0?1.5:1});
    }
    const predict=depth=>Array.from(fuseShape(views,{perspective:false,priorShape:thaiProfilePrior(),priorDepth:depth}).positions);
    rows.push({subject:String(row.subject),sourceSubject:ref.source_subject,sourceFrame:ref.source_frame,
      referencePointsWorld:ref.reference_points_world,depth1Positions:predict(1),depth4Positions:predict(4),storedRatio:row.ratio,referenceRatio:ref.ratio});
  }
  const result={dataset:'RealDenseFace-Ava256 held-out validation',protocol:'five replayed views; photo-mode orthographic fusion; same detector landmarks and image pixels; depth 1 versus 4; no scan/reference data enters reconstruction. Surface alignment is performed separately using four scan-derived anchor points.',manifestSha256:sha(manifestBytes),subjects:rows.length,predictedTriangleCount:CANONICAL_TRIANGLES.length/3,triangles:Array.from(CANONICAL_TRIANGLES),rows};
  await writeFile(out,JSON.stringify(result)+'\n');
  process.stdout.write(JSON.stringify({output:out,subjects:rows.length,triangles:result.predictedTriangleCount},null,2)+'\n');
}finally{await server.close();}
