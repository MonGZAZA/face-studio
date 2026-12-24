/** Build exact five-view Face Studio inputs for scan-supervised shape correction. */
import { createServer } from 'vite';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const data=resolve('research-data'), output=resolve(data,'realdenseface-shape-correction-inputs.json');
const server=await createServer({configFile:resolve('vite.config.ts'),server:{middlewareMode:true},appType:'custom',logLevel:'error'});
try{
  const {fuseShape}=await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const {thaiProfilePrior,THIN_PRIOR_DEPTH}=await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const digest=b=>createHash('sha256').update(b).digest('hex');
  const result={protocol:'Face Studio exact five-view fusion; photo mode, perspective disabled, Thai profile prior with current depth 1. Scan surfaces and anchors are excluded from fusion and used only to derive supervised targets / held-out metrics.',datasets:{}};
  for(const [name,folder,landmarksFile,refsFile] of [
    ['train','realdenseface-av256-train','realdenseface-train-face-studio-landmarks.json','realdenseface-av256-train/reference-ratios.json'],
    ['validation','realdenseface-av256-validation','realdenseface-face-studio-landmarks.json','realdenseface-av256-validation/reference-ratios.json']]){
    const runName=`${folder}-all`, inputsPath=resolve(data,'dense-benchmark/uvfacefusion',runName,'inputs.json');
    const inputsBytes=await readFile(inputsPath), inputs=JSON.parse(inputsBytes);
    const landmarkData=JSON.parse(await readFile(resolve(data,landmarksFile),'utf8'));
    if(landmarkData.inputManifestSha256!==digest(inputsBytes))throw new Error(`${name}: detector replay manifest mismatch`);
    const imageHashes=new Map(inputs.input_images.map(([s,v,h])=>[`${s}/${v}`,h]));
    const refs=JSON.parse(await readFile(resolve(data,refsFile),'utf8')).subjects;
    const groups=new Map();
    for(const row of landmarkData.rows){
      const expected=imageHashes.get(`${row.subject}/${row.view}`);
      if(!expected||expected!==row.sha256)throw new Error(`${name}/${row.subject}/${row.view}: detector image hash mismatch`);
      if(!row.detected||row.landmarks.length<468)continue;
      const views=groups.get(String(row.subject))??[]; views.push(row); groups.set(String(row.subject),views);
    }
    const rows=[];
    for(const [subject,views] of [...groups].sort((a,b)=>Number(a[0])-Number(b[0]))){
      views.sort((a,b)=>a.view-b.view);
      if(views.length!==5)continue;
      const ref=refs[subject]; if(!ref)throw new Error(`${name}/${subject}: no scan reference`);
      const observations=views.map((row,i)=>({landmarks:Float32Array.from(row.landmarks.flat()),width:row.width,height:row.height,weight:i===0?1.5:1}));
      const positions=fuseShape(observations,{perspective:false,priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH}).positions;
      rows.push({subject,sourceSubject:ref.source_subject,sourceFrame:ref.source_frame,referencePointsWorld:ref.reference_points_world,
        referenceRatio:ref.ratio,positionsCm:Array.from(positions),viewHashes:views.map(r=>r.sha256)});
    }
    result.datasets[name]={inputManifestSha256:digest(inputsBytes),availableSubjects:groups.size,completeSubjects:rows.length,rows};
  }
  await writeFile(output,JSON.stringify(result)+'\n');
  process.stdout.write(JSON.stringify({output,datasets:Object.fromEntries(Object.entries(result.datasets).map(([k,v])=>[k,{availableSubjects:v.availableSubjects,completeSubjects:v.completeSubjects}]))},null,2)+'\n');
}finally{await server.close();}
