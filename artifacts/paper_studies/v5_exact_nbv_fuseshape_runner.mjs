import { createServer } from 'vite';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
const data = JSON.parse(await readFile(process.argv[2], 'utf8'));
const server = await createServer({configFile:resolve('vite.config.ts'),server:{middlewareMode:true},appType:'custom',logLevel:'error'});
try {
  const {fuseShape}=await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const {thaiProfilePrior,THIN_PRIOR_DEPTH}=await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const out=new Float32Array(data.rows.length*6*468*3);
  for(let i=0;i<data.rows.length;i++){
    const views=data.rows[i].views.map(v=>({landmarks:Float32Array.from(v.landmarks.flat()),width:v.width,height:v.height,weight:v.weight,landmarkWeights:v.landmarkWeights??undefined}));
    const full=fuseShape(views,{perspective:false,priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH});
    out.set(full.positions,i*6*468*3);
    for(let drop=0;drop<5;drop++){
      const subset=views.filter((_,j)=>j!==drop);
      const loo=fuseShape(subset,{perspective:false,priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH});
      out.set(loo.positions,(i*6+1+drop)*468*3);
    }
    if((i+1)%50===0)process.stdout.write(`exact candidate replay ${i+1}/${data.rows.length}\n`);
  }
  await writeFile(process.argv[3],Buffer.from(out.buffer));
} finally {await server.close();}
