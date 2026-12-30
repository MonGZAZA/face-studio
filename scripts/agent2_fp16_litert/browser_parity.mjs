import {chromium} from 'playwright';
import {createHash} from 'node:crypto';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
const root=process.cwd();
const manifest=JSON.parse(readFileSync(resolve(root,'research-data/realdenseface-face-studio-landmarks.json'),'utf8'));
const rows=manifest.rows.filter(r=>r.detected).slice(0,10).map(r=>{const p=resolve(root,'research-data/realdenseface-av256-validation/captures',String(r.subject),`${r.view}.png`);const bytes=readFileSync(p);if(createHash('sha256').update(bytes).digest('hex')!==r.sha256)throw new Error(`image hash mismatch ${p}`);return {...r,image:bytes.toString('base64')}});
const files={fp32:resolve(root,'artifacts/agent2_fp16_litert/weights/glr_head_small_fp32.tflite'),fp16:resolve(root,'public/models/glr_head_small_fp16.tflite')};
const sha=p=>createHash('sha256').update(readFileSync(p)).digest('hex');
const browser=await chromium.launch({headless:true,args:['--enable-unsafe-webgpu','--use-angle=swiftshader','--enable-features=Vulkan','--disable-gpu-sandbox']});const summaries=[];
for(const backend of ['wasm','webgpu']){
 const page=await browser.newPage();if(backend==='wasm') await page.addInitScript(()=>{});
 await page.route('**/models/fp32-source.tflite',r=>r.fulfill({path:files.fp32,contentType:'application/octet-stream'}));
 await page.goto('http://127.0.0.1:5189/scripts/agent2_fp16_litert/browser_harness/index.html',{waitUntil:'domcontentloaded'});
 const summary=await page.evaluate(async({rows,sha32,sha16,backend})=>{
  const {GlrLiteRtBrowserDetector}=await import('/src/reconstruct/glrLiteRtBrowser.ts');
  const opts={wasmPath:'/litert/wasm/',preferredBackends:[backend],jspi:backend==='webgpu',wasmThreads:backend==='wasm',numThreads:4};
  const a=new GlrLiteRtBrowserDetector({...opts,modelUrl:'/models/fp32-source.tflite',modelSha256:sha32});
  const b=new GlrLiteRtBrowserDetector({...opts,modelUrl:'/models/glr_head_small_fp16.tflite',modelSha256:sha16});
  const timings={};let t=performance.now();await a.init();timings.fp32InitMs=performance.now()-t;t=performance.now();await b.init();timings.fp16InitMs=performance.now()-t;await a.warmup();await b.warmup();
  const per=[];let maxAxis=0,maxEuclid=0,minCorr=1;
  for(const row of rows){const bytes=Uint8Array.from(atob(row.image),c=>c.charCodeAt(0));const bitmap=await createImageBitmap(new Blob([bytes],{type:'image/png'}));const canvas=document.createElement('canvas');canvas.width=row.width;canvas.height=row.height;const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.drawImage(bitmap,0,0);bitmap.close();const rgba=ctx.getImageData(0,0,row.width,row.height).data;const points=[];for(const q of row.landmarks.slice(0,468)){points.push(q[0]*row.width,q[1]*row.height)}const x=await a.detectFromRgba(rgba,row.width,row.height,points),y=await b.detectFromRgba(rgba,row.width,row.height,points);let axis=0,eu=0;for(let i=0;i<x.xy.length;i+=2){const dx=y.xy[i]-x.xy[i],dy=y.xy[i+1]-x.xy[i+1];axis=Math.max(axis,Math.abs(dx),Math.abs(dy));eu=Math.max(eu,Math.hypot(dx,dy))}const m0=x.variances.reduce((s,v)=>s+v,0)/x.count,m1=y.variances.reduce((s,v)=>s+v,0)/y.count;let num=0,d0=0,d1=0;for(let i=0;i<x.count;i++){const u=x.variances[i]-m0,v=y.variances[i]-m1;num+=u*v;d0+=u*u;d1+=v*v}const corr=num/Math.sqrt(d0*d1);maxAxis=Math.max(maxAxis,axis);maxEuclid=Math.max(maxEuclid,eu);minCorr=Math.min(minCorr,corr);per.push({subject:row.subject,view:row.view,maxAxisPx:axis,maxEuclideanPx:eu,varianceCorrelation:corr});}
  a.dispose();b.dispose();return {backend,activeFp32:a.activeBackend,activeFp16:b.activeBackend,timings,images:per.length,maxAxisPx:maxAxis,maxEuclideanPx:maxEuclid,minVarianceCorrelation:minCorr,perImage:per};
 },{rows,sha32:sha(files.fp32),sha16:sha(files.fp16),backend});summaries.push(summary);await page.close();console.log(JSON.stringify(summary));
}
await browser.close();writeFileSync(resolve(root,'artifacts/agent2_fp16_litert/browser_parity.json'),JSON.stringify({startedUtc:new Date().toISOString(),softwareWebGpu:true,summaries},null,2)+'\\n');console.log('SUMMARY '+JSON.stringify(summaries));

