import { chromium } from 'playwright';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
const root=process.cwd();
const files={fp32:resolve(root,'artifacts/agent2_fp16_litert/weights/glr_head_small_fp32.tflite'),fp16:resolve(root,'public/models/glr_head_small_fp16.tflite')};
const sha=p=>createHash('sha256').update(readFileSync(p)).digest('hex');
const browser=await chromium.launch({headless:true,args:['--enable-unsafe-webgpu','--use-angle=swiftshader','--enable-features=Vulkan','--disable-gpu-sandbox']});
const reports=[];
for(const model of ['fp32','fp16'])for(const target of [{backend:'wasm',threads:false,numThreads:1},{backend:'wasm',threads:true,numThreads:4},{backend:'webgpu',threads:false,numThreads:1}]){
 const page=await browser.newPage();
 if(model==='fp32')await page.route('**/models/fp32-source.tflite',r=>r.fulfill({path:files.fp32,contentType:'application/octet-stream'}));
 await page.goto('http://127.0.0.1:5189/scripts/agent2_fp16_litert/browser_harness/index.html',{waitUntil:'domcontentloaded'});
 const out=await page.evaluate(async ({model,backend,threads,numThreads,hash})=>{
  const {GlrLiteRtBrowserDetector,GLR_ROI_SIZE}=await import('/src/reconstruct/glrLiteRtBrowser.ts');
  const url=model==='fp32'?'/models/fp32-source.tflite':'/models/glr_head_small_fp16.tflite';
  const detector=new GlrLiteRtBrowserDetector({modelUrl:url,modelSha256:hash,wasmPath:'/litert/wasm/',preferredBackends:[backend],jspi:true,wasmThreads:threads,numThreads});
  const start=performance.now();let initMs=null,warmMs=null,error=null,samples=[];
  try{await detector.init();initMs=performance.now()-start;const crop=new Uint8Array(GLR_ROI_SIZE*GLR_ROI_SIZE*3);let t=performance.now();await detector.warmup();warmMs=performance.now()-t;for(let i=0;i<30;i++){t=performance.now();await detector.detectFromRgbCrop(crop,{originX:0,originY:0,side:448,step:1,roiSize:448,expansionFactor:.2});samples.push(performance.now()-t)}}catch(e){error=String(e)}
  const sorted=samples.slice().sort((a,b)=>a-b),p=q=>sorted[Math.min(sorted.length-1,Math.ceil(q*sorted.length)-1)]??null;
  const result={model,requestedBackend:backend,activeBackend:detector.activeBackend,wasmThreads:threads,numThreads,initMs,warmMs,p50Ms:p(.5),p95Ms:p(.95),runs:samples.length,error,crossOriginIsolated,sab:typeof SharedArrayBuffer!=='undefined'};detector.dispose();return result;
 },{model, ...target,hash:sha(files[model])});
 reports.push(out);await page.close();console.log(JSON.stringify(out));
}
await browser.close();
console.log('SUMMARY '+JSON.stringify(reports));




