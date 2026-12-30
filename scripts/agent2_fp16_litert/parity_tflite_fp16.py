"""Compare FP32 and FP16-storage TFLite models on ten hash-verified local RGB faces."""
from __future__ import annotations
from datetime import datetime,timezone
import argparse
import hashlib,json,os,time
from pathlib import Path
import numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter

ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/"research-data/realdenseface-face-studio-landmarks.json"
IMAGE_ROOT=ROOT/"research-data/realdenseface-av256-validation/captures"
FP32=ROOT/"artifacts/agent2_fp16_litert/weights/glr_head_small_fp32.tflite"
FP16=ROOT/"public/models/glr_head_small_fp16.tflite"
OUT=ROOT/"artifacts/agent2_fp16_litert/python_parity.json"

def crop(row):
    w,h=int(row["width"]),int(row["height"])
    pts=np.asarray(row["landmarks"],dtype=np.float64)[:468,:2]*[w,h]
    lo=pts.min(0);hi=pts.max(0);side=1.2*max(*(hi-lo))
    ox=(hi[0]+lo[0]-side)/2;oy=(hi[1]+lo[1]-side)/2;step=side/448.
    path=IMAGE_ROOT/str(row["subject"])/f"{row['view']}.png"
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=row["sha256"]:raise ValueError(f"input image hash mismatch: {path}")
    with Image.open(path) as image:
        if image.size!=(w,h):raise ValueError(f"manifest shape mismatch: {path}: {image.size} != {(w,h)}")
        image=image.convert("RGB")
        crop=image.transform((448,448),Image.Transform.AFFINE,(step,0.,ox,0.,step,oy),
                             resample=Image.Resampling.BILINEAR,fillcolor=(0,0,0))
        return np.asarray(crop,dtype=np.uint8)[None],step,path

def make_interpreter(path):
    it=Interpreter(model_path=str(path),num_threads=2)
    it.allocate_tensors()
    ins=it.get_input_details();outs=it.get_output_details()
    if len(ins)!=1 or tuple(ins[0]["shape"])!=(1,448,448,3) or ins[0]["dtype"]!=np.uint8:raise ValueError(f"unexpected input: {ins}")
    if sorted((tuple(o["shape"]) for o in outs))!=[(1,729,1),(1,729,2)]:raise ValueError(f"unexpected outputs: {outs}")
    return it,ins[0],outs

def output(it,inp,outs,image):
    it.set_tensor(inp["index"],image);it.invoke()
    values=[it.get_tensor(o["index"]).astype(np.float32) for o in outs]
    xy=next(v for v in values if v.shape==(1,729,2))[0]
    var=next(v for v in values if v.shape==(1,729,1))[0,:,0]
    return xy,var

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fp16',type=Path,default=FP16)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    fp16_path=args.fp16;out_path=args.output
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    started=datetime.now(timezone.utc).isoformat();timer=time.perf_counter()
    rows=[r for r in json.loads(MANIFEST.read_text(encoding="utf-8"))["rows"] if r.get("detected")][:10]
    if len(rows)!=10:raise ValueError(f"expected 10 detected image records; got {len(rows)}")
    t=time.perf_counter();a,ain,aout=make_interpreter(FP32);b,binp,bout=make_interpreter(fp16_path)
    load_seconds=time.perf_counter()-t
    if ain["dtype"]!=binp["dtype"] or tuple(ain["shape"])!=tuple(binp["shape"]):raise ValueError("interpreter input interface changed")
    per=[];all_xy=[];all_var=[];max_axis=0.;max_euclid=0.;cors=[]
    infer_start=time.perf_counter()
    for row in rows:
        image,step,path=crop(row)
        x0,v0=output(a,ain,aout,image);x1,v1=output(b,binp,bout,image)
        d=(x1-x0)*step
        ax=float(np.max(np.abs(d)));eu=float(np.max(np.linalg.norm(d,axis=-1)))
        corr=float(np.corrcoef(v0.reshape(-1),v1.reshape(-1))[0,1])
        max_axis=max(max_axis,ax);max_euclid=max(max_euclid,eu);cors.append(corr)
        per.append({"subject":int(row["subject"]),"view":int(row["view"]),"image":str(path.relative_to(ROOT)),"input_sha256":row["sha256"],"step_px_per_roi_px":step,"max_abs_axis_drift_px":ax,"max_euclidean_drift_px":eu,"variance_correlation":corr,"variance_min_fp32":float(v0.min()),"variance_min_fp16":float(v1.min())})
        all_xy.append((x0,x1));all_var.append((v0,v1))
    inference_seconds=time.perf_counter()-infer_start
    result={"start_utc":started,"end_utc":datetime.now(timezone.utc).isoformat(),"wall_seconds":time.perf_counter()-timer,"cpu_only":True,"fp32_sha256":hashlib.sha256(FP32.read_bytes()).hexdigest(),"fp16_sha256":hashlib.sha256(fp16_path.read_bytes()).hexdigest(),"images":10,"interpreter":"ai-edge-litert 2.5.0 / XNNPACK CPU","load_and_allocate_seconds_both_models":load_seconds,"paired_inference_seconds":inference_seconds,"paired_inference_ms_per_image":1000*inference_seconds/len(rows),"max_abs_axis_drift_px":max_axis,"max_euclidean_drift_px":max_euclid,"min_variance_correlation":min(cors),"mean_variance_correlation":float(np.mean(cors)),"requirements":{"max_landmark_drift_px_lt_0_02":max_euclid<.02,"variance_correlation_gt_0_9999":min(cors)>.9999},"per_image":per}
    out_path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="per_image"},indent=2))
if __name__=="__main__":main()
