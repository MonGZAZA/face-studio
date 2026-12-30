"""Research-only symmetric per-axis INT16 storage with FP32 DEQUANTIZE outputs."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
import flatbuffers

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"generated_schema"))
from tflite.Model import Model, ModelT
from tflite.Tensor import TensorT
from tflite.Operator import OperatorT
from tflite.OperatorCode import OperatorCodeT
from tflite.Buffer import BufferT
from tflite.QuantizationParameters import QuantizationParametersT
from tflite.TensorType import TensorType
from tflite.BuiltinOperator import BuiltinOperator
import parity_tflite_fp16 as parity

ROOT=HERE.parents[1]
OUT=ROOT/"artifacts/agent2_fp16_litert/glr_head_small_int16_per_axis.tflite"
REPORT=ROOT/"artifacts/agent2_fp16_litert/int16_per_axis_experiment.json"

def main():
    raw=parity.FP32.read_bytes()
    model=ModelT.InitFromObj(Model.GetRootAsModel(raw,0))
    selected=parity_candidates(model)
    deq_code=next((i for i,o in enumerate(model.operatorCodes) if o.builtinCode==BuiltinOperator.DEQUANTIZE or o.deprecatedBuiltinCode==BuiltinOperator.DEQUANTIZE),None)
    if deq_code is None:
        deq_code=len(model.operatorCodes)
        model.operatorCodes.append(OperatorCodeT(deprecatedBuiltinCode=BuiltinOperator.DEQUANTIZE,version=2,builtinCode=BuiltinOperator.DEQUANTIZE))
    records=[]
    for sg_i,ti,bi in selected:
        sg=model.subgraphs[sg_i];t=sg.tensors[ti];source_data=model.buffers[bi].data
        buf=b"" if source_data is None else np.asarray(source_data,dtype=np.uint8).tobytes()
        shape=[int(v) for v in t.shape] if t.shape is not None else []
        axis=int(np.argmax(shape)) if shape else 0
        x=np.frombuffer(buf,dtype="<f4").reshape(shape)
        by_channel=np.moveaxis(x,axis,0).reshape(shape[axis],-1)
        maxima=np.max(np.abs(by_channel),axis=1)
        scales=np.where(maxima>0,maxima/32767.0,1.0).astype(np.float32)
        q_by_channel=np.clip(np.rint(by_channel/scales[:,None]),-32768,32767).astype("<i2")
        q=np.moveaxis(q_by_channel.reshape(np.moveaxis(x,axis,0).shape),0,axis).copy()
        qbuf=len(model.buffers);model.buffers.append(BufferT(data=list(q.tobytes())))
        qt=TensorT(shape=shape,type=TensorType.INT16,buffer=qbuf,name=(t.name or b"")+b"_int16_weight",
                   quantization=QuantizationParametersT(min=(-maxima).astype(float).tolist(),max=maxima.astype(float).tolist(),
                                                        scale=scales.astype(float).tolist(),zeroPoint=[0]*len(scales),quantizedDimension=axis),
                   isVariable=False,shapeSignature=list(t.shapeSignature) if t.shapeSignature is not None else None,
                   hasRank=t.hasRank)
        qi=len(sg.tensors);sg.tensors.append(qt);t.buffer=0
        op=OperatorT();op.opcodeIndex=deq_code;op.inputs=[qi];op.outputs=[ti];op.builtinOptionsType=0;op.builtinOptions=None
        sg.operators.insert(0,op);model.buffers[bi].data=[]
        records.append({"subgraph":sg_i,"tensor":ti,"shape":shape,"axis":axis,"scale_count":len(scales),"bytes":len(buf)})
    b=flatbuffers.Builder(1024*1024);root=model.Pack(b);b.Finish(root,file_identifier=b"TFL3")
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_bytes(bytes(b.Output()))
    REPORT.write_text(json.dumps({"source_bytes":len(raw),"candidate_bytes":OUT.stat().st_size,"converted_tensors":len(records),"tensors":records},indent=2)+"\n")
    print(json.dumps({"source_bytes":len(raw),"candidate_bytes":OUT.stat().st_size,"converted_tensors":len(records),"output":str(OUT)}))

def parity_candidates(model):
    return __import__("repack_tflite_fp16").candidates(model)

if __name__=="__main__":main()
