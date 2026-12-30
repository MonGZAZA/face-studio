"""Research-only symmetric per-axis INT16 storage with FP32 DEQUANTIZE outputs."""
from __future__ import annotations
import argparse, json, sys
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
from tflite.BuiltinOptions import BuiltinOptions
from tflite.CastOptions import CastOptionsT
from tflite.MulOptions import MulOptionsT
import parity_tflite_fp16 as parity

ROOT=HERE.parents[1]
ART=ROOT/"artifacts/agent2_fp16_litert"

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--axis-policy",choices=("max-dimension","operator-output"),default="max-dimension")
    args=parser.parse_args()
    OUT=ART/f"glr_head_small_int16_{args.axis_policy.replace('-', '_')}.tflite"
    REPORT=ART/f"int16_axis_{args.axis_policy.replace('-', '_')}_experiment.json"
    raw=parity.FP32.read_bytes()
    model=ModelT.InitFromObj(Model.GetRootAsModel(raw,0))
    selected=parity_candidates(model)
    cast_code=opcode(model,BuiltinOperator.CAST)
    mul_code=opcode(model,BuiltinOperator.MUL)
    records=[]
    for sg_i,ti,bi in selected:
        sg=model.subgraphs[sg_i];t=sg.tensors[ti];source_data=model.buffers[bi].data
        buf=b"" if source_data is None else np.asarray(source_data,dtype=np.uint8).tobytes()
        shape=[int(v) for v in t.shape] if t.shape is not None else []
        consumers=[]
        for op in sg.operators:
            if op.inputs is None:continue
            for input_pos,input_index in enumerate(op.inputs):
                if int(input_index)==ti:
                    consumers.append((model.operatorCodes[op.opcodeIndex].builtinCode,input_pos))
        code,_=consumers[0] if consumers else (None,None)
        if args.axis_policy=="max-dimension":axis=int(np.argmax(shape)) if shape else 0
        elif len(shape)<=1:axis=0
        elif code==BuiltinOperator.DEPTHWISE_CONV_2D:axis=len(shape)-1
        elif code==BuiltinOperator.BATCH_MATMUL:axis=len(shape)-1
        else:axis=0
        x=np.frombuffer(buf,dtype="<f4").reshape(shape)
        by_channel=np.moveaxis(x,axis,0).reshape(shape[axis],-1)
        maxima=np.max(np.abs(by_channel),axis=1)
        scales=np.where(maxima>0,maxima/32767.0,1.0).astype(np.float32)
        q_by_channel=np.clip(np.rint(by_channel/scales[:,None]),-32768,32767).astype("<i2")
        q=np.moveaxis(q_by_channel.reshape(np.moveaxis(x,axis,0).shape),0,axis).copy()
        qbuf=len(model.buffers);model.buffers.append(BufferT(data=list(q.tobytes())))
        qt=TensorT(shape=shape,type=TensorType.INT16,buffer=qbuf,name=(t.name or b"")+b"_int16_weight",
                   quantization=None,
                   isVariable=False,shapeSignature=list(t.shapeSignature) if t.shapeSignature is not None else None,
                   hasRank=t.hasRank)
        qi=len(sg.tensors);sg.tensors.append(qt)
        cast_tensor=TensorT(shape=shape,type=TensorType.FLOAT32,buffer=0,name=(t.name or b"")+b"_int16_cast",
                            isVariable=False,shapeSignature=list(t.shapeSignature) if t.shapeSignature is not None else None,
                            hasRank=t.hasRank)
        cast_i=len(sg.tensors);sg.tensors.append(cast_tensor)
        scale_shape=[1]*len(shape);scale_shape[axis]=len(scales)
        scale_values=scales.astype("<f4").reshape(scale_shape).ravel()
        scale_buf=len(model.buffers);model.buffers.append(BufferT(data=list(scale_values.tobytes())))
        scale_i=len(sg.tensors)
        sg.tensors.append(TensorT(shape=scale_shape,type=TensorType.FLOAT32,buffer=scale_buf,
                                  name=(t.name or b"")+b"_int16_scales",isVariable=False,hasRank=True))
        t.buffer=0
        cast=OperatorT();cast.opcodeIndex=cast_code;cast.inputs=[qi];cast.outputs=[cast_i]
        cast.builtinOptionsType=BuiltinOptions.CastOptions;cast.builtinOptions=CastOptionsT(inDataType=TensorType.INT16,outDataType=TensorType.FLOAT32)
        mul=OperatorT();mul.opcodeIndex=mul_code;mul.inputs=[cast_i,scale_i];mul.outputs=[ti]
        mul.builtinOptionsType=BuiltinOptions.MulOptions;mul.builtinOptions=MulOptionsT(fusedActivationFunction=0)
        sg.operators[0:0]=[cast,mul]
        model.buffers[bi].data=[]
        records.append({"subgraph":sg_i,"tensor":ti,"shape":shape,"axis":axis,"scale_count":len(scales),"bytes":len(buf)})
    b=flatbuffers.Builder(1024*1024);root=model.Pack(b);b.Finish(root,file_identifier=b"TFL3")
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_bytes(bytes(b.Output()))
    REPORT.write_text(json.dumps({"axis_policy":args.axis_policy,"source_bytes":len(raw),"candidate_bytes":OUT.stat().st_size,"converted_tensors":len(records),"tensors":records},indent=2)+"\n")
    print(json.dumps({"axis_policy":args.axis_policy,"source_bytes":len(raw),"candidate_bytes":OUT.stat().st_size,"converted_tensors":len(records),"output":str(OUT)}))

def opcode(model,builtin):
    for i,op in enumerate(model.operatorCodes):
        if op.builtinCode==builtin or op.deprecatedBuiltinCode==builtin:return i
    i=len(model.operatorCodes)
    model.operatorCodes.append(OperatorCodeT(deprecatedBuiltinCode=builtin,version=1,builtinCode=builtin))
    return i

def parity_candidates(model):
    return __import__("repack_tflite_fp16").candidates(model)

if __name__=="__main__":main()
