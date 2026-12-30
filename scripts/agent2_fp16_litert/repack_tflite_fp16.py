"""Repack large TFLite FP32 constants as FP16 with FP32 DEQUANTIZE outputs.

TensorFlow is not imported. The schema object API is generated from the pinned
TensorFlow Lite schema using FlatBuffers flatc; NumPy performs IEEE-754 binary16
conversion. Original operator tensors remain FLOAT32, so Conv/Depthwise/FC
operators and bias interfaces keep their original types.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import flatbuffers

SCRIPT_DIR=Path(__file__).resolve().parent
SCHEMA_DIR=SCRIPT_DIR/"generated_schema"
sys.path.insert(0,str(SCHEMA_DIR))
from tflite.Model import Model, ModelT
from tflite.Tensor import TensorT
from tflite.Operator import OperatorT
from tflite.OperatorCode import OperatorCodeT
from tflite.Buffer import BufferT
from tflite.TensorType import TensorType
from tflite.BuiltinOperator import BuiltinOperator

ROOT=SCRIPT_DIR.parents[1]
DEFAULT_IN=ROOT/"artifacts/agent2_fp16_litert/weights/glr_head_small_fp32.tflite"
DEFAULT_OUT=ROOT/"public/models/glr_head_small_fp16.tflite"
DEFAULT_REPORT=ROOT/"artifacts/agent2_fp16_litert/repack_manifest.json"
THRESHOLD=1024

def sha256(data:bytes)->str:return hashlib.sha256(data).hexdigest()

def unpack(path:Path)->tuple[bytes,ModelT]:
    raw=path.read_bytes()
    if len(raw)<8 or raw[4:8]!=b"TFL3":raise ValueError("Input is not a TFL3 FlatBuffer")
    root=Model.GetRootAsModel(raw,0)
    return raw,ModelT.InitFromObj(root)

def candidates(model:ModelT,preserve_tensors:set[int]|None=None)->list[tuple[int,int,int]]:
    preserve_tensors=preserve_tensors or set()
    items=[]
    buffer_uses=Counter(t.buffer for sg in model.subgraphs for t in sg.tensors)
    for sg_i,sg in enumerate(model.subgraphs):
        io=set(int(x) for x in (sg.inputs if sg.inputs is not None else []))|set(int(x) for x in (sg.outputs if sg.outputs is not None else []))
        for ti,t in enumerate(sg.tensors):
            if ti in io or ti in preserve_tensors or t.type!=TensorType.FLOAT32 or not t.buffer:continue
            data=model.buffers[t.buffer].data
            nbytes=0 if data is None else len(data)
            if nbytes<THRESHOLD:continue
            if buffer_uses[t.buffer]!=1:
                raise ValueError(f"Large constant tensor {sg_i}:{ti} has a shared buffer ({t.buffer})")
            shape=list(t.shape) if t.shape is not None else []
            expected=math.prod(shape)*4
            if nbytes!=expected:
                raise ValueError(f"Tensor {sg_i}:{ti} shape={shape} buffer={nbytes}, expected={expected} bytes")
            items.append((sg_i,ti,t.buffer))
    return items

def convert(input_path:Path,output_path:Path,manifest_path:Path,preserve_tensors:set[int]|None=None)->dict:
    start=datetime.now(timezone.utc).isoformat()
    src,model=unpack(input_path)
    input_bytes=len(src)
    selected=candidates(model,preserve_tensors)
    if not selected:raise ValueError("No eligible FP32 constant tensors found")
    old_buffer_ids={bi for _,_,bi in selected}
    dequant_code=None
    for i,op in enumerate(model.operatorCodes):
        if op.builtinCode==BuiltinOperator.DEQUANTIZE or op.deprecatedBuiltinCode==BuiltinOperator.DEQUANTIZE:
            dequant_code=i;break
    if dequant_code is None:
        dequant_code=len(model.operatorCodes)
        model.operatorCodes.append(OperatorCodeT(deprecatedBuiltinCode=BuiltinOperator.DEQUANTIZE,
                                                  version=2,builtinCode=BuiltinOperator.DEQUANTIZE))
    converted=[]
    for sg_i,ti,buffer_i in selected:
        sg=model.subgraphs[sg_i]
        tensor=sg.tensors[ti]
        raw_data=model.buffers[buffer_i].data
        raw_buffer=bytes(raw_data) if raw_data is not None else b""
        f32=np.frombuffer(raw_buffer,dtype="<f4")
        f16_bytes=f32.astype(np.float16).tobytes(order="C")
        if len(f16_bytes)*2!=len(raw_buffer):raise AssertionError("FP16 storage is not exactly half-sized")
        fp16_buffer_i=len(model.buffers)
        model.buffers.append(BufferT(data=list(f16_bytes)))
        fp16_tensor=TensorT(shape=list(tensor.shape) if tensor.shape is not None else [],type=TensorType.FLOAT16,buffer=fp16_buffer_i,
                            name=(tensor.name or b"")+b"_fp16_const",quantization=None,isVariable=False,
                            sparsity=None,shapeSignature=list(tensor.shapeSignature) if tensor.shapeSignature is not None else None,
                            hasRank=tensor.hasRank,variantTensors=tensor.variantTensors)
        fp16_tensor_i=len(sg.tensors)
        sg.tensors.append(fp16_tensor)
        # Clear the old unique buffer; the original index remains the FP32 DEQUANTIZE output.
        tensor.buffer=0
        dequant=OperatorT()
        dequant.opcodeIndex=dequant_code
        dequant.inputs=[fp16_tensor_i]
        dequant.outputs=[ti]
        dequant.builtinOptionsType=0
        dequant.builtinOptions=None
        sg.operators.insert(0,dequant)
        converted.append({"subgraph":sg_i,"tensor":ti,"fp16_tensor":fp16_tensor_i,
                          "old_buffer":buffer_i,"fp16_buffer":fp16_buffer_i,
                          "shape":([int(x) for x in tensor.shape] if tensor.shape is not None else []),"bytes_fp32":len(raw_buffer),
                          "bytes_fp16":len(f16_bytes),"name":str(tensor.name or b"")})
    for i in old_buffer_ids:
        model.buffers[i].data=[]
    builder=flatbuffers.Builder(1024*1024)
    root=model.Pack(builder)
    builder.Finish(root,file_identifier=b"TFL3")
    output=bytes(builder.Output())
    # Parse back through the generated schema and prove graph/type/edge invariants.
    checked=Model.GetRootAsModel(output,0)
    if checked.Version()!=3:raise ValueError(f"Unexpected schema version after serialization: {checked.Version()}")
    if checked.SubgraphsLength()!=len(model.subgraphs):raise AssertionError("Subgraph count changed")
    if checked.BuffersLength()!=len(model.buffers):raise AssertionError("Buffer count changed")
    deq_count=0
    for sg_i,sg in enumerate(model.subgraphs):
        parsed=checked.Subgraphs(sg_i)
        if parsed.OperatorsLength()!=len(sg.operators):raise AssertionError(f"operator count changed in subgraph {sg_i}")
        deq_count+=sum(1 for op in sg.operators if model.operatorCodes[op.opcodeIndex].builtinCode==BuiltinOperator.DEQUANTIZE)
    if deq_count!=len(converted):raise AssertionError(f"expected {len(converted)} DEQUANTIZE ops; got {deq_count}")
    output_path.parent.mkdir(parents=True,exist_ok=True)
    output_path.write_bytes(output)
    end=datetime.now(timezone.utc).isoformat()
    record={"start_utc":start,"end_utc":end,"input":str(input_path),"output":str(output_path),
            "input_bytes":input_bytes,"output_bytes":len(output),"raw_reduction_fraction":1-len(output)/input_bytes,
            "input_sha256":sha256(src),"output_sha256":sha256(output),"schema_version":checked.Version(),
            "subgraphs":checked.SubgraphsLength(),"selected_constants":len(converted),
            "converted_fp32_bytes":sum(r["bytes_fp32"] for r in converted),
            "converted_fp16_bytes":sum(r["bytes_fp16"] for r in converted),
            "dequantize_ops_inserted":deq_count,"operator_code_index":dequant_code,
            "runtime_compute_type":"FP32 (constant tensors stored FP16 and expanded by standard DEQUANTIZE)",
            "constants":converted}
    manifest_path.parent.mkdir(parents=True,exist_ok=True)
    manifest_path.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    return record

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",type=Path,default=DEFAULT_IN)
    ap.add_argument("--output",type=Path,default=DEFAULT_OUT)
    ap.add_argument("--manifest",type=Path,default=DEFAULT_REPORT)
    ap.add_argument("--preserve-tensor",type=int,action="append",default=[],help="keep this original FP32 tensor index; may be repeated")
    args=ap.parse_args()
    result=convert(args.input,args.output,args.manifest,set(args.preserve_tensor))
    print(json.dumps({k:v for k,v in result.items() if k!="constants"},indent=2))

if __name__=="__main__":main()
