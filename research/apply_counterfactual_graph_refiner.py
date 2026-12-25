"""Apply the exported graph refiner to candidate Face Studio meshes.

Input JSON format: either a list of 468x3 arrays or
``{"meshes": [[...], ...]}`` with coordinates in centimetres.  The adapter
returns the unguarded proposal, the topology-guarded mesh, and diagnostics.
No reference scan or training labels are required.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from train_counterfactual_graph_refiner import GraphRefiner, adjacency_from_triangles, topology_guard

ROOT=Path(__file__).resolve().parents[1]
CHECKPOINT=ROOT/'research-data/realdenseface-counterfactual-graph-refiner.pt'

def load_refiner(path=CHECKPOINT):
    payload=torch.load(path,map_location='cpu',weights_only=True); tri=np.asarray(payload['triangles'],dtype=np.int64).reshape(-1,3); model=GraphRefiner(adjacency_from_triangles(tri),hidden=int(payload['hidden'])); model.load_state_dict(payload['state_dict']); model.eval(); return model,tri,payload

def refine(meshes, checkpoint=CHECKPOINT):
    model,tri,payload=load_refiner(checkpoint); arr=np.asarray(meshes,dtype=np.float32)
    if arr.ndim==2: arr=arr[None]
    if arr.shape[1:]!=(468,3): raise ValueError(f'Expected (N,468,3), got {arr.shape}')
    with torch.no_grad(): delta=model(torch.from_numpy(arr)).numpy()
    outputs=[]
    for base,d in zip(arr,delta):
        proposal=base+d; guarded,scale,quality=topology_guard(base,proposal,tri); outputs.append({'input':base.tolist(),'proposal':proposal.tolist(),'guarded':guarded.tolist(),'topologyScale':scale,'topology':quality})
    return {'checkpoint':str(checkpoint),'coordinateUnit':payload.get('coordinate_unit','cm'),'outputs':outputs}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--input',required=True,type=Path); parser.add_argument('--output',required=True,type=Path); parser.add_argument('--checkpoint',type=Path,default=CHECKPOINT); args=parser.parse_args(); doc=json.loads(args.input.read_text()); meshes=doc.get('meshes',doc); args.output.write_text(json.dumps(refine(meshes,args.checkpoint))); print(args.output)

if __name__=='__main__': main()
