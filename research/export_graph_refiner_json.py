"""Export the trained graph refiner to a browser-readable sparse JSON model."""
import json
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'research-data'
checkpoint=DATA/'realdenseface-counterfactual-graph-refiner.pt'
payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
s=payload['state_dict']; adj=s['adjacency'].numpy()
rows=[]
for row in adj:
    nz=np.flatnonzero(np.abs(row)>1e-12); rows.append({'indices':nz.astype(int).tolist(),'weights':row[nz].astype(float).tolist()})
def arr(name): return s[name].numpy().astype(float).tolist()
out={'format':'face-studio-counterfactual-graph-refiner-v1','vertexCount':468,'hidden':int(payload['hidden']),'coordinateUnit':payload['coordinate_unit'],'adjacency':rows,'layers':{'in':{'weight':arr('in_proj.weight'),'bias':arr('in_proj.bias')},'mid':{'weight':arr('mid_proj.weight'),'bias':arr('mid_proj.bias')},'norm':{'weight':arr('norm.weight'),'bias':arr('norm.bias'),'eps':1e-5},'out':{'weight':arr('out_proj.weight'),'bias':arr('out_proj.bias')}}}
path=DATA/'realdenseface-counterfactual-graph-refiner.json'; path.write_text(json.dumps(out,separators=(',',':'))+'\n'); print(path, path.stat().st_size)
