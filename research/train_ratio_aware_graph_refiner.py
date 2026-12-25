"""Train a graph refiner with an explicit anatomical-ratio loss."""
from __future__ import annotations
import json
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from train_counterfactual_graph_refiner import GraphRefiner, load_mesh_rows, adjacency_from_triangles, predict, topology_guard, ratio_ape, rmse_mm, DEVICE
from train_counterfactual_view_selector import DATA, TARGETS, TRAIN, VALID, TRAIN_LM, VALID_LM, build_rows, fit_model, select_and_score, mesh_ratio, ANCHORS

def train_ratio_model(meshes,residuals,target_ratios,groups,adjacency,seed=20261218,epochs=35,weight=2.0):
    torch.manual_seed(seed); np.random.seed(seed); model=GraphRefiner(adjacency.to(DEVICE)).to(DEVICE); x=torch.from_numpy(meshes).to(DEVICE); y=torch.from_numpy(residuals).to(DEVICE); tr=torch.from_numpy(target_ratios.astype(np.float32)).to(DEVICE)
    counts={s:int(np.sum(groups==s)) for s in set(groups)}; w=torch.tensor([1/counts[s] for s in groups],dtype=torch.float32,device=DEVICE); opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=1e-4); loader=DataLoader(TensorDataset(x,y,tr,w),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        for bx,by,btr,bw in loader:
            delta=model(bx); pred=bx+delta; num=torch.linalg.vector_norm(pred[:,ANCHORS[0]]-pred[:,ANCHORS[1]],dim=1); den=torch.linalg.vector_norm(pred[:,ANCHORS[2]]-pred[:,ANCHORS[3]],dim=1); pr=num/torch.clamp(den,min=1e-5); ratio_loss=(torch.log(torch.clamp(pr,min=1e-5))-torch.log(torch.clamp(btr,min=1e-5)))**2; mse=((delta-by)**2).mean(dim=(1,2)); smooth=((model.propagate(delta)-delta)**2).mean(dim=(1,2)); loss=(bw*(mse+weight*ratio_loss+0.05*smooth)).sum()/bw.sum(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
    return model

def main():
    td=json.loads(TARGETS.read_text()); trt={str(r['subject']):r for r in td['datasets']['train']['rows']}; vat={str(r['subject']):r for r in td['datasets']['validation']['rows']}; trdoc=json.loads(TRAIN.read_text()); vadoc=json.loads(VALID.read_text()); trm,trres,trg,_=load_mesh_rows(trdoc,trt); vam,vares,vag,vaids=load_mesh_rows(vadoc,vat)
    tri=np.asarray(json.loads((DATA/'realdenseface-face-studio-meshes.json').read_text())['triangles'],dtype=np.int64).reshape(-1,3); adj=adjacency_from_triangles(tri)
    tr_ratio=np.asarray([mesh_ratio(np.asarray(trt[str(s)]['targetPositionsCm']).reshape(-1,3)) for s in trg]);
    model=train_ratio_model(trm,trres,tr_ratio,trg,adj)
    trlm={(int(r['subject']),int(r['view'])):r for r in json.loads(TRAIN_LM.read_text())['rows'] if r['detected']}; valm={(int(r['subject']),int(r['view'])):r for r in json.loads(VALID_LM.read_text())['rows'] if r['detected']}; trtargets=trt; vatargets=vat
    fx,fyr,_,fg,fids,_=build_rows(trdoc,trtargets,trlm); vx,vyr,_,vg,vids,_=build_rows(vadoc,vatargets,valm); selector=fit_model('extra_trees'); selector.fit(fx,fyr); selected=select_and_score(selector.predict(vx),vyr,vg,vids); predres=predict(model,vam)
    rows=[]; rr=[]; pr=[]; rg=[]; pg=[]
    for sid,idx in selected.items():
        base=vam[idx]; target=np.asarray(vat[str(sid)]['targetPositionsCm']).reshape(-1,3); ref=float(next(r['referenceRatio'] for r in vadoc['datasets']['validation']['rows'] if int(r['subject'])==sid)); refined,scale,q=topology_guard(base,base+predres[idx],tri); rr.append(ratio_ape(base,ref)); pr.append(ratio_ape(refined,ref)); rg.append(rmse_mm(base,target)); pg.append(rmse_mm(refined,target)); rows.append({'subject':int(sid),'candidate':vids[idx],'rawRatioApePercent':rr[-1],'refinedRatioApePercent':pr[-1],'rawGeometryRmseMm':rg[-1],'refinedGeometryRmseMm':pg[-1],'topologyScale':scale,'topology':q})
    out={'protocol':'Graph residual model with explicit log anatomical-ratio loss; train-fold-only targets; locked selector and topology guard','ratioLossWeight':2.0,'subjects':len(rows),'rows':rows,'rawRatioApePercent':float(np.mean(rr)),'refinedRatioApePercent':float(np.mean(pr)),'ratioGainPp':float(np.mean(rr)-np.mean(pr)),'rawGeometryRmseMm':float(np.mean(rg)),'refinedGeometryRmseMm':float(np.mean(pg)),'geometryGainMm':float(np.mean(rg)-np.mean(pg))}; path=DATA/'realdenseface-ratio-aware-graph-refiner-results.json'; path.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2)); print(path)

if __name__=='__main__': main()
