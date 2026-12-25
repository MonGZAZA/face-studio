"""Cross-fitted graph-aware candidate selection for the final refined mesh."""
from __future__ import annotations
import json
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from train_counterfactual_graph_refiner import load_mesh_rows, adjacency_from_triangles, train_model, predict, topology_guard, ratio_ape, rmse_mm
from train_counterfactual_view_selector import DATA, TARGETS, TRAIN, VALID, TRAIN_LM, VALID_LM, build_rows, mesh_ratio, select_and_score

def augmented(meshes, residuals, bases, triangles):
    rows=[]; refined=[]
    for mesh,res in zip(meshes,residuals):
        proposal=mesh+res; guard,scale,_=topology_guard(mesh,proposal,triangles); refined.append(guard)
        d=proposal-mesh
        rows.append(np.concatenate([mesh.ravel(), [float(np.linalg.norm(d)), float(np.mean(np.abs(d))), scale, mesh_ratio(mesh), mesh_ratio(guard)]]))
    return np.asarray(rows),np.asarray(refined)

def main():
    td=json.loads(TARGETS.read_text()); trt={str(r['subject']):r for r in td['datasets']['train']['rows']}; vat={str(r['subject']):r for r in td['datasets']['validation']['rows']}; trdoc=json.loads(TRAIN.read_text()); vadoc=json.loads(VALID.read_text())
    tr_mesh,tr_res,tr_groups,tr_ids=load_mesh_rows(trdoc,trt); va_mesh,va_res,va_groups,va_ids=load_mesh_rows(vadoc,vat)
    triangles=np.asarray(json.loads((DATA/'realdenseface-face-studio-meshes.json').read_text())['triangles'],dtype=np.int64).reshape(-1,3); adj=adjacency_from_triangles(triangles)
    # Cross-fit graph predictions for training labels.
    oof=np.zeros_like(tr_mesh,dtype=np.float32); gkf=GroupKFold(3)
    for fold,(fit,held) in enumerate(gkf.split(tr_mesh,tr_res,tr_groups)):
        model=train_model(tr_mesh[fit],tr_res[fit],tr_groups[fit],adj,epochs=20,seed=20261218+fold); oof[held]=predict(model,tr_mesh[held])
    train_features,train_refined=augmented(tr_mesh,oof,tr_mesh,triangles)
    train_labels=[]
    for i,sid in enumerate(tr_groups):
        target=np.asarray(trt[str(sid)]['targetPositionsCm'],float).reshape(-1,3); train_labels.append(ratio_ape(train_refined[i],float(next(r['referenceRatio'] for r in trdoc['datasets']['train']['rows'] if int(r['subject'])==sid))))
    train_labels=np.asarray(train_labels)
    # Fit full refiner for the held-out validation set.
    full=train_model(tr_mesh,tr_res,tr_groups,adj,epochs=35,seed=20261218); va_pred=predict(full,va_mesh); valid_features,valid_refined=augmented(va_mesh,va_pred,va_mesh,triangles)
    model=ExtraTreesRegressor(n_estimators=350,min_samples_leaf=8,max_features=.8,random_state=20261218,n_jobs=-1); model.fit(train_features,train_labels); selected=select_and_score(model.predict(valid_features),np.zeros(len(valid_features)),va_groups,va_ids)
    rows=[]; raw=[]; refined=[]; rawg=[]; refg=[]
    for sid,idx in selected.items():
        target=np.asarray(vat[str(sid)]['targetPositionsCm'],float).reshape(-1,3); ref=float(next(r['referenceRatio'] for r in vadoc['datasets']['validation']['rows'] if int(r['subject'])==sid)); raw.append(ratio_ape(va_mesh[idx],ref)); refined.append(ratio_ape(valid_refined[idx],ref)); rawg.append(rmse_mm(va_mesh[idx],target)); refg.append(rmse_mm(valid_refined[idx],target)); rows.append({'subject':int(sid),'candidate':va_ids[idx],'rawRatioApePercent':raw[-1],'refinedRatioApePercent':refined[-1],'rawGeometryRmseMm':rawg[-1],'refinedGeometryRmseMm':refg[-1]})
    out={'protocol':'Three-fold cross-fitted graph residual labels on train identities; ExtraTrees predicts post-refinement ratio utility; full graph refiner locked before validation','subjects':len(rows),'rows':rows,'rawRatioApePercent':float(np.mean(raw)),'refinedRatioApePercent':float(np.mean(refined)),'ratioGainPp':float(np.mean(raw)-np.mean(refined)),'rawGeometryRmseMm':float(np.mean(rawg)),'refinedGeometryRmseMm':float(np.mean(refg)),'geometryGainMm':float(np.mean(rawg)-np.mean(refg))}; path=DATA/'realdenseface-graph-aware-selector-results.json'; path.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2)); print(path)

if __name__=='__main__': main()
