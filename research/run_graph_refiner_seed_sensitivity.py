"""Repeat the graph-refiner evaluation over fixed seeds."""
import json
import numpy as np
from train_counterfactual_graph_refiner import (DATA, TARGETS, TRAIN, VALID, TRAIN_LM, VALID_LM,
    load_mesh_rows, adjacency_from_triangles, train_model, predict, topology_guard, ratio_ape, rmse_mm)
from train_counterfactual_view_selector import build_rows, fit_model, select_and_score

def main():
    td=json.loads(TARGETS.read_text()); trt={str(r['subject']):r for r in td['datasets']['train']['rows']}; vat={str(r['subject']):r for r in td['datasets']['validation']['rows']}
    trdoc=json.loads(TRAIN.read_text()); vadoc=json.loads(VALID.read_text()); trm, trres, trg, _=load_mesh_rows(trdoc,trt); vam, vares, vag, vaids=load_mesh_rows(vadoc,vat)
    triangles=np.asarray(json.loads((DATA/'realdenseface-face-studio-meshes.json').read_text())['triangles'],dtype=np.int64).reshape(-1,3); adjacency=adjacency_from_triangles(triangles)
    trlm={(int(r['subject']),int(r['view'])):r for r in json.loads(TRAIN_LM.read_text())['rows'] if r['detected']}; valm={(int(r['subject']),int(r['view'])):r for r in json.loads(VALID_LM.read_text())['rows'] if r['detected']}
    fx,fyr,_,fg,fids,_=build_rows(trdoc,trt,trlm); vx,vyr,_,vg,vids,_=build_rows(vadoc,vat,valm); selmodel=fit_model('extra_trees'); selmodel.fit(fx,fyr); selected=select_and_score(selmodel.predict(vx),vyr,vg,vids)
    rows=[]
    for seed in (20261218,20261219,20261220):
        model=train_model(trm,trres,trg,adjacency,epochs=35,seed=seed); residuals=predict(model,vam); ra=[]; rr=[]; ga=[]; gr=[]
        for sid,idx in selected.items():
            base=vam[idx]; target=np.asarray(vat[str(sid)]['targetPositionsCm'],float).reshape(-1,3); ref=next(float(r['referenceRatio']) for r in vadoc['datasets']['validation']['rows'] if int(r['subject'])==sid); refined,_,_=topology_guard(base,base+residuals[idx],triangles)
            ra.append(ratio_ape(base,ref)); rr.append(ratio_ape(refined,ref)); ga.append(rmse_mm(base,target)); gr.append(rmse_mm(refined,target))
        rows.append({'seed':seed,'rawRatioApePercent':float(np.mean(ra)),'refinedRatioApePercent':float(np.mean(rr)),'ratioGainPp':float(np.mean(ra)-np.mean(rr)),'rawGeometryRmseMm':float(np.mean(ga)),'refinedGeometryRmseMm':float(np.mean(gr)),'geometryGainMm':float(np.mean(ga)-np.mean(gr))})
    out={'protocol':'Three fixed graph-network seeds; same locked view selector and topology guard','runs':rows,'meanRefinedRatioApePercent':float(np.mean([r['refinedRatioApePercent'] for r in rows])),'sdRefinedRatioApePercent':float(np.std([r['refinedRatioApePercent'] for r in rows],ddof=1))}; path=DATA/'realdenseface-counterfactual-graph-refiner-seed-sensitivity.json'; path.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2)); print(path)

if __name__=='__main__': main()
