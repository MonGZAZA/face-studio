"""Verify that the exported checkpoint reproduces the primary validation run."""
import json
import numpy as np
from apply_counterfactual_graph_refiner import refine
from train_counterfactual_view_selector import DATA,TARGETS,TRAIN,VALID,TRAIN_LM,VALID_LM,build_rows,fit_model,select_and_score,mesh_ratio
from train_counterfactual_mesh_refiner import rmse_mm,ratio_ape

def main():
    td=json.loads(TARGETS.read_text()); trt={str(r['subject']):r for r in td['datasets']['train']['rows']}; vat={str(r['subject']):r for r in td['datasets']['validation']['rows']}; trdoc=json.loads(TRAIN.read_text()); vadoc=json.loads(VALID.read_text()); trlm={(int(r['subject']),int(r['view'])):r for r in json.loads(TRAIN_LM.read_text())['rows'] if r['detected']}; valm={(int(r['subject']),int(r['view'])):r for r in json.loads(VALID_LM.read_text())['rows'] if r['detected']}
    fx,fyr,_,_,_,_=build_rows(trdoc,trt,trlm); vx,vyr,_,vg,vids,_=build_rows(vadoc,vat,valm); selector=fit_model('extra_trees'); selector.fit(fx,fyr); selected=select_and_score(selector.predict(vx),vyr,vg,vids); meshes=[]; meta=[]
    # Reconstruct the same candidate ordering used by the loader.
    for subject in vadoc['datasets']['validation']['rows']:
        for c in subject['predictions']:
            if int(subject['subject']) in selected and c['id']==vids[selected[int(subject['subject'])]]: meshes.append(np.asarray(c['positionsCm']).reshape(468,3)); meta.append(int(subject['subject']))
    result=refine(np.asarray(meshes)); ratios=[]; geoms=[]
    for item,sid in zip(result['outputs'],meta):
        target=np.asarray(vat[str(sid)]['targetPositionsCm']).reshape(468,3); ref=float(next(r['referenceRatio'] for r in vadoc['datasets']['validation']['rows'] if int(r['subject'])==sid)); guarded=np.asarray(item['guarded']); ratios.append(ratio_ape(guarded,ref)); geoms.append(rmse_mm(guarded,target))
    report={'checkpoint':result['checkpoint'],'subjects':len(meta),'exportedRatioApePercent':float(np.mean(ratios)),'exportedGeometryRmseMm':float(np.mean(geoms)),'subjectsOrder':meta}; out=DATA/'realdenseface-counterfactual-graph-refiner-export-verification.json'; out.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2)); print(out)

if __name__=='__main__': main()
