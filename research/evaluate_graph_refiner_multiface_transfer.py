"""Evaluate the locked RealDenseFace graph refiner on independent Multiface."""
import json
from pathlib import Path
import numpy as np
from train_counterfactual_graph_refiner import load_mesh_rows, adjacency_from_triangles, train_model, predict, topology_guard
from train_counterfactual_view_selector import DATA, TARGETS, TRAIN, TRAIN_LM, build_rows, fit_model, feature_vector, mesh_ratio

DATASETS = ('multiface-expansion', 'multiface-holdout', 'multiface-fresh-v1', 'multiface-fresh-v2')

def main():
    target_doc=json.loads(TARGETS.read_text()); trt={str(r['subject']):r for r in target_doc['datasets']['train']['rows']}; trdoc=json.loads(TRAIN.read_text())
    trlm={(int(r['subject']),int(r['view'])):r for r in json.loads(TRAIN_LM.read_text())['rows'] if r['detected']}; tx,ty,tgroups,_=load_mesh_rows(trdoc,trt)
    tri=np.asarray(json.loads((DATA/'realdenseface-face-studio-meshes.json').read_text())['triangles'],dtype=np.int64).reshape(-1,3); model=train_model(tx,ty,tgroups,adjacency_from_triangles(tri),epochs=35,seed=20261218)
    # The graph model only needs meshes; the selector still uses the locked
    # target-free landmark/geometry features trained on RealDenseFace.
    fx,fyr,_,_,_,_=build_rows(trdoc,trt,trlm); selector=fit_model('extra_trees'); selector.fit(fx,fyr)
    reports={}
    for dataset in DATASETS:
        external=json.loads((DATA/dataset/'counterfactual-five.json').read_text()); lrows=json.loads((DATA/dataset/'eight-view-landmarks.json').read_text())['rows']; lm={(int(r['subject']),int(r['view'])):r for r in lrows}
        if dataset in {'multiface-fresh-v1','multiface-fresh-v2'}:
            refs={str(r['subject']):r for r in json.loads((DATA/dataset/'reference-ratios.json').read_text())['rows']}; getref=lambda sid:float(refs[sid]['reference']['ratio'])
        else:
            key='multiface_heldout_cameras' if dataset=='multiface-holdout' else 'multiface_expansion_cameras'; refs=json.loads((DATA/'cross-dataset-ratios.json').read_text())[key]; getref=lambda sid:float(refs[sid]['reference']['measurements'][2])
        rows=[]
        for subject in external['rows']:
            sid=str(subject['subject']); ref=getref(sid); meshes=[]; feats=[]; ids=[]
            for c in subject['predictions']:
                mesh=np.asarray(c['positionsCm'],float).reshape(-1,3); meshes.append(mesh); ids.append(c['id']); feats.append(feature_vector(mesh,c['views'],lm,int(sid),c.get('meanResidualCm')))
            selected=int(np.argmin(selector.predict(np.asarray(feats)))); base=next(i for i,c in enumerate(ids) if c=='baseline'); chosen=meshes[selected]; refined,scale,quality=topology_guard(chosen,chosen+predict(model,np.asarray([chosen],dtype=np.float32))[0],tri)
            rows.append({'subject':int(sid),'referenceRatio':ref,'baselineApePercent':abs(mesh_ratio(meshes[base])/ref-1)*100,'selectedApePercent':abs(mesh_ratio(chosen)/ref-1)*100,'graphApePercent':abs(mesh_ratio(refined)/ref-1)*100,'candidate':ids[selected],'topologyScale':scale,'topology':quality})
        b=np.array([r['baselineApePercent'] for r in rows]); s=np.array([r['selectedApePercent'] for r in rows]); g=np.array([r['graphApePercent'] for r in rows]); reports[dataset]={'subjects':len(rows),'baselineRatioApePercent':float(b.mean()),'selectedRatioApePercent':float(s.mean()),'graphRatioApePercent':float(g.mean()),'selectorGainPp':float(b.mean()-s.mean()),'graphGainVsBaselinePp':float(b.mean()-g.mean()),'rows':rows}
    out={'protocol':'Graph refiner and selector trained only on RealDenseFace; no Multiface labels or surfaces used','datasets':reports}; path=DATA/'multiface-graph-refiner-transfer.json'; path.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(reports,indent=2)); print(path)

if __name__=='__main__': main()
