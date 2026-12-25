"""Evaluate training-fold ratio calibration after regional visibility blending."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from evaluate_visibility_utility_predictability import load_split, model
from evaluate_regional_visibility_mesh_blend import load_candidates, choose_oof, choose_full, blend
from evaluate_detector_regional_blend_multiface import load_external
from score_regional_counterfactual_utility import REGIONS
from train_counterfactual_view_selector import mesh_ratio

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/"research-data"; REGIONS_TO_REFINE=("nose","mouth","jaw"); RADIUS=.5; STRENGTH=1.0

def make_local():
    tx,ty,tg,ti=load_split("train","detector"); vx,vy,vg,vi=load_split("validation","detector")
    train,val=load_candidates("train"),load_candidates("validation"); tp={};vp={}
    for r in REGIONS_TO_REFINE:
        tp[r]=choose_oof(tx[r],ty[r],tg,ti); vp[r]=choose_full(tx[r],ty[r],tg,vx[r],vg,vi)
    def rows(subjects,picks):
        out=[]
        for sid,item in subjects.items():
            base=item["candidates"]["baseline"]; cand=blend(base,{r:item["candidates"][picks[r][sid]] for r in REGIONS_TO_REFINE},RADIUS,STRENGTH); out.append({"subject":sid,"rawRatio":mesh_ratio(base),"blendRatio":mesh_ratio(cand),"targetRatio":mesh_ratio(item["target"])})
        return out
    return rows(train,tp),rows(val,vp)

def metrics(rows,offset=0.0):
    b=np.asarray([abs(r["rawRatio"]/r["targetRatio"]-1)*100 for r in rows]); u=np.asarray([abs(r["blendRatio"]/r["targetRatio"]-1)*100 for r in rows]); c=np.asarray([abs(r["blendRatio"]*np.exp(offset)/r["targetRatio"]-1)*100 for r in rows]); return {"subjects":len(rows),"baselineMapePercent":float(b.mean()),"blendMapePercent":float(u.mean()),"calibratedMapePercent":float(c.mean()),"gainVsBaselinePp":float((b-c).mean()),"gainVsBlendPp":float((u-c).mean())}

def affine_metrics(rows,slope,intercept):
    b=np.asarray([abs(r["rawRatio"]/r["targetRatio"]-1)*100 for r in rows]); u=np.asarray([abs(r["blendRatio"]/r["targetRatio"]-1)*100 for r in rows]); pred=np.exp(intercept+slope*np.log([r["blendRatio"] for r in rows])); t=np.asarray([r["targetRatio"] for r in rows]); c=np.abs(pred/t-1)*100
    return {"subjects":len(rows),"baselineMapePercent":float(b.mean()),"blendMapePercent":float(u.mean()),"affineMapePercent":float(c.mean()),"gainVsBaselinePp":float((b-c).mean()),"gainVsBlendPp":float((u-c).mean())}

def main():
    train,val=make_local(); offset=float(np.median([np.log(r["targetRatio"]/r["blendRatio"]) for r in train])); slope,intercept=np.polyfit(np.log([r["blendRatio"] for r in train]),np.log([r["targetRatio"] for r in train]),1); report={"method":"regional visibility blend plus training-fold log-ratio calibration","protocol":"regional selection trained on RealDenseFace; calibration parameters fit on training identities only and frozen for validation/external","offsetLogRatio":offset,"affineSlope":float(slope),"affineIntercept":float(intercept),"training":metrics(train,offset),"validation":metrics(val,offset),"affineTraining":affine_metrics(train,slope,intercept),"affineValidation":affine_metrics(val,slope,intercept),"external":{}}
    # Refit the regional selector on all RealDenseFace training rows for transfer.
    tx,ty,tg,ti=load_split("train","detector"); vx,vy,vg,vi=load_split("validation","detector"); models={r:(lambda m:(m.fit(tx[r],ty[r]),m)[1])(model()) for r in REGIONS_TO_REFINE}
    for cohort in ("multiface-holdout","multiface-expansion","multiface-fresh-v1","multiface-fresh-v2"):
        rows=[]
        for item in load_external(DATA/cohort):
            picks={}
            for r in REGIONS_TO_REFINE:
                ids=list(item["candidates"]); feats=np.asarray([np.concatenate([__import__('evaluate_visibility_utility_predictability',fromlist=['candidate_features']).candidate_features(item["views_by_id"][cid],item["landmarks"],{},item["subject"],"detector")[r]]) for cid in ids]); picks[r]=ids[int(np.argmin(models[r].predict(feats)))]
            base=item["candidates"]["baseline"]; cand=blend(base,{r:item["candidates"][picks[r]] for r in REGIONS_TO_REFINE},RADIUS,STRENGTH); t=item["targetRatio"]; rows.append({"rawRatio":mesh_ratio(base),"blendRatio":mesh_ratio(cand),"targetRatio":t,"subject":item["subject"]})
        if rows: report["external"][cohort]={"constantOffset":metrics(rows,offset),"affine":affine_metrics(rows,slope,intercept)}
    out=DATA/"realdenseface-calibrated-visibility-blend.json"; out.write_text(json.dumps(report,indent=2)+"\n"); print(json.dumps(report,indent=2)); print(out)

if __name__=="__main__": main()
