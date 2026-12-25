"""Exploratory regional selector with explicit calibrated camera-pose features.

This is an ablation, not the deployable model: calibrated rig pose is exposed
to quantify whether the current failure comes from discarding view identity.
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from train_counterfactual_view_selector import feature_vector
from score_regional_counterfactual_utility import REGIONS, rmse

ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / "research-data"

def landmarks(path): return {(int(r["subject"]), int(r["view"])): r for r in json.loads(path.read_text())["rows"] if r["detected"]}

def pose_map(path):
    out = {}
    for row in json.loads(path.read_text())["rows"]:
        sid = int(row["subject"]); centers=[]
        for p in row["photos"]:
            r=np.asarray(p["extrinsics"],float)[:,:3]; t=np.asarray(p["extrinsics"],float)[:,3]; centers.append(-r.T@t)
        rig=np.mean(centers,axis=0)
        for p,c in zip(row["photos"],centers):
            d=c-rig; az=math.degrees(math.atan2(d[0],d[2])); el=math.degrees(math.atan2(d[1],math.hypot(d[0],d[2]))); out[(sid,int(p["view"]))]=(az,el,float(np.linalg.norm(d)))
    return out

def feat(v, views, lm, sid, pose):
    base=feature_vector(v,views,lm,sid)
    ps=np.asarray([pose[(sid,int(i))] for i in views],float)
    stats=np.concatenate([ps.mean(0),ps.std(0),ps.min(0),ps.max(0),np.sort(ps[:,0]),np.sort(ps[:,1])])
    return np.concatenate([base,stats])

def rows(doc, targets, lm, pose):
    x=[]; y={r:[] for r in REGIONS}; g=[]; ids=[]
    source=doc["datasets"]["train"]["rows"] if "train" in doc["datasets"] else doc["datasets"]["validation"]["rows"]
    for s in source:
        sid=int(s["subject"]); t=np.asarray(targets[str(sid)]["targetPositionsCm"],float).reshape(-1,3)
        for c in s["predictions"]:
            v=np.asarray(c["positionsCm"],float).reshape(-1,3); x.append(feat(v,c["views"],lm,sid,pose)); g.append(sid); ids.append(c["id"])
            for r,idx in REGIONS.items(): y[r].append(rmse(v,t,idx))
    return np.asarray(x),{r:np.asarray(z) for r,z in y.items()},np.asarray(g),ids

def select(pred,y,g,ids):
    pick={sid: np.flatnonzero(g==sid)[int(np.argmin(pred[np.flatnonzero(g==sid)]))] for sid in set(g)}
    base={sid:next(i for i,(z,c) in enumerate(zip(g,ids)) if z==sid and c=='baseline') for sid in set(g)}
    a=np.asarray([y[i] for i in pick.values()]); b=np.asarray([y[i] for i in base.values()]); return {'selectedMeanMm':float(a.mean()),'baselineMeanMm':float(b.mean()),'gainMm':float(b.mean()-a.mean()),'subjectsImproved':int(np.sum(a<b))}

def main():
    td=json.loads((DATA/'realdenseface-shape-correction-targets.json').read_text()); trt={str(r['subject']):r for r in td['datasets']['train']['rows']}; vat={str(r['subject']):r for r in td['datasets']['validation']['rows']}
    trdoc=json.loads((DATA/'realdenseface-train-alternative-five.json').read_text()); vadoc=json.loads((DATA/'realdenseface-validation-alternative-five.json').read_text())
    trlm=landmarks(DATA/'realdenseface-train-alt-face-studio-landmarks.json'); valm=landmarks(DATA/'realdenseface-validation-24-face-studio-landmarks.json')
    trpose=pose_map(DATA/'realdenseface-av256-train-alt/input-manifest.json'); vapose=pose_map(DATA/'realdenseface-av256-validation-24/input-manifest.json')
    tx,ty,tg,ti=rows(trdoc,trt,trlm,trpose); vx,vy,vg,vi=rows(vadoc,vat,valm,vapose); w=np.asarray([1/np.sum(tg==s) for s in tg]); out={'protocol':'Calibrated camera pose ablation only; target-free at inference but not standalone phone-ready','regions':{}}
    for r in REGIONS:
        m=ExtraTreesRegressor(n_estimators=350,min_samples_leaf=8,max_features=.8,random_state=20261218,n_jobs=-1);m.fit(tx,ty[r],sample_weight=w);out['regions'][r]=select(m.predict(vx),vy[r],vg,vi)
    p=DATA/'realdenseface-pose-aware-regional-selector-results.json';p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2));print(p)
if __name__=='__main__':main()
