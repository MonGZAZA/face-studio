"""Paired-seed RealDenseFace LOSO test of MSE vs robust Huber ratio loss."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from score_realdenseface_mlp_loso import RatioHead
from score_learned_multiview_correction import ridge_fit, ridge_predict


def fit_predict(xtr,ytr,xte,seed,loss_type):
    xm=xtr.mean(0);xs=xtr.std(0);xs[xs<1e-8]=1.
    ym=float(ytr.mean());ys=float(ytr.std());ys=ys if ys>=1e-8 else 1.
    xt=torch.tensor((xtr-xm)/xs,dtype=torch.float32);xe=torch.tensor((xte-xm)/xs,dtype=torch.float32)
    yt=torch.tensor((ytr-ym)/ys,dtype=torch.float32)
    torch.manual_seed(seed);model=RatioHead(xtr.shape[1],8)
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=1.)
    for _ in range(160):
        opt.zero_grad(set_to_none=True);res=model(xt)-yt
        loss=(res**2).mean() if loss_type=="mse" else nn.functional.smooth_l1_loss(res,torch.zeros_like(res),beta=.25)
        loss.backward();opt.step()
    with torch.no_grad():return model(xe).numpy()*ys+ym


def main(root=Path("research-data")):
    data=Path(root);rows=json.loads((data/"realdenseface-av256-endpoint-transfer.json").read_text())["rows"]
    x=np.asarray([r["feature"] for r in rows],dtype=float);raw=np.asarray([r["raw_uvfacefusion"] for r in rows]);truth=np.asarray([r["reference"] for r in rows]);y=np.log(truth/raw);n=len(rows)
    seeds=(20261240,20261241,20261242,20261243,20261244)
    predictions={kind:[] for kind in ("mse","huber")}
    for kind in predictions:
        fold_predictions=np.zeros((len(seeds),n))
        for fold in range(n):
            train=np.arange(n)!=fold
            for si,seed in enumerate(seeds):
                correction=fit_predict(x[train],y[train],x[[fold]],seed,kind)[0]
                fold_predictions[si,fold]=raw[fold]*np.exp(correction)
        predictions[kind]=fold_predictions
    # Fixed predeclared ridge comparator on identical subject folds.
    ridge=np.zeros(n)
    for fold in range(n):
        tr=np.arange(n)!=fold;m=ridge_fit(x[tr],y[tr],10.)
        ridge[fold]=raw[fold]*np.exp(float(ridge_predict(m,x[fold:fold+1])[0]))
    avg={kind:np.mean(predictions[kind],axis=0) for kind in predictions}
    errs={kind:np.abs(avg[kind]/truth-1)*100 for kind in avg}
    errs["ridge"]=np.abs(ridge/truth-1)*100
    errs["raw"]=np.abs(raw/truth-1)*100
    rng=np.random.default_rng(20261240);idx=rng.integers(n,size=(20000,n));comp={}
    for base in ("mse","ridge","raw"):
        d=errs["huber"]-errs[base];boot=d[idx].mean(1)
        comp[base]={"delta_pp":float(d.mean()),"bootstrap_ci95_pp":[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))]}
    per_seed=[]
    for i,seed in enumerate(seeds):
        em=np.abs(predictions["mse"][i]/truth-1)*100;eh=np.abs(predictions["huber"][i]/truth-1)*100
        per_seed.append({"seed":seed,"mse_mape_percent":float(em.mean()),"huber_mape_percent":float(eh.mean()),"delta_pp":float((eh-em).mean())})
    out={"dataset":"RealDenseFace-Ava256","n_subjects":n,"reference_protocol":"UVFaceFusion-to-RealDenseFace UV vertical-origin conversion v'=1-v; projection-order check passed all 65 selected views","protocol":"13-subject LOSO; paired five random seeds; width 8, weight decay 1, 160 epochs; fold-local feature and target scaling",
        "huber_definition":"SmoothL1 on standardized log-ratio correction residual, beta 0.25","mean_prediction_mape_percent":{k:float(v.mean()) for k,v in errs.items()},
        "mean_prediction_median_percent":{k:float(np.median(v)) for k,v in errs.items()},
        "mean_prediction_p90_percent":{k:float(np.quantile(v,.9)) for k,v in errs.items()},
        "huber_paired_comparisons":comp,"per_seed":per_seed,
        "predictions":{"huber":avg["huber"].tolist(),"mse":avg["mse"].tolist(),"ridge":ridge.tolist(),"raw":raw.tolist()},"truth":truth.tolist(),
        "caveat":"One small scan cohort; fixed model settings were selected from the separate five-photo cohort work."}
    (data/"realdenseface-huber-ratio.json").write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out,indent=2))

if __name__=="__main__":main()
