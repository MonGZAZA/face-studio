"""Nested LOSO comparison of a small neural ratio head on RealDenseFace."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from score_learned_multiview_correction import ridge_fit, ridge_predict


class RatioHead(nn.Module):
    def __init__(self, in_dim, width):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(in_dim,width),nn.Tanh(),nn.Linear(width,1))
    def forward(self,x): return self.net(x).squeeze(-1)


def fit_predict(xtr,ytr,xte,width,decay,seed):
    xm=xtr.mean(0);xs=xtr.std(0);xs[xs<1e-8]=1.
    ym=float(ytr.mean());ys=float(ytr.std());ys=ys if ys>=1e-8 else 1.
    xt=torch.tensor((xtr-xm)/xs,dtype=torch.float32);xe=torch.tensor((xte-xm)/xs,dtype=torch.float32)
    yt=torch.tensor((ytr-ym)/ys,dtype=torch.float32)
    torch.manual_seed(seed);model=RatioHead(xtr.shape[1],width)
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=decay)
    for _ in range(160):
        opt.zero_grad(set_to_none=True);loss=((model(xt)-yt)**2).mean();loss.backward();opt.step()
    with torch.no_grad():return model(xe).numpy()*ys+ym


def metrics(pred,truth):
    e=np.abs(pred/truth-1)*100
    return {"mape_percent":float(e.mean()),"median_percent":float(np.median(e)),
            "p90_percent":float(np.quantile(e,.9)),"errors_percent":e.tolist()}


def main(root=Path("research-data")):
    data=Path(root);rows=json.loads((data/"realdenseface-av256-endpoint-transfer.json").read_text())["rows"]
    x=np.asarray([r["feature"] for r in rows],dtype=float)
    raw=np.asarray([r["raw_uvfacefusion"] for r in rows]);truth=np.asarray([r["reference"] for r in rows])
    target=np.log(truth/raw);n=len(rows)
    # Existing predeclared linear correction, retrained on identical LOSO folds.
    ridge_pred=np.zeros(n)
    for held in range(n):
        tr=np.arange(n)!=held;m=ridge_fit(x[tr],target[tr],10.)
        ridge_pred[held]=raw[held]*np.exp(float(ridge_predict(m,x[held:held+1])[0]))
    candidates=[(w,d) for w in (4,8) for d in (.1,1.,10.)]
    nested=np.zeros(n);selected=[];fixed={f"width={w},decay={d}":np.zeros(n) for w,d in candidates}
    for held in range(n):
        outer=np.asarray([i for i in range(n) if i!=held])
        for width,decay in candidates:
            corr=fit_predict(x[outer],target[outer],x[[held]],width,decay,20261229+held)[0]
            fixed[f"width={width},decay={decay}"][held]=raw[held]*np.exp(corr)
        score={}
        for width,decay in candidates:
            errors=[]
            for inner in outer:
                tr=np.asarray([i for i in outer if i!=inner])
                corr=fit_predict(x[tr],target[tr],x[[inner]],width,decay,20261229+held*100+inner)[0]
                errors.append(abs(raw[inner]*np.exp(corr)/truth[inner]-1)*100)
            score[(width,decay)]=float(np.mean(errors))
        width,decay=min(candidates,key=lambda c:score[c]);selected.append({"held_out":rows[held]["subject"],"width":width,"weight_decay":decay})
        corr=fit_predict(x[outer],target[outer],x[[held]],width,decay,20261229+held)[0]
        nested[held]=raw[held]*np.exp(corr)
    # Subject-paired bootstrap differences, preserving the paired folds.
    raw_err=np.abs(raw/truth-1)*100;ridge_err=np.abs(ridge_pred/truth-1)*100;mlp_err=np.abs(nested/truth-1)*100
    rng=np.random.default_rng(20261229);ix=rng.integers(n,size=(20000,n))
    comparisons={}
    for name,e in (("ridge",ridge_err),("raw",raw_err)):
        d=mlp_err-e;boot=d[ix].mean(1);comparisons[name]={"delta_pp":float(d.mean()),
            "bootstrap_ci95_pp":[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))]}
    fixed_scores={k:metrics(v,truth) for k,v in fixed.items()}
    result={"dataset":"RealDenseFace-Ava256 scan references",
        "reference_protocol":"UVFaceFusion-to-RealDenseFace UV vertical-origin conversion v'=1-v; projection-order check passed all 65 selected views",
        "n_subjects":n,
        "protocol":"nested leave-one-subject-out; all five-photo features; fold-local scaling; target is log(scan ratio / raw UVFaceFusion ratio)",
        "candidates":[{"width":w,"weight_decay":d} for w,d in candidates],
        "raw":metrics(raw,truth),"ridge_lambda_10":metrics(ridge_pred,truth),
        "nested_mlp":metrics(nested,truth),"paired_mlp_differences":comparisons,
        "selected_by_outer_fold":selected,"fixed_candidate_scores":fixed_scores,
        "predictions":{"raw":raw.tolist(),"ridge":ridge_pred.tolist(),"nested_mlp":nested.tolist()},
        "truth":truth.tolist(),"caveat":"13 subjects; interpretation is limited to the RealDenseFace capture and reference protocol."}
    (data/"realdenseface-ratio-mlp-loso.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":main()
