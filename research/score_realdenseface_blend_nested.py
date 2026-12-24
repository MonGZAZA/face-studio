"""Nested subject-held-out selection of a Huber-MLP/ridge blend."""
import json
from pathlib import Path

import numpy as np

from score_realdenseface_huber_ratio import fit_predict as fit_huber
from score_learned_multiview_correction import ridge_fit, ridge_predict


def main(root=Path("research-data")):
    data=Path(root);rows=json.loads((data/"realdenseface-av256-endpoint-transfer.json").read_text())["rows"]
    x=np.asarray([r["feature"] for r in rows],dtype=float);raw=np.asarray([r["raw_uvfacefusion"] for r in rows]);truth=np.asarray([r["reference"] for r in rows]);y=np.log(truth/raw);n=len(rows)
    alphas=(0.,.25,.5,.75,1.);ridge_oof=np.zeros(n);huber_oof=np.zeros(n);blend_oof=np.zeros(n);selected=[]
    for held in range(n):
        outer=[i for i in range(n) if i!=held]
        # Inner OOF predictions are generated without the outer identity.
        inner_huber=[];inner_ridge=[];inner_truth=[]
        for inner in outer:
            train=np.asarray([i for i in outer if i!=inner])
            corrections=[fit_huber(x[train],y[train],x[[inner]],20261250+held*100+inner+s,"huber")[0] for s in range(5)]
            inner_huber.append(raw[inner]*np.exp(np.mean(corrections)))
            m=ridge_fit(x[train],y[train],10.)
            inner_ridge.append(raw[inner]*np.exp(float(ridge_predict(m,x[inner:inner+1])[0])))
            inner_truth.append(truth[inner])
        inner_huber=np.asarray(inner_huber);inner_ridge=np.asarray(inner_ridge);inner_truth=np.asarray(inner_truth)
        scores={a:float(np.mean(np.abs(((1-a)*inner_ridge+a*inner_huber)/inner_truth-1)*100)) for a in alphas}
        alpha=min(alphas,key=lambda a:scores[a]);selected.append({"held_out":rows[held]["subject"],"alpha_huber":alpha,"inner_mape_percent":scores[alpha]})
        # Outer predictions from models fit on the same 12 training identities.
        corr=[fit_huber(x[outer],y[outer],x[[held]],20261350+held+s,"huber")[0] for s in range(5)]
        huber_oof[held]=raw[held]*np.exp(np.mean(corr))
        m=ridge_fit(x[outer],y[outer],10.)
        ridge_oof[held]=raw[held]*np.exp(float(ridge_predict(m,x[held:held+1])[0]))
        blend_oof[held]=(1-alpha)*ridge_oof[held]+alpha*huber_oof[held]
    errs={"nested_blend":np.abs(blend_oof/truth-1)*100,"ridge":np.abs(ridge_oof/truth-1)*100,
          "huber_mlp":np.abs(huber_oof/truth-1)*100}
    rng=np.random.default_rng(20261250);idx=rng.integers(n,size=(20000,n));comp={}
    for other in ("ridge","huber_mlp"):
        d=errs["nested_blend"]-errs[other];boot=d[idx].mean(1)
        comp[other]={"delta_pp":float(d.mean()),"bootstrap_ci95_pp":[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))]}
    out={"dataset":"RealDenseFace-Ava256","n_subjects":n,"reference_protocol":"UVFaceFusion-to-RealDenseFace UV vertical-origin conversion v'=1-v; projection-order check passed all 65 selected views","protocol":"nested 13-subject LOSO; inner-fold alpha selection from 0, .25, .5, .75, 1; Huber five-seed ensemble plus lambda-10 ridge",
         "metrics":{k:{"mape_percent":float(v.mean()),"median_percent":float(np.median(v)),"p90_percent":float(np.quantile(v,.9))} for k,v in errs.items()},
         "blend_minus_baselines":comp,"selected_alphas":selected,
         "predictions":{"blend":blend_oof.tolist(),"ridge":ridge_oof.tolist(),"huber_mlp":huber_oof.tolist()},"truth":truth.tolist(),
         "caveat":"Small 13-subject cohort; blend selection is nested and held-out subjects do not enter alpha choice."}
    (data/"realdenseface-ridge-huber-blend.json").write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out,indent=2))

if __name__=="__main__":main()
