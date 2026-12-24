"""Nested test of adding a direct ratio loss to the small endpoint MLP."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import score_endpoint_offset_head as endpoint
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_endpoint_set_invariant import set_invariant_base
from score_endpoint_mlp_loso import SmallHead


def fit_predict(xtr, ytr, rows_tr, xte, width, decay, ratio_weight, seed):
    xmean=xtr.mean(0); xscale=xtr.std(0); xscale[xscale<1e-8]=1.0
    ymean=ytr.mean(0); yscale=ytr.std(0); yscale[yscale<1e-8]=1.0
    xt=torch.tensor((xtr-xmean)/xscale,dtype=torch.float32)
    xv=torch.tensor((xte-xmean)/xscale,dtype=torch.float32)
    yt=torch.tensor((ytr-ymean)/yscale,dtype=torch.float32)
    base=torch.tensor(np.asarray([r["points"] for r in rows_tr]),dtype=torch.float32)
    eye=torch.tensor(np.asarray([np.linalg.norm(r["points"][2]-r["points"][3]) for r in rows_tr]),dtype=torch.float32)
    truth=torch.tensor(np.asarray([r["truth_ratio"] for r in rows_tr]),dtype=torch.float32)
    ym=torch.tensor(ymean,dtype=torch.float32); ys=torch.tensor(yscale,dtype=torch.float32)
    torch.manual_seed(seed); model=SmallHead(xtr.shape[1],ytr.shape[1],width)
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=decay)
    for _ in range(160):
        opt.zero_grad(set_to_none=True)
        normalized=model(xt)
        endpoint_loss=((normalized-yt)**2).mean()
        delta=(normalized*ys+ym).reshape(-1,4,3)
        pts=base+delta*eye[:,None,None]
        pred_ratio=torch.linalg.vector_norm(pts[:,0]-pts[:,1],dim=1)/torch.clamp(torch.linalg.vector_norm(pts[:,2]-pts[:,3],dim=1),min=1e-6)
        ratio_err=torch.log(torch.clamp(pred_ratio,min=1e-6))-torch.log(torch.clamp(truth,min=1e-6))
        ratio_loss=nn.functional.smooth_l1_loss(ratio_err,torch.zeros_like(ratio_err),beta=.05)
        loss=endpoint_loss+ratio_weight*ratio_loss
        loss.backward();opt.step()
    with torch.no_grad():
        return model(xv).numpy()*yscale+ymean


def apply(rows, offsets):
    result=[]
    for row,d in zip(rows,offsets,strict=True):
        eye=np.linalg.norm(row["points"][2]-row["points"][3]);p=row["points"]+d.reshape(4,3)*eye
        result.append(np.linalg.norm(p[0]-p[1])/np.linalg.norm(p[2]-p[3]))
    return np.asarray(result)


def main(root=Path("research-data")):
    data=Path(root);detector=FaceLandmarks(data/"rtmpose-wflw.onnx")
    assets=data/"UVFaceFusion/assets";template,faces=read_ply(assets/"canonical_mesh_flame.ply")
    uvs=np.load(assets/"canonical_mesh_flame_uvs.npy",allow_pickle=False);anchors=reference_anchors(template,faces,uvs)
    endpoint.base_case=lambda *args:set_invariant_base(*args)
    rows=endpoint.make_real_rows(data,detector,template,faces,uvs,anchors)
    pan=endpoint.make_pan_rows(data,detector,template,faces,uvs,anchors)
    x=np.asarray([r["feature"] for r in rows]);y=np.asarray([r["target_delta"] for r in rows]);truth=np.asarray([r["truth_ratio"] for r in rows])
    weights=[0.,.01,.1,1.,10.]; n=len(rows)
    nested=np.zeros_like(y);zero=np.zeros_like(y);selected=[]
    lambda_oof={str(w):np.zeros_like(y) for w in weights}
    # Precompute each fixed-weight outer-fold prediction and nested selection.
    for held in range(n):
        outer=[i for i in range(n) if i!=held]
        for weight in weights:
            lambda_oof[str(weight)][held]=fit_predict(x[outer],y[outer],[rows[i] for i in outer],x[[held]],8,1.,weight,20261227+held)[0]
        zero[held]=lambda_oof["0.0"][held]
        inner_scores={}
        for weight in weights:
            errs=[]
            for inner in outer:
                train=[i for i in outer if i!=inner]
                delta=fit_predict(x[train],y[train],[rows[i] for i in train],x[[inner]],8,1.,weight,20261227+held*100+inner)[0]
                p=apply([rows[inner]],[delta])[0]
                errs.append(abs(p/truth[inner]-1)*100)
            inner_scores[weight]=float(np.mean(errs))
        chosen=min(weights,key=lambda w:inner_scores[w]);selected.append({"held_out":rows[held]["subject"],"ratio_weight":chosen,"inner_mape_percent":inner_scores[chosen]})
        nested[held]=fit_predict(x[outer],y[outer],[rows[i] for i in outer],x[[held]],8,1.,chosen,20261227+held)[0]
    ratio_pred=apply(rows,nested);zero_pred=apply(rows,zero)
    e_ratio=np.abs(ratio_pred/truth-1)*100;e_zero=np.abs(zero_pred/truth-1)*100
    rng=np.random.default_rng(20261227);ix=rng.integers(n,size=(20000,n));boot=(e_ratio[ix]-e_zero[ix]).mean(1)
    # Freeze ratio weight using only full Multiface leave-one-out predictions.
    weight_scores={w:float(np.mean(np.abs(apply(rows,lambda_oof[str(w)])/truth-1)*100)) for w in weights}
    frozen=min(weights,key=lambda w:weight_scores[w])
    pan_x=np.asarray([r["feature"] for r in pan]);pan_y=fit_predict(x,y,rows,pan_x,8,1.,frozen,20261227)
    pan_pred=apply(pan,pan_y);pan_truth=np.asarray([r["truth_ratio"] for r in pan])
    zero_pan=apply(pan,fit_predict(x,y,rows,pan_x,8,1.,0.,20261227))
    pan_table=json.loads((data/"pan-shot-final/ratio-results.json").read_text())["subjects"]
    original=np.asarray([pan_table[r["subject"]]["predictions"]["Original Face Studio"] for r in pan])
    pan_err=np.abs(pan_pred/pan_truth-1)*100;zero_pan_err=np.abs(zero_pan/pan_truth-1)*100
    seed_runs=[]; ratio_err_runs=[]; endpoint_err_runs=[]; ratio_pred_runs=[]; endpoint_pred_runs=[]
    for seed in (20261227,20261228,20261229,20261230,20261231):
        pred_ratio=apply(pan,fit_predict(x,y,rows,pan_x,8,1.,frozen,seed))
        pred_endpoint=apply(pan,fit_predict(x,y,rows,pan_x,8,1.,0.,seed))
        er=np.abs(pred_ratio/pan_truth-1)*100;ee=np.abs(pred_endpoint/pan_truth-1)*100
        ratio_err_runs.append(er);endpoint_err_runs.append(ee)
        ratio_pred_runs.append(pred_ratio);endpoint_pred_runs.append(pred_endpoint)
        seed_runs.append({"seed":seed,"ratio_loss_mape_percent":float(er.mean()),
                          "endpoint_only_mape_percent":float(ee.mean()),
                          "delta_pp":float((er-ee).mean())})
    ratio_err_runs=np.asarray(ratio_err_runs);endpoint_err_runs=np.asarray(endpoint_err_runs)
    per_subject_delta=(ratio_err_runs-endpoint_err_runs).mean(axis=0)
    boot_idx=rng.integers(len(pan),size=(20000,len(pan)))
    boot=(per_subject_delta[boot_idx]).mean(axis=1)
    oof_mlp=json.loads((data/"endpoint-mlp-pan-shot.json").read_text())["mape_percent"]["MLP endpoint (Multiface-trained)"]
    out={"training_subjects":n,"pan_subjects":len(pan),"model":"width-8 tanh MLP, weight decay 1, 160 epochs",
        "ratio_loss":"SmoothL1(log(predicted nasal/inner-eye ratio) - log(scan ratio), beta 0.05)",
        "candidate_ratio_weights":weights,"nested_ratio_loss_mape_percent":float(e_ratio.mean()),
        "nested_endpoint_only_mape_percent":float(e_zero.mean()),
        "nested_delta_vs_endpoint_only_pp":float((e_ratio-e_zero).mean()),
        "nested_delta_ci95_pp":[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))],
        "selected_ratio_weights":selected,"full_training_loso_scores":{str(w):v for w,v in weight_scores.items()},
        "frozen_ratio_weight":frozen,"pan_shot_ratio_loss_mape_percent":float(pan_err.mean()),
        "pan_shot_endpoint_only_mape_percent":float(zero_pan_err.mean()),
        "pan_shot_seed_runs":seed_runs,
        "pan_shot_multiseed_mean_mape_percent":{"ratio_loss":float(ratio_err_runs.mean()),
                                                "endpoint_only":float(endpoint_err_runs.mean())},
        "pan_shot_multiseed_paired_delta_pp":float(per_subject_delta.mean()),
        "pan_shot_multiseed_paired_delta_ci95_pp":[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))],
        "pan_shot_mean_prediction_mape_percent":{"ratio_loss":float(np.mean(np.abs(np.mean(ratio_pred_runs,axis=0)/pan_truth-1)*100)),
                                                   "endpoint_only":float(np.mean(np.abs(np.mean(endpoint_pred_runs,axis=0)/pan_truth-1)*100))},
        "pan_shot_original_face_studio_mape_percent":float(np.mean(np.abs(original/pan_truth-1)*100)),
        "pan_shot_previous_nested_selected_mlp_mape_percent":float(oof_mlp),
        "pan_predictions":pan_pred.tolist(),"pan_truth":pan_truth.tolist(),
        "caveat":"The ratio term uses each training subject's scan reference; held-out ratios are not used to fit or tune that fold."}
    (data/"endpoint-ratio-loss.json").write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out,indent=2))

if __name__=="__main__":main()
