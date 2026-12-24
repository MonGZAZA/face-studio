"""Evaluate a paired five-seed ratio-loss ensemble on Pan Shot."""
import json
from pathlib import Path

import numpy as np

import score_endpoint_offset_head as endpoint
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_endpoint_set_invariant import set_invariant_base
from score_endpoint_ratio_loss import fit_predict, apply


def main(root=Path("research-data")):
    data=Path(root);detector=FaceLandmarks(data/"rtmpose-wflw.onnx")
    assets=data/"UVFaceFusion/assets";template,faces=read_ply(assets/"canonical_mesh_flame.ply")
    uvs=np.load(assets/"canonical_mesh_flame_uvs.npy",allow_pickle=False);anchors=reference_anchors(template,faces,uvs)
    endpoint.base_case=lambda *args:set_invariant_base(*args)
    train=endpoint.make_real_rows(data,detector,template,faces,uvs,anchors)
    pan=endpoint.make_pan_rows(data,detector,template,faces,uvs,anchors)
    x=np.asarray([r["feature"] for r in train]);y=np.asarray([r["target_delta"] for r in train]);px=np.asarray([r["feature"] for r in pan])
    truth=np.asarray([r["truth_ratio"] for r in pan]);seeds=(20261227,20261228,20261229,20261230,20261231)
    ratio_predictions=[];endpoint_predictions=[]
    for seed in seeds:
        ratio_predictions.append(apply(pan,fit_predict(x,y,train,px,8,1.,10.,seed)))
        endpoint_predictions.append(apply(pan,fit_predict(x,y,train,px,8,1.,0.,seed)))
    ratio_predictions=np.asarray(ratio_predictions);endpoint_predictions=np.asarray(endpoint_predictions)
    ensemble=ratio_predictions.mean(0);endpoint_ensemble=endpoint_predictions.mean(0)
    ridge_model=endpoint.ridge_fit(x,y,.1);ridge=endpoint.corrected_ratios(ridge_model,pan)
    raw=np.asarray([r["raw"] for r in pan]);table=json.loads((data/"pan-shot-final/ratio-results.json").read_text())["subjects"]
    original=np.asarray([table[r["subject"]]["predictions"]["Original Face Studio"] for r in pan])
    predictions={"ratio_loss_5_seed_mean":ensemble,"endpoint_only_5_seed_mean":endpoint_ensemble,
                 "ridge_endpoint":ridge,"original_face_studio":original,"raw_uvfacefusion":raw}
    errors={k:np.abs(v/truth-1)*100 for k,v in predictions.items()}
    rng=np.random.default_rng(20261228);idx=rng.integers(len(pan),size=(20000,len(pan)));comparisons={}
    for baseline in ("endpoint_only_5_seed_mean","ridge_endpoint","original_face_studio","raw_uvfacefusion"):
        d=errors["ratio_loss_5_seed_mean"]-errors[baseline];boot=d[idx].mean(1)
        comparisons[baseline]={"delta_pp":float(d.mean()),"bootstrap_ci95_pp":[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))]}
    pilot_rows=json.loads((data/"endpoint-set-invariant-plus-pilot.json").read_text())["subjects"]
    pilot_by_id={str(r["subject"]):float(r["prediction"]) for r in pilot_rows}
    pilot_pred=np.asarray([pilot_by_id[str(r["subject"])] for r in pan])
    pilot_err=np.abs(pilot_pred/truth-1)*100
    d=errors["ratio_loss_5_seed_mean"]-pilot_err;boot=d[idx].mean(1)
    comparisons["pilot_supervised_endpoint_head"]={"delta_pp":float(d.mean()),
        "bootstrap_ci95_pp":[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))]}
    cross=json.loads((data/"cross-dataset-ratios.json").read_text())
    other={}
    for dataset,key in (("stirling-public","stirling_public"),("cafca-sample","cafca_synthetic")):
        rows=[];refs=[]
        for subject,entry in cross[key].items():
            try:r=endpoint.base_case(data,dataset,subject,detector,template,faces,uvs,anchors)
            except (ValueError,FileNotFoundError):continue
            r["truth_ratio"]=float(entry["reference"]["measurements"][2]);rows.append(r)
            refs.append(entry["reference"].get("reference_type"))
        if not rows:other[dataset]={"n":0};continue
        xx=np.asarray([r["feature"] for r in rows]);truth2=np.asarray([r["truth_ratio"] for r in rows])
        rpred=[];epred=[]
        for seed in seeds:
            rpred.append(apply(rows,fit_predict(x,y,train,xx,8,1.,10.,seed)))
            epred.append(apply(rows,fit_predict(x,y,train,xx,8,1.,0.,seed)))
        rpred=np.asarray(rpred).mean(0);epred=np.asarray(epred).mean(0)
        rerr=np.abs(rpred/truth2-1)*100;eerr=np.abs(epred/truth2-1)*100
        raw2=np.asarray([r["raw"] for r in rows]);rawerr=np.abs(raw2/truth2-1)*100
        other[dataset]={"n":len(rows),"reference_types":refs,"mape_percent":{
            "ratio_loss_5_seed_mean":float(rerr.mean()),"endpoint_only_5_seed_mean":float(eerr.mean()),
            "raw_uvfacefusion":float(rawerr.mean())},"predictions":{
            "ratio_loss_5_seed_mean":rpred.tolist(),"endpoint_only_5_seed_mean":epred.tolist(),
            "raw_uvfacefusion":raw2.tolist()},"truth":truth2.tolist()}
    result={"dataset":"Pan Shot; untouched from fitting and ratio-weight selection","training_subjects":len(train),
        "test_subjects":len(pan),"ratio_weight":10.0,"seeds":list(seeds),
        "mape_percent":{k:float(v.mean()) for k,v in errors.items()},
        "pilot_supervised_endpoint_head_mape_percent":float(pilot_err.mean()),
        "median_percent":{k:float(np.median(v)) for k,v in errors.items()},
        "p90_percent":{k:float(np.quantile(v,.9)) for k,v in errors.items()},
        "paired_comparisons_vs_ratio_loss_ensemble":comparisons,
        "other_external_cohorts":other,
        "single_seed_mape_percent":{"ratio_loss":[float(np.mean(np.abs(p/truth-1)*100)) for p in ratio_predictions],
                                     "endpoint_only":[float(np.mean(np.abs(p/truth-1)*100)) for p in endpoint_predictions]},
        "predictions":{k:v.tolist() for k,v in predictions.items()},"truth":truth.tolist(),
        "caveat":"Five seeds on nine external subjects; uncertainty intervals remain wide."}
    (data/"endpoint-ratio-loss-pan-shot.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))

if __name__=="__main__":main()
