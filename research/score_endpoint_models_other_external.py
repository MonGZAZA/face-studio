"""Compare frozen endpoint candidates on available Stirling and CaFCA cases."""
import json
from pathlib import Path

import numpy as np

import score_endpoint_offset_head as endpoint
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_endpoint_set_invariant import set_invariant_base
from score_endpoint_mlp_loso import fit_predict, fit_predict_krr
from score_endpoint_shared_set_encoder import fit_predict_set, apply as apply_set


def ratios(rows, delta):
    out=[]
    for row,d in zip(rows,delta,strict=True):
        span=np.linalg.norm(row["points"][2]-row["points"][3]); p=row["points"]+d.reshape(4,3)*span
        out.append(np.linalg.norm(p[0]-p[1])/np.linalg.norm(p[2]-p[3]))
    return np.asarray(out)


def main(root=Path("research-data")):
    data=Path(root); detector=FaceLandmarks(data/"rtmpose-wflw.onnx")
    assets=data/"UVFaceFusion/assets"; template,faces=read_ply(assets/"canonical_mesh_flame.ply")
    uvs=np.load(assets/"canonical_mesh_flame_uvs.npy",allow_pickle=False); anchors=reference_anchors(template,faces,uvs)
    endpoint.base_case=lambda *args:set_invariant_base(*args)
    train=endpoint.make_real_rows(data,detector,template,faces,uvs,anchors)
    x=np.asarray([r["feature"] for r in train]); y=np.asarray([r["target_delta"] for r in train])
    m_ridge=endpoint.ridge_fit(x,y,.1)
    cross=json.loads((data/"cross-dataset-ratios.json").read_text())
    out={"training_subjects":len(train),"cohorts":{}}
    for dataset,key in (("stirling-public","stirling_public"),("cafca-sample","cafca_synthetic")):
        rows=[]; truths=[]; refs=[]
        for subject,entry in cross[key].items():
            try:r=endpoint.base_case(data,dataset,subject,detector,template,faces,uvs,anchors)
            except (ValueError,FileNotFoundError):continue
            r["truth_ratio"]=float(entry["reference"]["measurements"][2]);rows.append(r);truths.append(r["truth_ratio"]);refs.append(entry["reference"].get("reference_type"))
        if not rows:
            out["cohorts"][dataset]={"scored":0};continue
        xx=np.asarray([r["feature"] for r in rows]); vv=np.asarray([r["view_features"] for r in rows]); rr=np.asarray([r["raw"] for r in rows])
        mlp=ratios(rows,fit_predict(x,y,xx,8,1.,20261222))
        krr=ratios(rows,fit_predict_krr(x,y,xx,.1,.001))
        setp=apply_set(rows,fit_predict_set(np.asarray([r["view_features"] for r in train]),np.asarray([r["raw"] for r in train]),y,vv,rr,4,1.,20261224))
        preds={"ridge_endpoint":endpoint.corrected_ratios(m_ridge,rows),"summary_mlp":mlp,"rbf_kernel":krr,
               "shared_set_encoder":setp,"raw_uvfacefusion":rr}
        truth=np.asarray(truths); errs={k:np.abs(v/truth-1)*100 for k,v in preds.items()}
        table=cross[key]
        original=[];uv=[]
        for r in rows:
            entry=table[r["subject"]]["ratio_results"]
            original.append(entry.get("Original Face Studio",{}).get("ratio"))
            uv.append(entry.get("UVFaceFusion + AST-Face calibration",{}).get("ratio"))
        for name,values in (("original_face_studio",original),("uvfacefusion_ast_calibration",uv)):
            if all(v is not None for v in values):errs[name]=np.abs(np.asarray(values)/truth-1)*100;preds[name]=np.asarray(values)
        out["cohorts"][dataset]={"n":len(rows),"reference_types":refs,
            "mape_percent":{k:float(v.mean()) for k,v in errs.items()},
            "median_percent":{k:float(np.median(v)) for k,v in errs.items()},
            "predictions":{k:v.tolist() for k,v in preds.items()},"truth":truth.tolist()}
    out["caveat"]="Stirling has two cases; CaFCA references are VHAP-fitted FLAME pseudo-references, not independent physical scans."
    path=data/"endpoint-models-other-external.json";path.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))

if __name__=="__main__":main()
