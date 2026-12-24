"""Train-fold selection of a smooth, localized nasal mesh residual gate."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from experiment_realdenseface_dense_cue_multiobjective_sweep import direct_metrics
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_surface_shape_cues import canonical_fs, fit_model, predict, dense_shape
from score_realdenseface_dense_uv_correction import measurements, write_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
OUT = DATA / "uvfacefusion-local-nasal-refinement-results.json"
MESH_DIR = DATA / "uvfacefusion-local-nasal-refinement-meshes"
MF_RAW = DATA / "realdenseface-shape-correction-multiface-predictions.json"
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327])
RANK, RIDGE = 100, 10.0
SIGMAS_IOD = (.25, .35, .5, .7, 1.0)
ALPHAS = (.25, .5, .75, 1.0)
WHOLE_TOL_MM = .10


def gate(template: np.ndarray, sigma_iod: float) -> np.ndarray:
    eye = np.linalg.norm(template[133] - template[362])
    center = template[NOSE].mean(axis=0)
    sigma = sigma_iod * eye
    distance = np.linalg.norm(template - center, axis=1)
    return np.exp(-.5 * (distance / max(sigma, 1e-8))**2)


def paired(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    d = a-b
    rng = np.random.default_rng(seed)
    boot = rng.choice(d, (50_000, len(d)), replace=True).mean(axis=1)
    return {"candidateMinusBaselineMean": float(d.mean()),
        "ci95": [float(v) for v in np.quantile(boot, [.025,.975])],
        "candidateBetter": int(np.sum(d<0)), "candidateWorse": int(np.sum(d>0))}


def main() -> None:
    data = json.loads(TARGETS.read_text())
    tr, va = data["datasets"]["train"]["rows"], data["datasets"]["validation"]["rows"]
    x_fs = np.asarray([r["positionsCm"] for r in tr], float)
    y = np.asarray([corrected_target(r).reshape(-1) for r in tr], float)
    vx_fs = np.asarray([r["positionsCm"] for r in va], float)
    vy = np.asarray([corrected_target(r).reshape(-1) for r in va], float)
    uv, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    fs_template, fs_faces = canonical_fs()
    face_ids, bary, map_distance = project_template(fs_template, uv, uv_faces)
    train_root = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-train-all/subjects"
    val_root = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-validation-all/subjects"
    x = np.asarray([dense_shape(int(row["subject"]), train_root, face_ids, bary,
        np.asarray(row["positionsCm"]).reshape(468,3), uv_faces) for row in tr])
    vx = np.asarray([dense_shape(int(row["subject"]), val_root, face_ids, bary,
        np.asarray(row["positionsCm"]).reshape(468,3), uv_faces) for row in va])
    subjects = np.asarray([int(r["subject"]) for r in tr])
    oof = np.zeros((len(x), x.shape[1]*x.shape[2]), dtype=float)
    for fold in range(5):
        fit_idx, hold_idx = np.flatnonzero(subjects%5 != fold), np.flatnonzero(subjects%5 == fold)
        model = fit_model(x[fit_idx].reshape(len(fit_idx),-1), y[fit_idx], x[fit_idx],
                          "coordinates", RIDGE, rank=RANK)
        oof[hold_idx] = predict(model, x[hold_idx].reshape(len(hold_idx),-1), x[hold_idx])
    base = x.reshape(-1,468,3)
    corrected = oof.reshape(-1,468,3)
    configs=[]
    all_gates={sigma:gate(fs_template,sigma) for sigma in SIGMAS_IOD}
    for sigma in SIGMAS_IOD:
        g=all_gates[sigma]
        for alpha in ALPHAS:
            p=base+alpha*g[None,:,None]*(corrected-base)
            whole=float(np.linalg.norm(p-np.asarray(y).reshape(-1,468,3),axis=2).mean()*10)
            nasal=float(np.linalg.norm(p[:,NOSE]-np.asarray(y).reshape(-1,468,3)[:,NOSE],axis=2).mean()*10)
            rerr=float(np.mean([abs(ratio(q)/row["referenceRatio"]-1)*100 for q,row in zip(p,tr,strict=True)]))
            configs.append({"sigmaIOD":sigma,"alpha":alpha,"oofWholeVertexErrorMm":whole,
                            "oofNose12ErrorMm":nasal,"oofRatioMapePercent":rerr})
    best_whole=min(c["oofWholeVertexErrorMm"] for c in configs)
    eligible=[c for c in configs if c["oofWholeVertexErrorMm"]<=best_whole+WHOLE_TOL_MM]
    selected=min(eligible,key=lambda c:(c["oofNose12ErrorMm"],c["oofRatioMapePercent"]))
    model=fit_model(x.reshape(len(x),-1), y, x, "coordinates", RIDGE, rank=RANK)
    g=gate(fs_template,selected["sigmaIOD"])
    val_full=predict(model,vx.reshape(len(vx),-1),vx).reshape(-1,468,3)
    pred_val=vx+selected["alpha"]*g[None,:,None]*(val_full-vx)
    val_rows=[]; MESH_DIR.mkdir(exist_ok=True)
    for i,row in enumerate(va):
        metrics=direct_metrics(pred_val[i],row,vy[i]); uv_metrics=direct_metrics(vx[i],row,vy[i]); raw_metrics=direct_metrics(vx_fs[i].reshape(468,3),row,vy[i])
        path=MESH_DIR/f"realdenseface-validation-{int(row['subject']):03d}.ply";write_ply(path,pred_val[i],fs_faces)
        val_rows.append({"subject":int(row["subject"]),"candidate":metrics,"uvfacefusionMapped":uv_metrics,
            "rawFaceStudio":raw_metrics,"measurementsCm":measurements(pred_val[i]),"meshPly":str(path.relative_to(DATA))})
    val_summary={}
    for base_name in ("uvfacefusionMapped","rawFaceStudio"):
        val_summary[base_name]={}
        for metric in ("wholeVertexMeanMm","nose12VertexMeanMm","ratioApePercent"):
            a=np.asarray([r["candidate"][metric] for r in val_rows]);b=np.asarray([r[base_name][metric] for r in val_rows])
            val_summary[base_name][metric]={"candidateMean":float(a.mean()),"baselineMean":float(b.mean()),**paired(a,b,20261400+len(val_summary[base_name]))}
    mf=json.loads(MF_RAW.read_text()); ext_rows=[]
    for item in mf["rows"]:
        dataset,sid=item["dataset"],int(item["subject"]); raw=np.asarray(item["rawPositionsCm"],float).reshape(468,3)
        uv_path=DATA/"dense-benchmark/uvfacefusion"/f"{dataset}-all/subjects/{sid}/result.ply"
        uvv,faces=read_ply(uv_path)
        if not np.array_equal(faces,uv_faces):raise ValueError(f"UVFaceFusion topology mismatch {dataset}/{sid}")
        mapped=np.einsum("ij,ijk->ik",bary,uvv[uv_faces[face_ids]])
        from score_3dmdlab_surface import transform_mesh
        stable=np.asarray([33,133,362,263,61,291,152]);mapped=transform_mesh(mapped,mapped[stable],raw[stable])
        model_full=predict(model,mapped.reshape(1,-1),mapped.reshape(1,468,3))[0].reshape(468,3)
        candidate=mapped+selected["alpha"]*g[:,None]*(model_full-mapped)
        root=DATA/dataset;manifest=json.loads((root/"input-manifest.json").read_text());capture=next(r for r in manifest["rows"] if int(r["subject"])==sid)
        marks=json.loads((root/"reference-marks.json").read_text());from score_spiga_ratio import reference
        pts=reference(capture["annotation_photos"],[marks[item["identity"]][p["camera"]] for p in capture["annotation_photos"]])
        target_ratio=float(np.linalg.norm(pts[0]-pts[1])/np.linalg.norm(pts[2]-pts[3]))
        rr=lambda z:float(np.linalg.norm(z[129]-z[358])/np.linalg.norm(z[133]-z[362]))
        path=MESH_DIR/f"{dataset}-{sid}.ply";write_ply(path,candidate,fs_faces)
        ext_rows.append({"dataset":dataset,"subject":sid,"referenceRatio":target_ratio,
            "candidateRatio":rr(candidate),"uvfacefusionRatio":rr(mapped),"rawRatio":rr(raw),
            "candidateApePercent":abs(rr(candidate)/target_ratio-1)*100,
            "uvfacefusionApePercent":abs(rr(mapped)/target_ratio-1)*100,
            "rawApePercent":abs(rr(raw)/target_ratio-1)*100,
            "measurementsCm":measurements(candidate.reshape(-1)),"meshPly":str(path.relative_to(DATA))})
    external={"subjects":len(ext_rows),"rows":ext_rows}
    for name in ("candidate","uvfacefusion","raw"):
        external[name+"RatioMapePercent"]=float(np.mean([r[name+"ApePercent"] for r in ext_rows]))
    for name in ("uvfacefusion","raw"):
        a=np.asarray([r["candidateApePercent"] for r in ext_rows]);b=np.asarray([r[name+"ApePercent"] for r in ext_rows])
        external.setdefault("paired",{})[name]=paired(a,b,20261430+len(external.get("paired",{})))
    result={"hypothesis":"A smooth nose-localized version of the UVFaceFusion-native scan corrector can preserve external nasal surface accuracy while retaining the ratio gain.",
      "trainingSubjects":len(tr),"validationSubjects":len(va),"selection":"Five-fold OOF predictions on RealDenseFace train subjects; fixed rank100/ridge10 corrector. Choose nose error among gates within 0.10 mm of best OOF whole-vertex error. No validation or Multiface tuning.",
      "selected":selected,"wholeFaceToleranceMm":WHOLE_TOL_MM,"allGateScores":configs,
      "validationComparisons":val_summary,"validationRows":val_rows,"multifaceExternal":external,
      "mappingDistance":{"mean":float(map_distance.mean()),"p95":float(np.quantile(map_distance,.95))}}
    OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"selected":selected,"validation":val_summary,"multiface":{k:v for k,v in external.items() if k!="rows"}},indent=2))


if __name__=="__main__":main()
