"""Leakage-safe AST-selected blend of UVFaceFusion and robust RTMPose ratios."""
import json
from pathlib import Path
import numpy as np
from ast_label_sensitivity import reference_definitions


def mape(x,y): return float(np.mean(np.abs(np.asarray(x)/np.asarray(y)-1))*100)


def main(root=Path('research-data')):
    data=Path(root); cross=json.loads((data/'cross-dataset-ratios.json').read_text()); labels,_,_,_=reference_definitions(data)
    rt=json.loads((data/'rtmpose-robust-multiview.json').read_text())
    rt_ast={str(r['subject']):r for r in rt.get('ast_rows',[])}
    # The RTMPose evaluator stores AST metrics, so rerun its per-subject rows if needed from the JSON output.
    # Current output has no rows in the compact report, therefore use the cached AST ratio list written below.
    cache=data/'rtmpose-ast-ratios.json'
    if not cache.exists(): raise FileNotFoundError(cache)
    rt_ast=json.loads(cache.read_text())
    uv_values=dict(zip([str(x) for x in cross['ast_face']['subjects']],cross['ast_face']['per_subject']['UVFaceFusion']))
    subjects=sorted(set(uv_values)&set(rt_ast)&set(str(x) for x in labels))
    folds=json.loads((data/'ratio-comparison-exact/results.json').read_text())['folds']
    weights=np.linspace(0,1,21); cv_scores={str(round(float(w),2)):[] for w in weights}
    for fold in folds:
        test=[str(x) for x in fold if str(x) in subjects]; train=[s for s in subjects if s not in test]
        if not test or not train: continue
        ytr=np.array([labels[int(s)] for s in train]); uvtr=np.array([uv_values[s] for s in train]); rttr=np.array([rt_ast[s] for s in train])
        su=float(np.exp(np.median(np.log(ytr/uvtr)))); sr=float(np.exp(np.median(np.log(ytr/rttr))))
        y=np.array([labels[int(s)] for s in test]); u=np.array([uv_values[s]*su for s in test]); r=np.array([rt_ast[s]*sr for s in test])
        for w in weights: cv_scores[str(round(float(w),2))].append(mape(u**w*r**(1-w),y))
    cv_mean={k:float(np.mean(v)) for k,v in cv_scores.items() if v}; chosen=float(max(cv_mean,key=lambda k:-cv_mean[k]))
    y=np.array([labels[int(s)] for s in subjects]); uv=np.array([uv_values[s] for s in subjects]); rr=np.array([rt_ast[s] for s in subjects])
    su=float(np.exp(np.median(np.log(y/uv)))); sr=float(np.exp(np.median(np.log(y/rr))))
    ast_blend=uv**chosen*rr**(1-chosen)*su**chosen*sr**(1-chosen)
    results={'cv_mape_by_weight':cv_mean,'chosen_uv_weight':chosen,
             'ast':{'n':len(subjects),'uv_mape':mape(uv*su,y),'rtmpose_mape':mape(rr*sr,y),'blend_mape':mape(ast_blend,y),'uv_scalar':su,'rtmpose_scalar':sr},'external':{}}
    # external raw ratios
    cohorts={}
    for name,rt_name in (('multiface-fresh-v2','multiface-fresh-v2'),('multiface-expansion','multiface-expansion')):
        contour=json.loads((data/name/'contour-holdout-results-canny.json').read_text())['results']
        uv_by={str(r['subject']):r for r in contour}
        cohorts[name]=[(s,float(uv_by[str(s)]['uvfacefusion']['ratio']),float(uv_by[str(s)]['reference']['ratio']),
                        next(r['robust'] for r in rt['cohorts'][rt_name] if str(r['subject'])==str(s))) for s in [r['subject'] for r in rt['cohorts'][rt_name]]]
    pan=json.loads((data/'pan-shot-final/ratio-results.json').read_text()); pan_rt=json.loads((data/'pan-shot-final/rtmpose-robust-results.json').read_text())
    rtm={str(r['subject']):r['robust'] for r in pan_rt['rows']}; cohorts['pan_shot_final']=[(s,float(e['predictions']['UVFaceFusion']),float(e['reference']['ratio']),rtm[s]) for s,e in pan['subjects'].items() if s in rtm and 'UVFaceFusion' in e['predictions']]
    for name,rows in cohorts.items():
        truth=np.array([r[2] for r in rows]); uvx=np.array([r[1]*su for r in rows]); rtx=np.array([r[3]*sr for r in rows]); blend=uvx**chosen*rtx**(1-chosen)
        results['external'][name]={'n':len(rows),'uv_mape':mape(uvx,truth),'rtmpose_mape':mape(rtx,truth),'blend_mape':mape(blend,truth)}
    (data/'uv-rtmpose-blend.json').write_text(json.dumps(results,indent=2)+'\n'); print(json.dumps(results,indent=2))

if __name__=='__main__': main()
