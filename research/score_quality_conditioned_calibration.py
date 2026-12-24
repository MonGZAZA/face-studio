"""Test a leakage-safe quality-conditioned ratio calibration.

The model is fitted only on AST-Face and predicts the multiplicative correction
to the frozen UVFaceFusion ratio from that ratio and five-view camera residuals.
External cohorts are used only after the model is frozen.
"""
import json
from pathlib import Path
import numpy as np
from ast_label_sensitivity import reference_definitions


def features(raw, residuals):
    x = np.asarray(residuals, dtype=float)
    return np.array([np.log(max(float(raw), 1e-8)), x.mean(), x.std(), x.max(), x.min()])


def fit(x, y, lam):
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1.
    z = (x - mean) / scale
    design = np.c_[np.ones(len(z)), z]
    penalty = np.diag([0.] + [lam] * z.shape[1])
    beta = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return mean, scale, beta


def predict(model, x):
    mean, scale, beta = model
    return np.c_[np.ones(len(x)), (x - mean) / scale] @ beta


def mape(pred, truth):
    return float(np.mean(np.abs(pred / truth - 1)) * 100)


def main(root=Path('research-data')):
    data = Path(root)
    cross = json.loads((data / 'cross-dataset-ratios.json').read_text())
    ast = cross['ast_face']; subjects = [str(x) for x in ast['subjects']]
    diagnostics = ast['diagnostics']; raw_values = dict(zip(subjects, ast['per_subject']['UVFaceFusion']))
    labels, _, _, _ = reference_definitions(data)
    target_map = {str(k): float(labels[k]) for k in ast['subjects']}
    x_ast = np.array([features(raw_values[s], diagnostics[s]['camera_median_residual_512_px']) for s in subjects])
    y_ast = np.array([np.log(target_map[s] / raw_values[s]) for s in subjects])

    # Use the existing fixed five-fold split and choose lambda only from AST folds.
    folds = json.loads((data / 'ratio-comparison-exact/results.json').read_text())['folds']
    lambdas = (0.01, 0.1, 1., 10.)
    cv = {}
    for lam in lambdas:
        errors=[]
        for fold in folds:
            test = np.array([str(i) in {str(x) for x in fold} for i in subjects])
            model = fit(x_ast[~test], y_ast[~test], lam)
            pred = np.exp(predict(model, x_ast[test])) * np.array([raw_values[s] for s in np.array(subjects)[test]])
            errors.extend(np.abs(pred / np.array([target_map[s] for s in np.array(subjects)[test]]) - 1))
        cv[str(lam)] = float(np.mean(errors) * 100)
    chosen = min(lambdas, key=lambda l: cv[str(l)])
    full_model = fit(x_ast, y_ast, chosen)
    ast_pred = np.exp(predict(full_model, x_ast)) * np.array([raw_values[s] for s in subjects])
    ast_scalar = float(np.exp(np.median(y_ast)))

    cohorts = {}
    for cohort in ('multiface_heldout_cameras', 'multiface_expansion_cameras'):
        rows=[]
        for s, entry in cross[cohort].items():
            raw=float(entry['ratio_results']['UVFaceFusion']['ratio'])
            truth=float(entry['reference']['measurements'][2])
            residuals=entry['camera_diagnostics']['camera_median_residual_512_px']
            rows.append((s, raw, truth, features(raw, residuals)))
        cohorts[cohort] = rows

    pan_file = data / 'pan-shot-final/ratio-results.json'
    pan_contour = data / 'pan-shot-final/contour-results.json'
    pan_rows=[]
    if pan_file.exists() and pan_contour.exists():
        ratio = json.loads(pan_file.read_text()); contour=json.loads(pan_contour.read_text())
        by_subject={str(r['subject']):r for r in contour['rows']}
        for s, entry in ratio['subjects'].items():
            if 'UVFaceFusion' not in entry['predictions'] or s not in by_subject: continue
            row=by_subject[s]
            pan_rows.append((s,float(entry['predictions']['UVFaceFusion']),float(entry['reference']['ratio']),
                             features(entry['predictions']['UVFaceFusion'],row['camera_residual'])))
        cohorts['pan_shot_final']=pan_rows

    results={'lambda_cv_mape_percent':cv,'chosen_lambda':chosen,
             'ast':{'n':len(subjects),'raw_mape_percent':mape(np.array([raw_values[s] for s in subjects]),np.array([target_map[s] for s in subjects])),
                    'scalar_mape_percent':mape(np.array([raw_values[s]*ast_scalar for s in subjects]),np.array([target_map[s] for s in subjects])),
                    'quality_mape_percent':mape(ast_pred,np.array([target_map[s] for s in subjects]))},
             'external':{}}
    for cohort, rows in cohorts.items():
        raw=np.array([r[1] for r in rows]); truth=np.array([r[2] for r in rows]); xx=np.array([r[3] for r in rows])
        quality=raw*np.exp(predict(full_model,xx)); scalar=raw*ast_scalar
        results['external'][cohort]={'n':len(rows),'raw_mape_percent':mape(raw,truth),
            'scalar_mape_percent':mape(scalar,truth),'quality_mape_percent':mape(quality,truth),
            'rows':[{'subject':r[0],'raw':r[1],'truth':r[2],'quality':float(q),'scalar':float(s)} for r,q,s in zip(rows,quality,scalar)]}
    out=data/'quality-conditioned-calibration.json'; out.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))

if __name__ == '__main__': main()
