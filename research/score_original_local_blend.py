"""Select an original/local-UV geometric blend on Multiface, then test Pan Shot."""
import json
from pathlib import Path
import numpy as np


def mape(pred, truth):
    return float(np.mean(np.abs(np.asarray(pred) / np.asarray(truth) - 1)) * 100)


def main(root=Path('research-data')):
    data = Path(root); cross = json.loads((data / 'cross-dataset-ratios.json').read_text()); train=[]
    for name in ('multiface_heldout_cameras', 'multiface_expansion_cameras'):
        for subject, row in cross[name].items():
            rr=row.get('ratio_results', {})
            if 'Original Face Studio' in rr and 'Local UV anchors' in rr:
                train.append((rr['Original Face Studio']['ratio'], rr['Local UV anchors']['ratio'], row['reference']['measurements'][2]))
    fresh = json.loads((data / 'multiface-fresh-v2-local-uv.json').read_text())['samples']
    fresh_v1 = json.loads((data / 'multiface-fresh-v1-local-uv.json').read_text())['samples']
    for row in list(fresh.values()) + list(fresh_v1.values()):
        if 'Original Face Studio' not in row['ratio_results'] or 'Local UV anchors' not in row['ratio_results']:
            continue
        rr = row['ratio_results']; train.append((rr['Original Face Studio']['ratio'], rr['Local UV anchors']['ratio'], row['reference']['measurements'][2]))
    alphas=np.linspace(0,1,21); cv={}
    for a in alphas: cv[str(round(float(a),3))]=mape([(1-a)*o+a*l for o,l,_ in train],[t for _,_,t in train])
    chosen=min(alphas,key=lambda a:cv[str(round(float(a),3))]); pan=json.loads((data/'pan-shot-final/ratio-results.json').read_text())['subjects']; refs=json.loads((data/'pan-shot-final/contour-results.json').read_text())['rows']; truth={str(r['subject']):r['truth_ratio'] for r in refs}; original=[]; local=[]; targets=[]
    for s,row in pan.items():
        if s in truth and 'Local UV nose and spread-camera eyes' in row['predictions']:
            original.append(row['predictions']['Original Face Studio']); local.append(row['predictions']['Local UV nose and spread-camera eyes']); targets.append(truth[s])
    blend=[(1-chosen)*o+chosen*l for o,l in zip(original,local)]; rng=np.random.default_rng(2719); draws=[]
    for _ in range(50000):
        diff=[]
        for s,p,o in zip([s for s in pan if s in truth and 'Local UV nose and spread-camera eyes' in pan[s]['predictions']],blend,original):
            lo,hi=pan[s]['reference']['ratio_interval']; t=rng.uniform(lo,hi); diff.append(abs(p/t-1)*100-abs(o/t-1)*100)
        draws.append(np.mean(diff))
    out={'training_subjects':len(train),'chosen_local_weight':float(chosen),'training_cv_mape_by_weight':cv,'pan_subjects':len(targets),'pan_original_mape_percent':mape(original,targets),'pan_local_uv_mape_percent':mape(local,targets),'pan_blend_mape_percent':mape(blend,targets),'pan_absolute_improvement_pp':mape(blend,targets)-mape(original,targets),'reference_interval_blend_minus_original_mean_pp':float(np.mean(draws)),'reference_interval_ci95_pp':np.quantile(draws,[.025,.975]).tolist()}; (data/'original-local-blend.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))


if __name__ == '__main__': main()
