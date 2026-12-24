"""Propagate Pan Shot reference-ratio intervals through the real-adapted head."""
import json
from pathlib import Path
import numpy as np

def main(root=Path('research-data')):
    data=Path(root); adapted=json.loads((data/'real-adapted-correction.json').read_text())['pan_shot_transfer']['rows']; bench=json.loads((data/'pan-shot-final/ratio-results.json').read_text())['subjects']; rng=np.random.default_rng(2719); draws=[]
    for _ in range(50000):
        uv=[]; ad=[]
        for row in adapted:
            ref=bench[str(row['subject'])]['reference']; lo,hi=ref['ratio_interval']; truth=rng.uniform(lo,hi); uv.append(abs(bench[str(row['subject'])]['predictions']['UVFaceFusion + AST-Face calibration']/truth-1)*100); ad.append(abs(row['adapted']/truth-1)*100)
        draws.append((np.mean(ad),np.mean(uv),np.mean(np.asarray(ad)-np.asarray(uv))))
    draws=np.asarray(draws); out={'n_subjects':len(adapted),'uniform_interval_mean_adapted_mape_percent':float(draws[:,0].mean()),'uniform_interval_mean_uv_mape_percent':float(draws[:,1].mean()),'adapted_minus_uv_mean_pp':float(draws[:,2].mean()),'adapted_minus_uv_ci95_pp':np.quantile(draws[:,2],[.025,.975]).tolist()}; (data/'real-adapted-reference-sensitivity.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))

if __name__=='__main__': main()
