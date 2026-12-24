"""Compare the existing Face Studio five-view reconstruction settings on Pan Shot."""
import json
from pathlib import Path
import numpy as np


def main(root=Path('research-data')):
    data=Path(root); rows=json.loads((data/'pan-shot-final/face-studio-production.json').read_text())['rows']; refs={str(r['subject']):r['truth_ratio'] for r in json.loads((data/'pan-shot-final/contour-results.json').read_text())['rows']}; report=json.loads((data/'pan-shot-final/ratio-results.json').read_text())['subjects']; settings=['Single upload','Five views, photo settings','Five views, scan settings']; out={}
    for setting in settings:
        values=[]; truth=[]; draws=[]
        for r in rows:
            s=str(r['subject'])
            if s not in refs or setting not in r['estimates']: continue
            values.append(r['estimates'][setting]['ratio']); truth.append(refs[s])
        values=np.asarray(values); truth=np.asarray(truth); out[setting]={'n':len(values),'mape_percent':float(np.mean(abs(values/truth-1))*100)}
    hash_matches=sum(1 for r in rows if str(r['subject']) in report and r['sha256']==report[str(r['subject'])]['photo_sha256']); rng=np.random.default_rng(2719); eligible=[r for r in rows if str(r['subject']) in refs and 'Five views, photo settings' in r['estimates'] and str(r['subject']) in report]
    for _ in range(50000):
        diff=[]
        for r in eligible:
            s=str(r['subject']); lo,hi=report[s]['reference']['ratio_interval']; t=rng.uniform(lo,hi); photo=r['estimates']['Five views, photo settings']['ratio']; original=report[s]['predictions']['Original Face Studio']; diff.append(abs(photo/t-1)*100-abs(original/t-1)*100)
        draws.append(np.mean(diff))
    out['photo_settings_vs_original']={'mean_difference_pp':float(np.mean(draws)),'ci95_pp':np.quantile(draws,[.025,.975]).tolist(),'n':len(eligible),'photo_hash_matches':hash_matches}; (data/'pan-production-settings.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))


if __name__=='__main__': main()
