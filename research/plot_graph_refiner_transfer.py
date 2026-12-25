"""Plot external transfer of the locked graph refiner."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
x=json.loads((ROOT/'research-data/multiface-graph-refiner-transfer.json').read_text())['datasets']
labels=['Expansion','Holdout','Fresh-v1','Fresh-v2']; base=[x[k]['baselineRatioApePercent'] for k in x]; graph=[x[k]['graphRatioApePercent'] for k in x]
fig,ax=plt.subplots(figsize=(8,4.5)); pos=list(range(len(labels))); w=.35
ax.bar([p-w/2 for p in pos],base,w,label='Fixed Face Studio',color='#23395d'); ax.bar([p+w/2 for p in pos],graph,w,label='Graph-refined selected',color='#c06c36')
ax.set_xticks(pos,labels); ax.set_ylabel('Ratio APE (%)'); ax.set_title('Locked graph-refiner transfer — Multiface (n=2 per cohort)'); ax.legend(frameon=False)
for i,v in enumerate(base): ax.text(i-w/2,v,f'{v:.2f}',ha='center',va='bottom',fontsize=8)
for i,v in enumerate(graph): ax.text(i+w/2,v,f'{v:.2f}',ha='center',va='bottom',fontsize=8)
out=ROOT/'research-output/graph-refiner-multiface-transfer.png'; out.parent.mkdir(exist_ok=True); fig.savefig(out,dpi=180,bbox_inches='tight'); print(out)
