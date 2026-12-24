"""Plot the latest Pan Shot method comparison and uncertainty intervals."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(root=Path('research-data')):
    data=Path(root); results=json.loads((data/'pan-shot-final/ratio-results.json').read_text()); methods=results['comparisons_vs_calibrated_uv']
    labels=['Original Face Studio','UVFaceFusion + AST-Face calibration','Local UV anchors + AST-Face calibration','Local UV anchors with mesh prior + AST-Face calibration','Mixed-domain correction']
    values=[methods['Original Face Studio']['method']['mape'],methods['UVFaceFusion + AST-Face calibration']['method']['mape'],methods['Local UV anchors + AST-Face calibration']['method']['mape'],methods['Local UV anchors with mesh prior + AST-Face calibration']['method']['mape'],json.loads((data/'mixed-domain-correction.json').read_text())['pan_mape_percent']]
    blend=json.loads((data/'fair-local-blend.json').read_text()); labels.append('Original + exact local-nose/spread-eye'); values.append(blend['pan_blend_mape_percent'])
    fig,ax=plt.subplots(figsize=(10.5,5.2),layout='constrained'); colors=['#1f6f8b','#8c9aa5','#c86b4a','#c86b4a','#8064a2','#2b8c5a']; bars=ax.barh(labels[::-1],values[::-1],color=colors[::-1]); ax.set_xlabel('MAPE (%)'); ax.set_title('Pan Shot final: frozen five-photo ratio methods (n=9)'); ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True)
    for bar,value in zip(bars,values[::-1]): ax.text(value+.25,bar.get_y()+bar.get_height()/2,f'{value:.2f}%',va='center',fontsize=9)
    ax.set_xlim(0,max(values)+5); fig.savefig(data/'latest-pan-shot-comparison.png',dpi=180)


if __name__=='__main__': main()
