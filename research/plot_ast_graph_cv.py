"""Plot the AST-Face graph CV against the principal ratio competitors."""
from pathlib import Path
import json
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / 'research-data'; OUT = ROOT / 'research-output'; OUT.mkdir(exist_ok=True)

def main():
    cv = json.loads((DATA / 'ast-face-graph-refiner-cv.json').read_text())
    labels = ['Raw\nFace Studio', 'Graph\n7-fold CV', 'Shape\ncorrection', 'UVFaceFusion\nraw', 'UVFaceFusion\ncalibrated']
    values = [cv['raw']['ratioApePercent'], cv['graphRefined']['ratioApePercent'], 4.201876003217327, 6.5654, 3.211469872287411]
    colors = ['#8b95a5', '#2f80ed', '#27ae60', '#f2994a', '#9b51e0']
    fig, ax = plt.subplots(figsize=(9, 5.2)); bars = ax.bar(labels, values, color=colors, width=.68)
    ax.set_ylabel('Ratio APE (%)'); ax.set_title('AST-Face five-photo ratio benchmark (96 complete sets)')
    ax.grid(axis='y', alpha=.25); ax.set_axisbelow(True); ax.set_ylim(0, max(values) * 1.22)
    for bar, value in zip(bars, values): ax.text(bar.get_x() + bar.get_width() / 2, value + .25, f'{value:.2f}%', ha='center', va='bottom', fontsize=10)
    fig.tight_layout(); path = OUT / 'ast-graph-cv-comparison.png'; fig.savefig(path, dpi=180); print(path)

if __name__ == '__main__': main()
