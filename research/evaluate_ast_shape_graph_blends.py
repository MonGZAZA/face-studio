"""Exploratory fixed blends of the out-of-fold shape and graph corrections."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from train_ast_graph_refiner_cv import score, N

ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / 'research-data'

def main():
    base = {int(r['subject']): r for r in json.loads((DATA / 'five-view-mesh-predictions.json').read_text())['rows']}
    graph = {int(r['subject']): r for r in json.loads((DATA / 'ast-face-graph-refiner-cv.json').read_text())['rows']}
    truth = np.fromfile(DATA / 'ast-face' / 'registered.f32', dtype=np.float32).reshape(-1, N, 3)
    results = []
    for alpha in np.linspace(0, 1, 11):
        rows = []
        for sid, item in graph.items():
            shape = np.asarray(base[sid]['heldOutShapeCorrection'], dtype=np.float32).reshape(N, 3)
            gm = np.asarray(item['graphMesh'], dtype=np.float32).reshape(N, 3)
            rows.append(score((1 - alpha) * shape + alpha * gm, truth[sid]))
        results.append({'graphWeight': float(alpha), 'ratioApePercent': float(np.mean([r['ratioApePercent'] for r in rows])), 'vertexRmseMm': float(np.mean([r['vertexRmseMm'] for r in rows]))})
    output = {'protocol': 'Fixed post-hoc blends of out-of-fold AST shape correction and AST graph refiner; blend weights are exploratory and not nested', 'subjects': len(graph), 'results': results}
    out = DATA / 'ast-shape-graph-blend-exploratory.json'; out.write_text(json.dumps(output, indent=2) + '\n'); print(json.dumps(output, indent=2)); print(out)

if __name__ == '__main__': main()
