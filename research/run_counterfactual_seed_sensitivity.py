"""Repeat the locked global utility selector over five fixed training seeds."""
import json
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from train_counterfactual_view_selector import DATA, TARGETS, TRAIN, VALID, TRAIN_LM, VALID_LM, build_rows, select_and_score

def main():
    targets = json.loads(TARGETS.read_text()); trt = {str(r['subject']): r for r in targets['datasets']['train']['rows']}; vat = {str(r['subject']): r for r in targets['datasets']['validation']['rows']}
    trlm = {(int(r['subject']), int(r['view'])): r for r in json.loads(TRAIN_LM.read_text())['rows'] if r['detected']}; valm = {(int(r['subject']), int(r['view'])): r for r in json.loads(VALID_LM.read_text())['rows'] if r['detected']}
    tx, tyr, _, tg, ti, _ = build_rows(json.loads(TRAIN.read_text()), trt, trlm); vx, vyr, _, vg, vi, _ = build_rows(json.loads(VALID.read_text()), vat, valm)
    base = {sid: next(i for i, (g, cid) in enumerate(zip(vg, vi)) if g == sid and cid == 'baseline') for sid in set(vg)}
    rows = []
    for seed in (20261218, 20261219, 20261220, 20261221, 20261222):
        model = ExtraTreesRegressor(n_estimators=350, min_samples_leaf=8, max_features=.8, random_state=seed, n_jobs=-1)
        model.fit(tx, tyr); selected = select_and_score(model.predict(vx), vyr, vg, vi)
        chosen = np.asarray([vyr[i] for i in selected.values()]); reference = np.asarray([vyr[i] for i in base.values()])
        rows.append({'seed': seed, 'ratioApePercent': float(chosen.mean()), 'gainPp': float(reference.mean() - chosen.mean()), 'subjectsImproved': int(np.sum(chosen < reference))})
    out = {'protocol': 'Five fixed ExtraTrees seeds; same train/validation split and locked target-free features', 'runs': rows, 'meanRatioApePercent': float(np.mean([r['ratioApePercent'] for r in rows])), 'sdRatioApePercent': float(np.std([r['ratioApePercent'] for r in rows], ddof=1))}
    path = DATA / 'realdenseface-counterfactual-selector-seed-sensitivity.json'; path.write_text(json.dumps(out, indent=2) + '\n'); print(json.dumps(out, indent=2)); print(path)

if __name__ == '__main__': main()
