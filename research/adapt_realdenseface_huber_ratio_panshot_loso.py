"""Nested subject-held-out Pan Shot calibration of the frozen Huber ratio head.

The frozen model is trained on RealDenseFace. For each outer Pan Shot subject,
an offset shrinkage rule is selected using only the other eight Pan Shot
subjects via inner leave-one-subject-out CV. References are noisy triangulated
measurements with broad intervals, so this is a nominal-label adaptation
diagnostic, not evidence of scan-accurate performance.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
INPUT=ROOT/"research-data"/"pan-shot-final"/"realdenseface-huber-ratio-transfer.json"
OUTPUT=ROOT/"research-data"/"pan-shot-final"/"realdenseface-huber-ratio-adaptation-loso.json"
LAMBDAS=(0.,.25,.5,.75,1.)
def mape(pred,truth):return abs(pred/truth-1)*100
def bias(residuals,stat):return float(np.mean(residuals) if stat=="mean" else np.median(residuals))
def interval_delta_bounds(base,frozen_gain,adapted_gain,lo,hi):
 frozen=base*np.exp(frozen_gain);adapted=base*np.exp(adapted_gain)
 points=[lo,hi]+[x for x in (frozen,adapted) if lo<=x<=hi]
 values=[(mape(adapted,x)-mape(frozen,x)) for x in points]
 return float(min(values)),float(max(values))
def main():
 rows=json.loads(INPUT.read_text(encoding="utf-8"))["rows"]
 base=np.asarray([r["baselineRatio"] for r in rows]);gain=np.asarray([r["candidateLogGain"] for r in rows]);truth=np.asarray([r["referenceRatio"] for r in rows])
 frozen_error=np.abs(base*np.exp(gain)/truth-1)*100;adapted_gain=np.zeros(len(rows));decisions=[]
 for outer in range(len(rows)):
  train=np.asarray([i for i in range(len(rows)) if i!=outer]);choices=[]
  for stat in ("mean","median"):
   for shrink in LAMBDAS:
    inner=[]
    for valid in train:
     fit_indices=train[train!=valid]
     residual=np.log(truth[fit_indices]/(base[fit_indices]*np.exp(gain[fit_indices])))
     offset=bias(residual,stat)
     inner.append(mape(base[valid]*np.exp(gain[valid]+shrink*offset),truth[valid]))
    choices.append((float(np.mean(inner)),stat,shrink))
  inner_score,stat,shrink=min(choices)
  residual=np.log(truth[train]/(base[train]*np.exp(gain[train])))
  offset=bias(residual,stat);adapted_gain[outer]=gain[outer]+shrink*offset
  decisions.append({"outerSubject":int(rows[outer]["subject"]),"innerSelectedStatistic":stat,"innerSelectedShrinkage":shrink,
                    "innerMapePercent":inner_score,"adaptationOffsetLogRatio":offset})
 adapted_error=np.abs(base*np.exp(adapted_gain)/truth-1)*100;delta=adapted_error-frozen_error
 rng=np.random.default_rng(20261229);draws=delta[rng.integers(0,len(delta),(50000,len(delta)))].mean(axis=1)
 bounds=[interval_delta_bounds(base[i],gain[i],adapted_gain[i],*map(float,rows[i]["referenceInterval"])) for i in range(len(rows))]
 result={"method":"nested leave-one-subject-out shared log-ratio offset calibration; each outer fit uses the other eight Pan Shot references","frozenModel":"RealDenseFace Huber direct-ratio ridge; no Pan Shot labels in original training","subjects":len(rows),"reference":"Pan Shot Kinect-derived triangulated ratios; broad uncertainty intervals",
  "baselineMapePercent":float(np.mean([r["baselineApePercent"] for r in rows])),"frozenMapePercent":float(frozen_error.mean()),"adaptedMapePercent":float(adapted_error.mean()),
  "adaptedMinusFrozenMapePercent":float(delta.mean()),"pairedSubjectBootstrap95":[float(x) for x in np.quantile(draws,[.025,.975])],"subjectsImprovedVsFrozen":int((delta<0).sum()),"subjectsWorsenedVsFrozen":int((delta>0).sum()),
  "meanIntervalAllowedDeltaBounds":[float(np.mean([b[0] for b in bounds])),float(np.mean([b[1] for b in bounds]))],"outerDecisions":decisions,
  "rows":[{"subject":int(r["subject"]),"baselineApePercent":float(r["baselineApePercent"]),"frozenApePercent":float(frozen_error[i]),"adaptedApePercent":float(adapted_error[i]),"referenceInterval":r["referenceInterval"],"intervalAllowedDeltaBounds":bounds[i]} for i,r in enumerate(rows)]}
 OUTPUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
 print(json.dumps({k:v for k,v in result.items() if k not in ("rows","outerDecisions")},indent=2))
if __name__=="__main__":main()
