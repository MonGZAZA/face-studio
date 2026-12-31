#!/usr/bin/env python3
"""Post-hoc, descriptive audit of the completed M13 RDF one-shot only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/"artifacts/agent2_meaningful/m13_rdf232_one_shot_result.json"
OUT=ROOT/"artifacts/agent2_meaningful/m13_rdf_fit_failure_diagnostic.json"


def main():
    raw=SOURCE.read_bytes(); x=json.loads(raw); rows=x["perSubject"]
    k=np.asarray([r["jointRadialK1"] for r in rows],dtype=np.float64)
    rms=np.asarray([r["jointFitRmsPx"] for r in rows],dtype=np.float64)
    focal=np.asarray([r["jointRadialFocalMm"] for r in rows],dtype=np.float64)
    delta=np.asarray([r["exactScanRmsMm"]["m13_joint_radial"]-
                      r["exactScanRmsMm"]["m13_pinhole_ray_fusion"] for r in rows],dtype=np.float64)
    result={"status":"COMPLETE","type":"post_hoc_descriptive_diagnostic",
        "source":"artifacts/agent2_meaningful/m13_rdf232_one_shot_result.json",
        "sourceSha256":hashlib.sha256(raw).hexdigest(),"subjects":len(rows),
        "noRefitOrRetuning":True,"noAdditionalRdfQuery":True,
        "m13SyntheticStressK1Range":[-0.18,0.18],
        "estimatedK1":{"mean":float(k.mean()),"median":float(np.median(k)),
            "min":float(k.min()),"max":float(k.max()),
            "outsideSyntheticStressRangeCount":int(np.sum((k<-.18)|(k>.18))),
            "negativeCount":int(np.sum(k<0)),"positiveCount":int(np.sum(k>0))},
        "jointFitRmsPx":{"mean":float(rms.mean()),"median":float(np.median(rms)),
            "quantiles10_90":[float(q) for q in np.quantile(rms,[.1,.9])],
            "min":float(rms.min()),"max":float(rms.max()),
            "reportedConvergedCount":int(sum(r["jointFitSuccess"] for r in rows))},
        "focalMm":{"atLowerBound22Count":int(np.sum(np.isclose(focal,22.,atol=1e-8))),
            "atUpperBound85Count":int(np.sum(np.isclose(focal,85.,atol=1e-8)))},
        "pairedCandidateMinusPinholeScanRmsMm":{"mean":float(delta.mean()),
            "median":float(np.median(delta)),"sd":float(delta.std(ddof=1)),
            "improvedCount":int(np.sum(delta<0)),
            "quantiles":[float(q) for q in np.quantile(delta,[0,.1,.25,.5,.75,.9,1])],
            "pearsonK1VsDelta":float(np.corrcoef(k,delta)[0,1]),
            "pearsonAbsK1VsDelta":float(np.corrcoef(np.abs(k),delta)[0,1])},
        "interpretationBoundary":"The optimizer's radial parameters are far outside the synthetic stress range and reprojection residuals remain large; this is evidence of failed model fit/identifiability on this cached cohort, not an estimate of physical RDF lens distortion or a causal explanation of scan error."}
    OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__": main()
