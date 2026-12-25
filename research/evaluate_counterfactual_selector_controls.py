"""Evaluate simple target-free controls against the learned selector."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from train_counterfactual_view_selector import mesh_ratio

ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / "research-data"
ANCHORS = np.asarray([129, 358, 133, 362], dtype=int)

def score(doc, refs):
    rows = []
    for subject in doc["rows"] if "rows" in doc else doc["datasets"]["validation"]["rows"]:
        sid = str(subject["subject"])
        truth = float(refs[sid]) if sid in refs else float(subject["referenceRatio"])
        candidates = []
        for c in subject["predictions"]:
            v = np.asarray(c["positionsCm"], float).reshape(-1, 3)
            pred = mesh_ratio(v)
            candidates.append({"id": c["id"], "ape": abs(pred / truth - 1) * 100,
                               "residual": float(c.get("meanResidualCm", 1e9))})
        base = next(c for c in candidates if c["id"] == "baseline")
        choices = {"baseline": base, "residual_only": min(candidates, key=lambda c: c["residual"])}
        # Chance-level control: expected APE of uniformly choosing one candidate.
        choices["random_expected"] = {"id": "uniform_mean", "ape": float(np.mean([c["ape"] for c in candidates]))}
        rows.append({"subject": sid, **{k: {"id": v["id"], "ape": v["ape"]} for k, v in choices.items()}})
    out = {}
    for method in ("baseline", "residual_only", "random_expected"):
        vals = np.asarray([r[method]["ape"] for r in rows]); out[method] = {"meanApePercent": float(vals.mean()), "subjects": len(vals)}
    out["rows"] = rows
    return out

def main():
    docs = {
        "realdenseface-validation": (DATA / "realdenseface-validation-alternative-five.json", None),
        "multiface-expansion": (DATA / "multiface-expansion/counterfactual-five.json", "multiface-expansion"),
        "multiface-holdout": (DATA / "multiface-holdout/counterfactual-five.json", "multiface-holdout"),
        "multiface-fresh-v1": (DATA / "multiface-fresh-v1/counterfactual-five.json", "multiface-fresh-v1"),
        "multiface-fresh-v2": (DATA / "multiface-fresh-v2/counterfactual-five.json", "multiface-fresh-v2"),
    }
    report = {"protocol": "All controls use only target-free candidate residuals or a fixed seed; reference ratios are used only for scoring.", "datasets": {}}
    cross = json.loads((DATA / "cross-dataset-ratios.json").read_text())
    for name, (path, external) in docs.items():
        doc = json.loads(path.read_text())
        if external in ("multiface-expansion", "multiface-holdout"):
            key = "multiface_heldout_cameras" if external == "multiface-holdout" else "multiface_expansion_cameras"
            refs = {str(k): v["reference"]["measurements"][2] for k, v in cross[key].items()}
        elif external:
            refs = {str(r["subject"]): r["reference"]["ratio"] for r in json.loads((DATA / external / "reference-ratios.json").read_text())["rows"]}
        else: refs = {}
        report["datasets"][name] = score(doc, refs)
    out = DATA / "counterfactual-selector-control-results.json"; out.write_text(json.dumps(report, indent=2) + "\n")
    for name, d in report["datasets"].items(): print(name, {k: v["meanApePercent"] for k, v in d.items() if k != "rows"})
    print(out)

if __name__ == "__main__": main()
