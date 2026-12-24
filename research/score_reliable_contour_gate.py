"""Evaluate a fixed contour-support gate without fitting on the scored cohort."""
import json
from pathlib import Path
import numpy as np


def load(root, name):
    return json.loads((root / name / "contour-holdout-results-canny.json").read_text())["results"]


def score(rows, threshold):
    errors = []
    decisions = []
    for row in rows:
        support = sum(x[2] for x in row["contour"]["diagnostics"]["active_view_sides"])
        use_contour = support >= threshold
        key = "contour" if use_contour else "uvfacefusion"
        error = row["calibrated_ratio_error_percent"][key]
        errors.append(error)
        decisions.append({"subject": row["subject"], "support": support, "used": use_contour, "error": error})
    return float(np.mean(errors)), decisions


def main(root=Path("research-data"), threshold=40):
    root = Path(root)
    cohorts = {name: load(root, name) for name in ("multiface-fresh-v2", "multiface-expansion")}
    output = {"support_threshold": threshold, "cohorts": {}}
    for name, rows in cohorts.items():
        mape, decisions = score(rows, threshold)
        output["cohorts"][name] = {"mape_percent": mape, "decisions": decisions}
        print(name, f"MAPE {mape:.3f}%", decisions)
    for train, test in (("multiface-expansion", "multiface-fresh-v2"),
                        ("multiface-fresh-v2", "multiface-expansion")):
        mape, decisions = score(cohorts[test], threshold)
        output.setdefault("cross_cohort", []).append({"train_cohort": train, "test_cohort": test,
                                                        "mape_percent": mape, "decisions": decisions})
    path = root / "reliable-contour-gate.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    all_errors = [d["error"] for c in output["cohorts"].values() for d in c["decisions"]]
    print("combined MAPE", f"{np.mean(all_errors):.3f}%")


if __name__ == "__main__":
    main()
