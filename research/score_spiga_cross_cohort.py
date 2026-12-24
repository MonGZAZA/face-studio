"""Leave-one-cohort-out calibration for the SPIGA five-view ratio."""
import json
from pathlib import Path
import numpy as np


def main(root=Path("research-data")):
    cohorts = {}
    for name in ("multiface-fresh-v2", "multiface-expansion"):
        cohorts[name] = json.loads((root / name / "spiga-ratio-results.json").read_text())["results"]
    output = []
    for train, test in (("multiface-expansion", "multiface-fresh-v2"),
                        ("multiface-fresh-v2", "multiface-expansion")):
        scalar = float(np.median([r["reference"]["ratio"] / r["spiga"]["ratio"] for r in cohorts[train]]))
        errors = []
        for row in cohorts[test]:
            error = abs(scalar * row["spiga"]["ratio"] / row["reference"]["ratio"] - 1) * 100
            errors.append(error)
            print(train, "->", test, row["subject"], f"{error:.3f}%")
        output.append({"train_cohort": train, "test_cohort": test, "scalar": scalar,
                       "test_errors_percent": errors, "test_mape_percent": float(np.mean(errors))})
    path = root / "spiga-cross-cohort-calibration.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print("combined MAPE", f"{np.mean([x for r in output for x in r['test_errors_percent']]):.3f}%")


if __name__ == "__main__":
    main()
