"""Check uncertainty of the three-camera Multiface holdout references."""
import json
from pathlib import Path
import numpy as np

from ratio_geometry import dlt


def triangulate(rows, marks, omit=None, offsets=None):
    points = []
    for landmark in range(4):
        observations = []
        for i, (row, mark) in enumerate(zip(rows, marks, strict=True)):
            if i == omit:
                continue
            visible = mark.get("visible", [True] * 4)
            if visible[landmark] is False:
                continue
            p = np.asarray(row["intrinsics"], float) @ np.asarray(row["extrinsics"], float)
            pixel = np.asarray(mark["pixels"][landmark], float)
            if offsets is not None:
                pixel = pixel + offsets[i, landmark]
            observations.append((p, pixel))
        if len(observations) < 2:
            return None
        points.append(dlt(np.stack([x[0] for x in observations]), np.stack([x[1] for x in observations])))
    return np.asarray(points)


def ratio(points):
    return np.linalg.norm(points[0] - points[1]) / np.linalg.norm(points[2] - points[3])


def main():
    root = Path("research-data")
    out = []
    for name in ["multiface-fresh-v2", "multiface-expansion"]:
        dataset = root / name
        manifest = json.loads((dataset / "input-manifest.json").read_text())
        all_marks = json.loads((dataset / "reference-marks.json").read_text())
        for item in manifest["rows"]:
            rows = item["annotation_photos"]
            marks = [all_marks[item["identity"]][r["camera"]] for r in rows]
            full = triangulate(rows, marks)
            loo = [None if triangulate(rows, marks, omit=i) is None else ratio(triangulate(rows, marks, omit=i))
                   for i in range(len(rows))]
            rng = np.random.default_rng(20261219 + item["subject"])
            samples = []
            for _ in range(20000):
                offsets = rng.uniform(-3, 3, size=(len(rows), 4, 2))
                pts = triangulate(rows, marks, offsets=offsets)
                if pts is not None:
                    samples.append(ratio(pts))
            samples = np.asarray(samples)
            valid_loo = [x for x in loo if x is not None]
            record = {"dataset": name, "subject": item["subject"], "ratio": float(ratio(full)),
                      "leave_one_camera_out": loo, "leave_one_out_range": [float(min(valid_loo)), float(max(valid_loo))],
                      "uniform_plus_minus_3px_range": [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))]}
            out.append(record)
            print(record)
    path = root / "multiface-contour-reference-sensitivity.json"
    path.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
