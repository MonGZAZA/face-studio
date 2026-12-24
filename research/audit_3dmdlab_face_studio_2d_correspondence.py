from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
MANIFEST = DATA / "3dmdlab-real" / "input-manifest.json"
DETECTIONS = DATA / "3dmdlab-face-studio-landmarks.json"
OUTPUT = DATA / "3dmdlab-face-studio-2d-correspondence-audit.json"
# Approximate mapping used by the existing scan-landmark diagnostic.
MAPPING = [
    ("bridgeRoot", 27, 168), ("pronasaleTip", 30, 4),
    ("subnasale", 33, 2), ("alarEndpointA", 31, 75),
    ("alarEndpointB", 35, 305), ("innerCanthusA", 39, 133),
    ("innerCanthusB", 42, 362),
]


def read_pts(path: Path) -> np.ndarray:
    body = path.read_text(encoding="utf-8").split("{", 1)[1].split("}", 1)[0]
    p = np.asarray([[float(v) for v in line.split()] for line in body.splitlines() if line.strip()], dtype=np.float64)
    if p.shape != (68, 2) or not np.isfinite(p).all():
        raise ValueError(f"Expected 68 finite landmarks in {path}")
    return p


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    detections = json.loads(DETECTIONS.read_text(encoding="utf-8"))
    detected = {(int(r["subject"]), int(r["view"])): r for r in detections["rows"]}
    rows = []
    for subject_row in manifest["rows"]:
        subject = int(subject_row["subject"])
        for photo in subject_row["photos"]:
            view = int(photo["view"])
            anno = read_pts(DATA / "3dmdlab-real" / photo["source_landmarks"])
            det = detected[(subject, view)]
            pred = np.asarray(det["landmarks"], dtype=np.float64)[:468, :2] * [det["width"], det["height"]]
            targets = {}
            for name, i68, i468 in MAPPING:
                errors = np.linalg.norm(pred - anno[i68], axis=1)
                targets[name] = {"ibug68Index": i68, "mappedFaceStudio468Index": i468,
                                 "mappedErrorPx": float(errors[i468]),
                                 "nearestFaceStudio468Index": int(np.argmin(errors)),
                                 "nearestErrorPx": float(errors.min())}
            rows.append({"subject": subject, "view": view, "imageWidth": int(det["width"]),
                         "imageHeight": int(det["height"]), "targets": targets})
    summaries = {}
    for name, i68, i468 in MAPPING:
        subset = [r["targets"][name] for r in rows]
        base = np.asarray([r["mappedErrorPx"] for r in subset])
        chosen, heldout_base, heldout_selected = [], [], []
        for subject in sorted({r["subject"] for r in rows}):
            train = [r for r in rows if r["subject"] != subject]
            test = [r for r in rows if r["subject"] == subject]
            scores = np.zeros(468, dtype=np.float64)
            for r in train:
                d = detected[(r["subject"], r["view"])]
                p = np.asarray(d["landmarks"], dtype=np.float64)[:468, :2] * [d["width"], d["height"]]
                ann = read_pts(DATA / "3dmdlab-real" / next(
                    p0["source_landmarks"] for sr in manifest["rows"] if int(sr["subject"]) == r["subject"]
                    for p0 in sr["photos"] if int(p0["view"]) == r["view"]))
                scores += np.linalg.norm(p - ann[i68], axis=1)
            candidate = int(np.argmin(scores / len(train)))
            chosen.append(candidate)
            for r in test:
                d = detected[(r["subject"], r["view"])]
                p = np.asarray(d["landmarks"], dtype=np.float64)[:468, :2] * [d["width"], d["height"]]
                ann = read_pts(DATA / "3dmdlab-real" / next(
                    p0["source_landmarks"] for sr in manifest["rows"] if int(sr["subject"]) == r["subject"]
                    for p0 in sr["photos"] if int(p0["view"]) == r["view"]))
                heldout_base.append(float(np.linalg.norm(ann[i68] - p[i468])))
                heldout_selected.append(float(np.linalg.norm(ann[i68] - p[candidate])))
        summaries[name] = {
            "ibug68Index": i68, "existingMappedFaceStudio468Index": i468,
            "existingMappingMeanPx": float(base.mean()), "existingMappingMedianPx": float(np.median(base)),
            "existingMappingP90Px": float(np.percentile(base, 90)),
            "perSubjectHeldoutSelectedIndices": chosen,
            "subjectHeldoutMappingMeanPx": float(np.mean(heldout_base)),
            "subjectHeldoutSelectedMeanPx": float(np.mean(heldout_selected)),
            "subjectHeldoutSelectedMedianPx": float(np.median(heldout_selected)),
        }
    report = {"method": "image-space comparison of official iBUG 68 annotations with Face Studio 468 image landmarks",
              "scanUsage": "No scan mesh, scan landmark, or scan geometry was loaded.",
              "independentSubjects": len({r["subject"] for r in rows}), "views": len(rows),
              "limitations": ["Image annotation disagreement is not a validated 3D vertex correspondence.",
                              "Subject-held-out nearest-vertex selection is exploratory at four subjects and must not replace anatomical correspondence without external validation.",
                              "This audit does not alter existing surface or scan-derived alar-width/IWD scores."],
              "summaries": summaries, "perView": rows}
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "subjects": report["independentSubjects"], "views": report["views"],
                      "summaries": summaries}, indent=2))


if __name__ == "__main__":
    main()
