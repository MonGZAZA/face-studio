"""Verify that each cached five-view bundle matches its calibrated camera order."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATA = Path("research-data")
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
CAMERAS = DATA / "RealDenseFace-Ava256" / "metadata" / "cameras.json"
OUTPUT = DATA / "skullptor-normal-estimator" / "camera-view-order-audit.json"


def main() -> None:
    target_sets = json.loads(TARGETS.read_text(encoding="utf-8"))["datasets"]
    camera_db = json.loads(CAMERAS.read_text(encoding="utf-8"))
    results = {}
    for split, prefix, reference_name in (
        ("train", "atrain", "realdenseface-av256-train/reference-ratios.json"),
        ("validation", "zvalidation", "realdenseface-av256-validation/reference-ratios.json"),
    ):
        refs = json.loads((DATA / reference_name).read_text(encoding="utf-8"))["subjects"]
        errors, missing, mismatched = [], [], []
        for target in target_sets[split]["rows"]:
            subject = int(target["subject"])
            ref = refs[str(subject)]
            camera_ids = (ref["camera_ids"] if "camera_ids" in ref else
                          [view["camera_id"] for view in ref["camera_views"]])
            path = DATA / "skullptor-realdenseface" / f"{prefix}-{subject}" / "neutral" / "camera_params.npy"
            matrices = np.load(path, allow_pickle=True).item()["mvs"]
            if len(camera_ids) != len(matrices):
                mismatched.append({"subject": subject, "cameraCount": len(camera_ids), "matrixCount": len(matrices)})
                continue
            subject_errors = []
            for view, camera_id in enumerate(camera_ids):
                metadata = camera_db.get(ref["source_subject"], {}).get(str(camera_id))
                if metadata is None:
                    missing.append({"subject": subject, "view": view, "cameraId": str(camera_id)})
                    continue
                error = float(np.max(np.abs(matrices[view, :3, :3] - np.asarray(metadata["R"], dtype=np.float32))))
                subject_errors.append(error)
                errors.append(error)
            if subject_errors and max(subject_errors) > 1e-5:
                mismatched.append({"subject": subject, "maxRotationAbsError": max(subject_errors)})
        results[split] = {"subjects": len(target_sets[split]["rows"]), "viewPairsChecked": len(errors),
                          "maxRotationAbsoluteError": max(errors, default=None),
                          "meanRotationAbsoluteError": float(np.mean(errors)) if errors else None,
                          "missingCameraMetadata": missing, "mismatches": mismatched}
    output = {"protocol": "compare each cached five-view camera_params.npy rotation with the same-index calibrated cameras.json R selected by the released reference-ratios camera ID list",
              "tolerance": 1e-5, "splits": results,
              "pass": all(not result["missingCameraMetadata"] and not result["mismatches"]
                          and result["viewPairsChecked"] == result["subjects"] * 5
                          for result in results.values())}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
