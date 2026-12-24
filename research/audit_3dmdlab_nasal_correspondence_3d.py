from __future__ import annotations
import json
import itertools
import pickle
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
MANIFEST = DATA / "3dmdlab-real" / "input-manifest.json"
MESHES = DATA / "3dmdlab-face-studio-meshes.json"
INDEX_FILE = ROOT / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl"
OUTPUT = DATA / "3dmdlab-nasal-correspondence-3d-validation.json"
IMAGE_AUDIT = DATA / "3dmdlab-face-studio-2d-correspondence-audit.json"
STABLE_FS = np.asarray((33, 133, 362, 263, 61, 291, 152))
STABLE_SCAN = np.asarray((36, 39, 42, 45, 48, 54, 8))


def read_obj(path: Path) -> np.ndarray:
    points = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                fields = line.split()
                points.append((float(fields[1]), float(fields[2]), float(fields[3])))
    return np.asarray(points, dtype=np.float64)


def similarity_transform(vertices: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    a_mean, b_mean = source.mean(axis=0), target.mean(axis=0)
    a, b = source - a_mean, target - b_mean
    u, _, vh = np.linalg.svd(a.T @ b)
    hand = np.diag((1.0, 1.0, np.sign(np.linalg.det(u @ vh))))
    rotation = u @ hand @ vh
    scale = float(np.sum((a @ rotation) * b) / np.sum(a * a))
    return (vertices - a_mean) @ rotation * scale + b_mean


def measurement_error(mesh: np.ndarray, scan: np.ndarray, tip_idx: int) -> dict[str, float]:
    iwd = float(np.linalg.norm(scan[39] - scan[42]))
    eye = scan[np.asarray((36, 39, 42, 45))]
    center = eye.mean(axis=0)
    _, _, vh = np.linalg.svd(eye - center, full_matrices=False)
    normal = vh[-1]
    pred = {
        "noseLength": float(np.linalg.norm(mesh[168] - mesh[tip_idx])),
        "nasalHeight": float(np.linalg.norm(mesh[168] - mesh[2])),
        "tipProtrusion": float(abs(np.dot(mesh[tip_idx] - center, normal))),
    }
    truth = {
        "noseLength": float(np.linalg.norm(scan[27] - scan[30])),
        "nasalHeight": float(np.linalg.norm(scan[27] - scan[33])),
        "tipProtrusion": float(abs(np.dot(scan[30] - center, normal))),
    }
    return {key: abs(pred[key] - truth[key]) / iwd * 100 for key in pred}


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    fs = json.loads(MESHES.read_text(encoding="utf-8"))
    image_audit = json.loads(IMAGE_AUDIT.read_text(encoding="utf-8"))
    selected_tips = image_audit["summaries"]["pronasaleTip"]["perSubjectHeldoutSelectedIndices"]
    if selected_tips != [420, 420, 420, 420]:
        raise ValueError(f"Unexpected image-only held-out tip correspondence: {selected_tips}")
    with INDEX_FILE.open("rb") as f:
        indices = np.asarray(pickle.load(f), dtype=np.int64)
    fs_by_subject = {int(r["subject"]): r for r in fs["rows"]}
    rows = []
    for sr in manifest["rows"]:
        subject = int(sr["subject"])
        fsrow = fs_by_subject[subject]
        mesh = np.asarray(fsrow["geometry"]["positionsCm"], dtype=np.float64).reshape(-1, 3)
        source_anchors = mesh[STABLE_FS]
        for scan_row in sr["reference_scans"]:
            scan_vertices = read_obj(DATA / "3dmdlab-real" / scan_row["scan"])
            scan = scan_vertices[indices]
            aligned = similarity_transform(mesh, source_anchors, scan[STABLE_SCAN])
            existing = measurement_error(aligned, scan, 4)
            mapped = measurement_error(aligned, scan, 420)
            rows.append({"subject": subject, "captureKey": scan_row["capture_key"],
                         "existingTipVertex": 4, "imageOnlySelectedTipVertex": 420,
                         "existingMappingErrorsPercentIwd": existing,
                         "imageOnlySelectedMappingErrorsPercentIwd": mapped,
                         "selectedMinusExistingPercentIwd": {k: mapped[k] - existing[k] for k in existing}})
    metrics = ("noseLength", "nasalHeight", "tipProtrusion")
    subject_summary = []
    for subject in sorted({r["subject"] for r in rows}):
        sr = [r for r in rows if r["subject"] == subject]
        subject_summary.append({"subject": subject, **{
            metric: {
                "existingMeanPercentIwd": float(np.mean([r["existingMappingErrorsPercentIwd"][metric] for r in sr])),
                "imageOnlySelectedMeanPercentIwd": float(np.mean([r["imageOnlySelectedMappingErrorsPercentIwd"][metric] for r in sr])),
                "differencePercentIwd": float(np.mean([r["selectedMinusExistingPercentIwd"][metric] for r in sr])),
            } for metric in metrics
        }})
    summary = {}
    for metric in metrics:
        deltas = np.asarray([r[metric]["differencePercentIwd"] for r in subject_summary], dtype=np.float64)
        rng = np.random.default_rng(81372)
        bootstrap = rng.choice(deltas, size=(20_000, len(deltas)), replace=True).mean(axis=1)
        sign_flip = [abs(float(np.mean(deltas * np.asarray(signs, dtype=np.float64))))
                     for signs in itertools.product((-1.0, 1.0), repeat=len(deltas))]
        summary[metric] = {
            "existingMeanPercentIwd": float(np.mean([r["existingMappingErrorsPercentIwd"][metric] for r in rows])),
            "imageOnlySelectedMeanPercentIwd": float(np.mean([r["imageOnlySelectedMappingErrorsPercentIwd"][metric] for r in rows])),
            "subjectMeanDifferencesPercentIwd": deltas.tolist(),
            "subjectBootstrapCi95ForDifferencePercentIwd": [float(x) for x in np.quantile(bootstrap, (0.025, 0.975))],
            "exactTwoSidedSignFlipP": float(np.mean(np.asarray(sign_flip) >= abs(float(deltas.mean())) - 1e-12)),
        }
    report = {"method": "Scan-space check of a pronasale vertex mapping chosen from subject-held-out 2D annotation agreement only",
              "subjects": len(subject_summary), "scans": len(rows),
              "alignment": "Similarity alignment from each subject's Face Studio stable vertices [33,133,362,263,61,291,152] to registered LSFM scan landmarks [36,39,42,45,48,54,8]; nasal target landmarks are excluded.",
              "mappingSelection": "Across four leave-one-subject-out folds in 2D, Face Studio vertex 420 was selected for iBUG landmark 30 in every fold, versus the current vertex 4 mapping. No scan geometry was used to choose vertex 420.",
              "limitations": ["Four independent people only; exploratory correspondence check.", "Landmark semantics and expression-specific scan registration remain potential sources of error.", "This comparison changes the point mapping used to score the same mesh, not reconstruction geometry.", "Do not replace production or training landmarks from this result alone."],
              "summary": summary, "perSubject": subject_summary, "perScan": rows}
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "summary": summary, "perSubject": subject_summary}, indent=2))


if __name__ == "__main__":
    main()


