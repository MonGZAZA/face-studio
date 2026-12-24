"""Score two-view MICA mesh surfaces against the iBUG 3dMDLab scan pilot."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from dense_ply_io import read_ply
from score_3dmdlab_surface import COHORT, DATA, surface_error, transform_mesh
from score_dense_surface_ast import read_obj

ROOT = Path(__file__).resolve().parents[1]
OUT = DATA / "dense-benchmark" / "mica-3dmdlab-surface-score.json"


def main() -> None:
    manifest = json.loads((COHORT / "input-manifest.json").read_text(encoding="utf-8"))
    with (ROOT / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as stream:
        lsfm_indices = np.asarray(pickle.load(stream), dtype=np.int64)
    baseline = json.loads((DATA / "dense-benchmark/3dmdlab-surface-diagnostic.json").read_text(encoding="utf-8"))
    baseline_by_key = {(int(r["subject"]), r["capture_key"]): r for r in baseline["rows"]}
    rows = []
    for person in manifest["rows"]:
        sid = int(person["subject"])
        mica_mm, mica_faces = read_ply(DATA / "dense-benchmark/mica-3dmdlab-meshes" / f"subject-{sid:03d}.ply")
        if mica_faces.shape[1] != 3 or not np.isfinite(mica_mm).all():
            raise ValueError(f"Invalid MICA mesh for subject {sid}")
        mica_cm = mica_mm / 10.0
        mica_readout = json.loads((COHORT / f"mica-predictions-{sid}.json").read_text(encoding="utf-8"))
        source_anchors = np.asarray(mica_readout["landmarks_mm"], dtype=np.float64) / 10.0
        if source_anchors.shape != (4, 3):
            raise ValueError(f"Unexpected MICA anchor readout for subject {sid}: {source_anchors.shape}")
        for scan_ref in person["reference_scans"]:
            scan_key = (sid, scan_ref["capture_key"])
            if scan_key not in baseline_by_key:
                raise ValueError(f"No matched baseline score for {scan_key}")
            scan = read_obj(COHORT / scan_ref["scan"])
            scan_anchors = scan[lsfm_indices[np.asarray((31, 35, 39, 42), dtype=np.int64)]]
            iwd = float(np.linalg.norm(scan_anchors[2] - scan_anchors[3]))
            nose = scan_anchors[:2].mean(axis=0)
            aligned = transform_mesh(mica_cm, source_anchors, scan_anchors)
            score = surface_error(aligned, scan, nose, iwd)
            rows.append({"subject": sid, "capture_key": scan_ref["capture_key"],
                         "MICA": score, "baselines": baseline_by_key[scan_key]})

    subjects = sorted({r["subject"] for r in rows})
    if len(subjects) != 4 or len(rows) != 8:
        raise ValueError(f"Expected 4 subjects/8 scans, got {len(subjects)}/{len(rows)}")
    baseline_names = ("uvfacefusion", "uvfacefusion_template_prior", "uvfacefusion_prior_shrunk")
    subject_error = {
        "MICA": np.asarray([np.mean([r["MICA"]["normalized_chamfer_mean_percent_iwd"]
                                     for r in rows if r["subject"] == sid]) for sid in subjects])
    }
    for name in baseline_names:
        subject_error[name] = np.asarray([
            np.mean([r["baselines"][name]["normalized_chamfer_mean_percent_iwd"]
                     for r in rows if r["subject"] == sid]) for sid in subjects])
    rng = np.random.default_rng(20261227)
    summary = {}
    for name, values in subject_error.items():
        boot = rng.choice(values, size=(100_000, len(values)), replace=True).mean(axis=1)
        summary[name] = {"meanSubjectErrorPercentIwd": float(values.mean()),
                         "subjectBootstrap95CI": [float(x) for x in np.quantile(boot, [.025, .975])]}
    paired = {}
    for name in baseline_names:
        delta = subject_error["MICA"] - subject_error[name]
        boot = rng.choice(delta, size=(100_000, len(delta)), replace=True).mean(axis=1)
        paired[name] = {"meanSubjectDeltaMicaMinusBaselinePercentIwd": float(delta.mean()),
                        "subjectBootstrap95CI": [float(x) for x in np.quantile(boot, [.025, .975])],
                        "subjectsMicaBetter": int(np.sum(delta < 0)),
                        "subjectsMicaWorse": int(np.sum(delta > 0))}
    result = {
        "dataset": "iBUG 3dMDLab: four people, eight registered scans",
        "protocol": "Native MICA FLAME mesh averaged from the exact two Face Studio input photos. Units converted mm to cm; four scan-defined alar/inner-canthal anchors align the prediction. Score is symmetric nearest-vertex error in the 2-IWD nose-centered region, normalized by scan IWD. Baseline values reuse the identical scan masks, alignment, and surface metric from 3dmdlab-surface-diagnostic.json.",
        "summary": summary,
        "paired": paired,
        "limitations": [
            "Four independent people only; intervals are descriptive and imprecise.",
            "This is a non-official four-anchor nearest-vertex diagnostic, not point-to-triangle distance or a leaderboard score.",
            "The scan cohort was previously used for diagnostic experiments and is not a fresh final test.",
            "MICA native FLAME topology and the scan's LSFM-registered topology have no validated dense point correspondence; this score compares surfaces after four-anchor alignment.",
            "This is a controlled paired-camera cohort, not a casual phone-photo test.",
        ],
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "paired": paired, "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
