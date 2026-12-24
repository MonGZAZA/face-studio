"""Audit subject identity and view-count isolation for the official AV256 split."""
from __future__ import annotations

import json
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def audit(root: Path) -> dict:
    train_manifest = load(root / "realdenseface-av256-train/input-manifest.json")
    validation_manifest = load(root / "realdenseface-av256-validation/input-manifest.json")
    train_refs = load(root / "realdenseface-av256-train/reference-ratios.json")["subjects"]
    validation_refs = load(root / "realdenseface-av256-validation/reference-ratios.json")["subjects"]
    train_rows = train_manifest["rows"]
    validation_rows = validation_manifest["rows"]
    train_sources = {row["source_subject"] for row in train_rows}
    validation_sources = {row["source_subject"] for row in validation_refs.values()}
    train_ids = {str(row["subject"]) for row in train_rows}
    validation_ids = {str(row["subject"]) for row in validation_rows}
    if len(train_ids) != len(train_rows) or len(validation_ids) != len(validation_rows):
        raise ValueError("A manifest contains duplicate subject IDs")
    if len(train_sources) != len(train_rows) or len(validation_sources) != len(validation_refs):
        raise ValueError("A split contains duplicate source-subject identities")
    if train_sources & validation_sources:
        raise ValueError(f"Subject identity leakage: {sorted(train_sources & validation_sources)}")
    for split, rows in (("train", train_rows), ("validation", validation_rows)):
        if any(len(row["photos"]) != 5 for row in rows):
            raise ValueError(f"{split} does not have exactly five views for every subject")
    if set(train_refs) != train_ids or set(validation_refs) != validation_ids:
        raise ValueError("Reference labels and image manifests do not cover the same subject IDs")
    return {
        "dataset": "RealDenseFace-Ava256",
        "train_subjects": len(train_rows),
        "validation_subjects": len(validation_rows),
        "train_source_identities": len(train_sources),
        "validation_source_identities": len(validation_sources),
        "source_identity_overlap": 0,
        "views_per_subject": 5,
        "train_reference_coverage": len(train_refs),
        "validation_reference_coverage": len(validation_refs),
        "status": "passed",
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path("research-data")), indent=2))
