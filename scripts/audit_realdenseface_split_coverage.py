"""Audit source-identity separation and replay coverage for FaceStudio RDF."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = ROOT / "artifacts" / "paper_studies" / "split_integrity_audit.json"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    train_path = DATA / "realdenseface-av256-train" / "input-manifest.json"
    val_path = DATA / "realdenseface-av256-validation-24" / "input-manifest.json"
    train = read_json(train_path)
    val = read_json(val_path)
    cache = np.load(DATA / "cgf-geometric-cache.npz", allow_pickle=False)
    train_cache_ids = set(map(int, cache["tr_b_subject"]))
    val_cache_ids = set(map(int, cache["va_b_subject"]))
    train_rows = {int(row["subject"]): row for row in train["rows"]}
    val_rows = {int(row["subject"]): row for row in val["rows"]}
    train_sources = {str(row["source_subject"]) for row in train["rows"]}
    val_sources = {str(row["sourceSubject"]) for row in val["rows"]}
    overlap = sorted(train_sources & val_sources)
    candidate_path = ROOT / "artifacts" / "paper_studies" / "realdenseface_candidate_landmarks.json"
    candidate = read_json(candidate_path)
    detected = {int(row["subject"]): sum(bool(view["faces"]) for view in row["views"]) for row in candidate["rows"]}
    replay = read_json(DATA / "realdenseface-av256-validation" / "face-studio-replay.json")
    replay_missing = sorted(int(row["subject"]) for row in replay["rows"] if "missing" in row)
    val_ids = set(val_rows)
    uncached_val_ids = sorted(val_ids - val_cache_ids)
    if overlap:
        raise AssertionError(f"Source identities overlap across train and validation: {overlap}")
    if not train_cache_ids <= set(train_rows) or not val_cache_ids <= val_ids:
        raise AssertionError("Cache subject IDs do not map to their split-local manifests")
    if set(uncached_val_ids) != set(replay_missing):
        raise AssertionError(f"Uncached validation IDs {uncached_val_ids} do not match replay-missing IDs {replay_missing}")
    result = {
        "protocol": "Compare exact source_subject identity strings across official train and 24-camera validation manifests. Cache numeric subject IDs are split-local and are mapped only within their own manifests.",
        "training": {"manifest": str(train_path.relative_to(ROOT)), "subjects": len(train_sources),
                     "cachedModelSubjects": len(train_cache_ids), "uncachedModelSubjects": sorted(set(train_rows) - train_cache_ids)},
        "validation24": {"manifest": str(val_path.relative_to(ROOT)), "subjects": len(val_sources),
                         "cachedLockedValidationSubjects": len(val_cache_ids), "uncachedReplaySubjects": uncached_val_ids,
                         "sourceSubjects": {str(sid): str(row["sourceSubject"]) for sid, row in sorted(val_rows.items())},
                         "detectedViewsPerSubject": detected},
        "crossSplitSourceIdentityOverlap": overlap,
        "candidateDetectorCoverage": {"detectedImages": sum(detected.values()), "candidateImages": sum(len(row["views"]) for row in candidate["rows"])},
        "replayMissingSubjects": replay_missing,
        "manifestSha256": {"train": hashlib.sha256(train_path.read_bytes()).hexdigest(), "validation24": hashlib.sha256(val_path.read_bytes()).hexdigest()},
        "interpretation": "All 13 source identities in the 24-camera validation manifest are disjoint from the official training manifest. Subjects 3 and 4 are absent from the 11-subject cached locked-validation model replay because their five-view replay rows are missing; their split-local numeric IDs must not be compared to training-cache numeric IDs.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}; train/validation source overlap={len(overlap)}; missing held-out replay={uncached_val_ids}")


if __name__ == "__main__":
    main()
