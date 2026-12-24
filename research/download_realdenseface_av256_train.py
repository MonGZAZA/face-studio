"""Download registrations and metadata for official RealDenseFace-Ava256 train identities.

Full image tars are deliberately not downloaded. The staging script retrieves
only the five needed JPEG members with HTTP range requests. The 13-subject
validation split remains excluded.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download


REPO = "LinzhouLi/RealDenseFace-Ava256"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("research-data"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--subjects", nargs="*", default=None)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    root = args.data / "RealDenseFace-Ava256"
    root.mkdir(parents=True, exist_ok=True)
    info = HfApi().repo_info(REPO, repo_type="dataset", files_metadata=True)
    revision = info.sha

    fixed = ["splits/train_subjects.txt", "splits/validation_subjects.txt",
             "metadata/cameras.json", "metadata/frames_train.parquet"]
    for name in fixed:
        hf_hub_download(REPO, name, repo_type="dataset", revision=revision, local_dir=root)
    train = (root / "splits/train_subjects.txt").read_text(encoding="utf-8").splitlines()
    validation = set((root / "splits/validation_subjects.txt").read_text(encoding="utf-8").splitlines())
    train = sorted(subject for subject in train if subject)
    if len(train) != 243 or validation.intersection(train):
        raise ValueError(f"Unexpected official split: {len(train)} train, overlap={validation.intersection(train)}")
    selected = sorted(set(args.subjects)) if args.subjects else train
    unknown = set(selected) - set(train)
    if unknown:
        raise ValueError(f"Requested non-training subjects: {sorted(unknown)}")
    frames = pd.read_parquet(root / "metadata/frames_train.parquet")
    found = set(frames.subject_id.astype(str).unique())
    if set(selected) - found:
        raise ValueError(f"Training frame table lacks requested subjects: {sorted(set(selected) - found)}")

    sizes = {item.rfilename: item.size for item in info.siblings}
    paths = [path for subject in selected for path in (
        f"metadata/subjects/{subject}.parquet",
        f"registrations/{subject}.npz",
    )]
    total_bytes = sum(sizes.get(path, 0) for path in paths)
    print(f"revision={revision} subjects={len(selected)} planned_bytes={total_bytes} workers={args.workers}", flush=True)

    def fetch(path: str) -> tuple[str, int]:
        local = Path(hf_hub_download(REPO, path, repo_type="dataset", revision=revision, local_dir=root))
        return path, local.stat().st_size

    completed = 0
    bytes_done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, path) for path in paths]
        for future in as_completed(futures):
            path, size = future.result()
            completed += 1
            bytes_done += size
            if completed % 30 == 0 or completed == len(futures):
                print(f"downloaded_files={completed}/{len(futures)} bytes={bytes_done} last={path}", flush=True)
    manifest = {
        "dataset": REPO,
        "revision": revision,
        "split": "train",
        "official_training_subject_count": 243,
        "downloaded_subjects": selected,
        "downloaded_files": len(paths),
        "downloaded_bytes": bytes_done,
        "image_archives_downloaded": False,
        "image_retrieval": "HTTP range requests for selected first-frame camera JPEGs during staging",
        "validation_subjects_excluded": sorted(validation),
        "license": "CC-BY-NC-4.0",
    }
    destination = root / "training-download-manifest.json"
    destination.write_text(__import__("json").dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"complete: {destination}", flush=True)


if __name__ == "__main__":
    main()
