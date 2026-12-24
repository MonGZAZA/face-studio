"""Freeze matched two-view RealDenseFace train/validation capture inputs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SOURCE = DATA / "dense-benchmark" / "uvfacefusion"
SELECTED_VIEWS = (0, 4)


def main() -> None:
    targets = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text(encoding="utf-8"))
    specs = (("train", "realdenseface-av256-train-all", "realdenseface-two-view-train"),
             ("validation", "realdenseface-av256-validation-all", "realdenseface-two-view-validation"))
    summary = {}
    for split, source_name, output_name in specs:
        ids = sorted(int(r["subject"]) for r in targets["datasets"][split]["rows"])
        source_dir = SOURCE / source_name / "input"
        output_dir = DATA / output_name
        captures = output_dir / "captures"
        captures.mkdir(parents=True, exist_ok=True)
        rows = []
        hashes = []
        for subject in ids:
            photos = []
            for new_view, original_view in enumerate(SELECTED_VIEWS):
                source = source_dir / f"{subject:03d}_{original_view}.png"
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                destination = captures / str(subject) / f"{new_view}.png"
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists():
                    try:
                        os.link(source, destination)
                    except OSError:
                        import shutil
                        shutil.copy2(source, destination)
                if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Input hash mismatch for subject {subject} view {original_view}")
                photos.append({"view": new_view, "originalView": original_view, "sha256": digest})
                hashes.append(digest)
            rows.append({"subject": subject, "photos": photos})
        manifest = {"dataset": "RealDenseFace-Ava256", "subject_split": split,
                    "view_count": len(SELECTED_VIEWS), "selected_original_views": list(SELECTED_VIEWS),
                    "selection": "Fixed original views 0 and 4 for all identities; no scan labels used.",
                    "rows": rows}
        (output_dir / "input-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        summary[split] = {"subjects": len(ids), "viewCount": len(SELECTED_VIEWS),
                          "inputs": len(hashes), "sha256": hashlib.sha256("".join(hashes).encode()).hexdigest(),
                          "captureSet": str(output_dir.relative_to(DATA))}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
