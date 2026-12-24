import json
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "research-data"
rows = json.loads((root / "realdenseface-shape-correction-targets.json").read_text(encoding="utf-8"))["datasets"]["train"]["rows"]
subjects = {int(row["subject"]) for row in rows}
pred_root = root / "dense-benchmark/vggtface/realdenseface-av256-train-all/subjects"
done = {int(path.name) for path in pred_root.iterdir()
        if path.is_dir() and (path / "result.ply").is_file()}
missing = sorted(subjects - done)
print(f"required={len(subjects)} complete={len(subjects & done)} missing={len(missing)}")
print("missing_subjects=" + ",".join(map(str, missing)))
