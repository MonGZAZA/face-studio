"""Prepare a UEA five-orientation photo/scan manifest.

UEA access is agreement-gated and its public page does not prescribe a single
archive layout.  This runner deliberately consumes an explicit CSV instead of
guessing filenames or pairing subjects by directory order.

CSV columns:
subject,frontal,left_profile,right_profile,left_threequarter,
right_threequarter,scan

Paths are relative to ``--root`` unless absolute.  The generated JSON is an
input manifest only; it does not expose scans to the estimator.
"""

import argparse
import csv
import json
from pathlib import Path


VIEWS = ("frontal", "left_profile", "right_profile", "left_threequarter", "right_threequarter")
REQUIRED = ("subject", *VIEWS, "scan")


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def prepare(root: Path, csv_path: Path, output: Path) -> dict:
    if not csv_path.exists():
        raise FileNotFoundError(f"UEA manifest not found: {csv_path}")
    rows = []
    seen = set()
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing_columns = [column for column in REQUIRED if column not in (reader.fieldnames or [])]
        if missing_columns:
            raise ValueError(f"UEA manifest missing columns: {', '.join(missing_columns)}")
        for line, raw in enumerate(reader, start=2):
            subject = str(raw["subject"]).strip()
            if not subject:
                raise ValueError(f"UEA manifest line {line}: empty subject")
            if subject in seen:
                raise ValueError(f"UEA manifest line {line}: duplicate subject {subject}")
            seen.add(subject)
            images = {}
            for view in VIEWS:
                value = str(raw[view]).strip()
                if not value:
                    raise ValueError(f"UEA manifest line {line}: missing {view} image")
                path = resolve(root, value)
                if not path.is_file():
                    raise FileNotFoundError(f"UEA manifest line {line}: missing {view} file: {path}")
                images[view] = str(path.resolve())
            scan_value = str(raw["scan"]).strip()
            scan = resolve(root, scan_value)
            if not scan.is_file():
                raise FileNotFoundError(f"UEA manifest line {line}: missing scan: {scan}")
            if scan.suffix.lower() != ".obj":
                raise ValueError(f"UEA manifest line {line}: scan must be Wavefront OBJ: {scan}")
            rows.append({"subject": subject, "images": images, "scan": str(scan.resolve())})
    if not rows:
        raise ValueError("UEA manifest contains no subjects")
    result = {
        "dataset": "UEA 3D Face Database",
        "source": "UEA agreement-gated five-orientation photo and Artec Eva scan archive",
        "views": list(VIEWS),
        "scan_is_reference_only": True,
        "subjects": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.root, args.manifest, args.output)
    print(json.dumps({"subjects": len(result["subjects"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()
