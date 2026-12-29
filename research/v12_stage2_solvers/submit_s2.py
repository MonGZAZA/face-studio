"""Clean helper to zip research/v12_stage2_solvers/*.py and submit a Stage II job to Colab Pro L4."""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))

from colab_bridge import submit_job

CODE_ZIP = Path(r"G:\My Drive\face-studio-colab\staged\agent1_s2_code.zip")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--args", default="")
    ap.add_argument("--collect", nargs="*", default=[])
    ap.add_argument("--timeout", type=int, default=2400)
    args = ap.parse_args()

    CODE_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(CODE_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted((ROOT / "research" / "v12_stage2_solvers").glob("*.py")):
            zf.write(p, arcname=p.name)
    print(f"Synced {CODE_ZIP} ({CODE_ZIP.stat().st_size} bytes)", flush=True)

    cmd = (
        "python -c \"import zipfile, pathlib; "
        "p=pathlib.Path('/content/workspace/research/v12_stage2_solvers'); "
        "p.mkdir(parents=True, exist_ok=True); "
        "zipfile.ZipFile('/content/drive/MyDrive/face-studio-colab/staged/agent1_s2_code.zip').extractall(p)\" "
        f"&& python -u research/v12_stage2_solvers/run_stage2_l4.py {args.args}"
    )
    rc = submit_job(
        args.id,
        cmd,
        collect_paths=args.collect,
        wait=True,
        timeout=args.timeout,
        do_sync=True,
    )
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
