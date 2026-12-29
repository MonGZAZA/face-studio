"""Colab Pro L4 launcher for Mission P2 (CGF-Net v12.1) with exact timing telemetry."""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))

from colab_bridge import RESULTS_DIR, submit_job

CODE_ZIP = Path(r"G:\My Drive\face-studio-colab\staged\agent1_p2_v121_code.zip")
OUT_DIR = ROOT / "artifacts" / "p2_cgf_v12_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--script", required=True)
    ap.add_argument("--collect", nargs="*", default=[])
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()

    t_prep0 = time.time()
    CODE_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(CODE_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted((ROOT / "research" / "p2_cgf_v12_1").glob("*.py")):
            zf.write(p, arcname=f"p2_cgf_v12_1/{p.name}")
        for p in sorted((ROOT / "research" / "cgf_v12_complete").glob("*.py")):
            zf.write(p, arcname=f"cgf_v12_complete/{p.name}")
        zf.write(ROOT / "research" / "v12_stage2_solvers" / "modules.py", arcname="v12_stage2_solvers/modules.py")
        zf.write(ROOT / "research" / "cgf_net.py", arcname="cgf_net.py")
    prep_sec = time.time() - t_prep0
    print(f"Synced {CODE_ZIP} ({CODE_ZIP.stat().st_size} bytes) in {prep_sec:.2f}s", flush=True)

    cmd = (
        "python -c \"import zipfile, pathlib; "
        "p=pathlib.Path('/content/workspace/research'); "
        "p.mkdir(parents=True, exist_ok=True); "
        "zipfile.ZipFile('/content/drive/MyDrive/face-studio-colab/staged/agent1_p2_v121_code.zip').extractall(p)\" "
        f"&& python -u research/p2_cgf_v12_1/{args.script}"
    )

    t_sub = time.time()
    rc = submit_job(args.id, cmd, collect_paths=args.collect, wait=True, timeout=args.timeout, do_sync=True)
    wall_sec = time.time() - t_sub

    gpu_sec = 0.0
    for d in sorted(RESULTS_DIR.glob(f"*_{args.id}")):
        dp = d / "done.json"
        if dp.exists():
            gpu_sec = float(json.loads(dp.read_text(encoding="utf-8")).get("elapsed_sec", 0.0))
    queue_sec = max(0.0, wall_sec - gpu_sec)

    tlog = {
        "jobId": args.id,
        "script": args.script,
        "timestampUtc": datetime.now(timezone.utc).isoformat(),
        "localPrepSec": round(prep_sec, 2),
        "queueWaitSec": round(queue_sec, 2),
        "gpuComputeSec": round(gpu_sec, 2),
        "wallClockSec": round(wall_sec, 2),
        "exitCode": int(rc),
    }
    (OUT_DIR / f"timing_{args.id}.json").write_text(json.dumps(tlog, indent=2) + "\n", encoding="utf-8")
    print(f"TIMING [{args.id}]: prep={prep_sec:.2f}s | queue={queue_sec:.2f}s | gpu={gpu_sec:.2f}s | wall={wall_sec:.2f}s", flush=True)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
