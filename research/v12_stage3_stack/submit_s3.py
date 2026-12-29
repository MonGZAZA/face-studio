"""Clean helper to bundle Stage III scripts + Stage II modules.py and submit to Colab Pro L4 with timing telemetry."""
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

CODE_ZIP = Path(r"G:\My Drive\face-studio-colab\staged\agent1_s3_code.zip")
TIMING_DIR = ROOT / "artifacts" / "v12_stage3_stack"
TIMING_DIR.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--phase", required=True, choices=["forward1", "forward2", "lomo_freeze"])
    ap.add_argument("--collect", nargs="*", default=[])
    ap.add_argument("--timeout", type=int, default=2400)
    args = ap.parse_args()

    t_prep0 = time.time()
    CODE_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(CODE_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted((ROOT / "research" / "v12_stage3_stack").glob("*.py")):
            zf.write(p, arcname=f"v12_stage3_stack/{p.name}")
        mod_p = ROOT / "research" / "v12_stage2_solvers" / "modules.py"
        zf.write(mod_p, arcname="v12_stage2_solvers/modules.py")
    prep_sec = time.time() - t_prep0
    print(f"Synced {CODE_ZIP} ({CODE_ZIP.stat().st_size} bytes) in {prep_sec:.2f}s", flush=True)

    cmd = (
        "python -c \"import zipfile, pathlib; "
        "p=pathlib.Path('/content/workspace/research'); "
        "p.mkdir(parents=True, exist_ok=True); "
        "zipfile.ZipFile('/content/drive/MyDrive/face-studio-colab/staged/agent1_s3_code.zip').extractall(p)\" "
        f"&& python -u research/v12_stage3_stack/run_stage3_l4.py --phase {args.phase}"
    )

    t_sub = time.time()
    rc = submit_job(
        args.id,
        cmd,
        collect_paths=args.collect,
        wait=True,
        timeout=args.timeout,
        do_sync=True,
    )
    wall_sec = time.time() - t_sub

    # Extract exact L4 GPU elapsed_sec from most recent matching done.json
    gpu_sec = 0.0
    for d in sorted(RESULTS_DIR.glob(f"*_{args.id}")):
        dp = d / "done.json"
        if dp.exists():
            dj = json.loads(dp.read_text(encoding="utf-8"))
            gpu_sec = float(dj.get("elapsed_sec", 0.0))
    queue_sec = max(0.0, wall_sec - gpu_sec)

    tlog = {
        "jobId": args.id,
        "phase": args.phase,
        "timestampUtc": datetime.now(timezone.utc).isoformat(),
        "localPrepSec": round(prep_sec, 2),
        "queueWaitSec": round(queue_sec, 2),
        "gpuComputeSec": round(gpu_sec, 2),
        "wallClockSec": round(wall_sec, 2),
        "exitCode": int(rc),
    }
    (TIMING_DIR / f"timing_{args.phase}.json").write_text(json.dumps(tlog, indent=2), encoding="utf-8")
    print(f"TIMING [{args.phase}]: prep={prep_sec:.2f}s | queue={queue_sec:.2f}s | gpu={gpu_sec:.2f}s | wall={wall_sec:.2f}s", flush=True)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
