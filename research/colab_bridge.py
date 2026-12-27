"""Local controller CLI for the Face Studio Google Drive Desktop Colab Pro Job-Queue Bridge.

Usage:
  python research/colab_bridge.py status
  python research/colab_bridge.py sync
  python research/colab_bridge.py submit --id <name> --cmd "<cmd>" [--script "<py>"] [--collect <relpath> ...] [--wait] [--timeout 3600]
  python research/colab_bridge.py smoke-test [--wait]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = Path(os.environ.get("FACE_STUDIO_COLAB_DIR", r"G:\My Drive\face-studio-colab"))
CODE_DIR = BRIDGE / "code"
QUEUE_DIR = BRIDGE / "queue"
DONE_DIR = BRIDGE / "done"
RESULTS_DIR = BRIDGE / "results"
HEARTBEAT = BRIDGE / "worker_heartbeat.json"

SMOKE_TEST_SCRIPT = """import os, time, torch, numpy as np
print('=== FACE STUDIO COLAB PRO GPU SMOKE TEST ===')
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f'GPU: {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GB | CUDA: {torch.version.cuda} | PyTorch: {torch.__version__}')
    n = 4096
    a = torch.randn((n, n), device='cuda', dtype=torch.bfloat16)
    b = torch.randn((n, n), device='cuda', dtype=torch.bfloat16)
    for _ in range(3): _ = a @ b
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(20): _ = a @ b
    torch.cuda.synchronize()
    dt = time.time() - t0
    tflops = (20 * 2 * (n ** 3)) / dt / 1e12
    print(f'BF16 matmul ({n}x{n}): {tflops:.1f} TFLOPS ({dt/20*1000:.2f} ms/iter)')
for rel in ('research-data/cgf-geometric-cache.npz', 'artifacts/v7_campaign/rgb_patches_cache.npz', 'artifacts/v9_campaign/rdf_5023_scan_cache.npz'):
    ok = os.path.exists(rel)
    info = f'{os.path.getsize(rel)/(1024**2):.2f} MB' if ok else 'MISSING'
    if ok:
        z = np.load(rel, allow_pickle=False)
        info += f', keys={len(z.files)}'
    print(f'  cache {rel}: {info}')
print('=== SMOKE TEST COMPLETE ===')
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def sync_code() -> tuple[str, str, int]:
    CODE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_zip = CODE_DIR / "research_bundle.zip.tmp"
    dst_zip = CODE_DIR / "research_bundle.zip"
    py_files = sorted((ROOT / "research").glob("*.py"))
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for pf in py_files:
            zf.write(pf, arcname=pf.name)
    os.replace(tmp_zip, dst_zip)
    digest = sha256_file(dst_zip)
    return "code/research_bundle.zip", digest, len(py_files)


def cmd_status() -> int:
    print(f"Bridge dir: {BRIDGE} (exists={BRIDGE.exists()})")
    if HEARTBEAT.exists():
        hb = json.loads(HEARTBEAT.read_text(encoding="utf-8"))
        print("Worker heartbeat:", json.dumps(hb, indent=2))
    else:
        print("Worker heartbeat: NONE (open colab_pro_worker.ipynb in Colab Pro and click Run All)")
    pending = sorted(p.name for p in QUEUE_DIR.glob("job_*.json")) if QUEUE_DIR.exists() else []
    done = sorted(p.name for p in DONE_DIR.glob("job_*.json")) if DONE_DIR.exists() else []
    print(f"Queue ({len(pending)}): {pending}")
    print(f"Done  ({len(done)}): {done[-5:]}")
    return 0


def cmd_sync() -> int:
    rel, digest, count = sync_code()
    print(f"Synced {count} Python files -> {BRIDGE / rel} (sha256={digest[:16]}...)")
    return 0


def submit_job(
    name: str,
    command: str,
    inline_script: str | None = None,
    collect_paths: list[str] | None = None,
    wait: bool = False,
    timeout: int = 3600,
    do_sync: bool = True,
) -> int:
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in name)
    job_id = f"{ts}_{safe_name}"

    spec: dict = {
        "job_id": job_id,
        "command": command,
        "collect_paths": collect_paths or [],
        "submitted_utc": datetime.now(timezone.utc).isoformat(),
    }
    if do_sync:
        rel, digest, count = sync_code()
        spec["code_zip"] = rel
        spec["code_zip_sha256"] = digest
        print(f"Synced {count} research/*.py -> {rel} (sha256={digest[:16]}...)")
    if inline_script is not None:
        spec["inline_script"] = inline_script
        spec["inline_sha256"] = hashlib.sha256(inline_script.encode("utf-8")).hexdigest()

    job_file = QUEUE_DIR / f"job_{job_id}.json"
    atomic_write_json(job_file, spec)
    print(f"Queued job: {job_id}\n  file: {job_file}")

    if not wait:
        return 0

    res_dir = RESULTS_DIR / job_id
    log_path = res_dir / "stdout.log"
    done_path = res_dir / "done.json"
    offset = 0
    t0 = time.time()
    print(f"Waiting for Colab Pro worker (timeout={timeout}s)...", flush=True)
    while time.time() - t0 < timeout:
        if log_path.exists():
            try:
                data = log_path.read_text(encoding="utf-8", errors="replace")
                if len(data) > offset:
                    print(data[offset:], end="", flush=True)
                    offset = len(data)
            except Exception:
                pass
        if done_path.exists():
            # Final log flush
            if log_path.exists():
                try:
                    data = log_path.read_text(encoding="utf-8", errors="replace")
                    if len(data) > offset:
                        print(data[offset:], end="", flush=True)
                except Exception:
                    pass
            done = json.loads(done_path.read_text(encoding="utf-8"))
            print(f"\n=== JOB DONE: {json.dumps(done, indent=2)} ===")
            col_dir = res_dir / "collected"
            if col_dir.exists():
                for rel_f in done.get("collected_files", []):
                    src = col_dir / rel_f
                    dst = ROOT / rel_f
                    if src.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src, dst)
                        print(f"  pulled -> {dst}")
            return int(done.get("exit_code", 1))
        time.sleep(2.5)
    print(f"TIMEOUT waiting for {job_id} after {timeout}s", file=sys.stderr)
    return 124


def main() -> int:
    ap = argparse.ArgumentParser(description="Face Studio Colab Pro Google Drive job-queue controller")
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("status")
    sub.add_parser("sync")

    p_sub = sub.add_parser("submit")
    p_sub.add_argument("--id", required=True)
    p_sub.add_argument("--cmd", required=True)
    p_sub.add_argument("--script", default=None)
    p_sub.add_argument("--collect", nargs="*", default=[])
    p_sub.add_argument("--wait", action="store_true")
    p_sub.add_argument("--timeout", type=int, default=3600)
    p_sub.add_argument("--no-sync", action="store_true")

    p_sm = sub.add_parser("smoke-test")
    p_sm.add_argument("--wait", action="store_true")
    p_sm.add_argument("--timeout", type=int, default=300)

    args = ap.parse_args()
    if args.action == "status":
        return cmd_status()
    if args.action == "sync":
        return cmd_sync()
    if args.action == "submit":
        return submit_job(
            args.id, args.cmd, inline_script=args.script,
            collect_paths=args.collect, wait=args.wait, timeout=args.timeout, do_sync=not args.no_sync,
        )
    if args.action == "smoke-test":
        return submit_job(
            "smoke_test",
            "python -u research/_colab_inline_job.py",
            inline_script=SMOKE_TEST_SCRIPT,
            wait=args.wait,
            timeout=args.timeout,
            do_sync=False,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
