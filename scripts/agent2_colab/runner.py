"""Fault-tolerant Agent 2 submit/poll wrapper for the shared Colab L4 bridge."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
BRIDGE = Path(os.environ.get("FACE_STUDIO_COLAB_DIR", r"G:\My Drive\face-studio-colab"))
QUEUE = BRIDGE / "queue"
RESULTS = BRIDGE / "results"
HEARTBEAT = BRIDGE / "worker_heartbeat.json"
STATE = ROOT / "artifacts/agent2_colab_explorer/STATE.json"
LEADERBOARD = ROOT / "artifacts/agent2_colab_explorer/LIVE_LEADERBOARD.md"


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def available() -> tuple[bool, str]:
    if not BRIDGE.is_dir():
        return False, f"bridge not mounted: {BRIDGE}"
    pending = [p.name for p in QUEUE.glob("job_*.json") if not p.name.endswith(".tmp")]
    locks = [p.name for p in BRIDGE.glob("*.lock")]
    heartbeat = read_json(HEARTBEAT, {}) or {}
    if pending:
        return False, f"queue busy: {pending}"
    if locks:
        return False, f"bridge locks present: {locks}"
    if heartbeat.get("status") == "running" or heartbeat.get("active_job_id"):
        return False, f"worker busy: {heartbeat.get('active_job_id')}"
    if heartbeat.get("gpu_name") != "NVIDIA L4" or float(heartbeat.get("vram_gb", 0)) < 20:
        return False, f"expected L4 heartbeat, got {heartbeat}"
    return True, "idle L4, no queue or lock files"


def wait_available(timeout: int) -> None:
    deadline = time.monotonic() + timeout
    delay = 2.5
    while True:
        ok, status = available()
        if ok:
            print(f"Colab bridge ready: {status}", flush=True)
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Colab bridge remained busy for {timeout}s: {status}")
        print(f"Waiting for Agent 1/worker: {status}; retry in {delay:.1f}s", flush=True)
        time.sleep(delay)
        delay = min(delay * 1.6, 30.0)


def bootstrap(script: str, modules: list[str]) -> str:
    module_json = json.dumps(modules)
    preamble = f'''# Agent 2 self-healing dependency bootstrap\nimport importlib.util, subprocess, sys\nfor _module in {module_json}:\n    if importlib.util.find_spec(_module) is None:\n        _package = {{"cv2": "opencv-python-headless", "PIL": "Pillow"}}.get(_module, _module)\n        print("BOOTSTRAP pip install -q", _package, flush=True)\n        subprocess.run([sys.executable, "-m", "pip", "install", "-q", _package], check=True)\n'''
    return preamble + "\n" + script


def append_history(job_id: str, outcome: str, result_path: str, note: str) -> None:
    with LEADERBOARD.open("a", encoding="utf-8") as out:
        out.write(f"\n| `{job_id}` | {datetime.now(timezone.utc).isoformat()} | `{job_id}` | `{result_path}` | {outcome}: {note} |\n")


def collect_result(job_id: str, patterns: list[str]) -> list[Path]:
    source_root = RESULTS / job_id / "collected"
    copied = []
    for rel in patterns:
        src = source_root / rel
        if not src.is_file():
            continue
        dst = (ROOT / rel).resolve()
        if not dst.is_relative_to(ROOT):
            raise ValueError(f"collect path escapes repo: {rel}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(dst)
    return copied


def submit_once(args, script_text: str, job_id: str) -> tuple[dict, Path | None]:
    wait_available(args.busy_timeout)
    QUEUE.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload_path = QUEUE / f"job_{job_id}.json"  # worker contract: glob('job_*.json')
    output_rel = args.output
    if not output_rel.startswith("artifacts/agent2_colab_explorer/agent2_"):
        raise ValueError("remote output must be under an agent2_-prefixed explorer path")
    wrapped = bootstrap(script_text, args.requires)
    spec = {
        "job_id": job_id,
        "command": "python -u research/_colab_inline_job.py",
        "collect_paths": args.collect,
        "submitted_utc": datetime.now(timezone.utc).isoformat(),
        "inline_script": wrapped,
        "inline_sha256": sha256(wrapped),
        "agent2_experiment": args.id,
        "output_folder": output_rel,
    }
    atomic_json(payload_path, spec)
    print(f"Queued {job_id} in {payload_path}", flush=True)

    result_dir = RESULTS / job_id
    done_path = result_dir / "done.json"
    log_path = result_dir / "stdout.log"
    offset = 0
    deadline = time.monotonic() + args.timeout
    delay = 2.5
    sync_retries = 0
    while time.monotonic() < deadline:
        try:
            if log_path.is_file():
                text = log_path.read_text(encoding="utf-8", errors="replace")
                if len(text) > offset:
                    print(text[offset:], end="", flush=True)
                    offset = len(text)
            if done_path.is_file():
                done = read_json(done_path)
                collected = collect_result(job_id, done.get("collected_files", []))
                result_path = next((p for p in collected if p.name.endswith("result.json")), None)
                result = read_json(result_path, {}) if result_path else {}
                if result_path is None and done.get("exit_code") == 0:
                    raise RuntimeError("Colab job ended without its declared Agent 2 result artifact")
                return {"done": done, "result": result, "resultPath": str(result_path) if result_path else None}, result_path
        except OSError as exc:
            sync_retries += 1
            print(f"Drive sync read retry {sync_retries}/2: {exc}", flush=True)
            if sync_retries > 2:
                raise
        time.sleep(delay)
        delay = min(delay * 1.4, 20.0)
    raise TimeoutError(f"Timed out waiting for {job_id}; queue/results left intact for resumption")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submit", nargs="?")
    parser.add_argument("--id", required=True)
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--collect", nargs="+", required=True)
    parser.add_argument("--requires", nargs="*", default=[])
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--busy-timeout", type=int, default=7200)
    args = parser.parse_args()
    if not re.fullmatch(r"agent2_[a-zA-Z0-9_-]+", args.id):
        parser.error("--id must begin with agent2_")
    script_path = args.script.resolve()
    if not script_path.is_relative_to(ROOT / "scripts/agent2_colab"):
        parser.error("job scripts must be inside scripts/agent2_colab")
    script_text = script_path.read_text(encoding="utf-8")
    state = read_json(STATE, {}) or {}
    attempts = state.setdefault("retriesUsed", {}).get(args.id, 0)
    if attempts >= 3:
        raise SystemExit(f"Retry limit reached for {args.id}")
    state["experimentStatus"] = "SUBMITTING"
    state["currentExperiment"] = args.id
    state["retriesUsed"][args.id] = attempts + 1
    atomic_json(STATE, state)
    job_id = f"{args.id}_{utc_stamp()}_attempt{attempts + 1}"
    try:
        record, result_path = submit_once(args, script_text, job_id)
    except Exception as exc:
        state["experimentStatus"] = "RETRYABLE_FAILURE" if attempts < 2 else "FAILED"
        state["lastError"] = str(exc)
        state["activeJobId"] = job_id
        atomic_json(STATE, state)
        append_history(job_id, state["experimentStatus"], "pending", str(exc).replace("|", "/"))
        raise

    done, result = record["done"], record["result"]
    status = result.get("status", "FAILED")
    flips = result.get("triangleFlips")
    if status == "COMPLETE" and flips != 0:
        status = "REJECTED_NONZERO_FLIPS"
    if status == "SKIPPED_GATED":
        state.setdefault("skippedGated", []).append({"experiment": args.id, "reason": result.get("reason")})
    state["activeJobId"] = None
    state["experimentStatus"] = status
    state["lastResult"] = result
    if status == "COMPLETE":
        state.setdefault("completedExperiments", []).append(args.id)
    atomic_json(STATE, state)
    append_history(job_id, status, str(result_path or "pending"),
                   json.dumps(result.get("metrics", {}), sort_keys=True).replace("|", "/"))
    print(json.dumps({"job": job_id, "done": done, "result": result}, indent=2))
    return 0 if status in {"COMPLETE", "SKIPPED_GATED"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
