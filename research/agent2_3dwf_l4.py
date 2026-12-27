"""Agent 2 entrypoint for the 3DWF surface transfer evaluation on Colab L4."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import torch

BRIDGE = Path("/content/drive/MyDrive/face-studio-colab")
ROOT = Path("/content/workspace")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    if not torch.cuda.is_available() or "L4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("This Agent 2 experiment requires the Colab NVIDIA L4")
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    if vram < 20:
        raise RuntimeError(f"Expected approximately 22 GiB VRAM, got {vram:.2f} GiB")

    inventory = json.loads((BRIDGE / "data/agent2_3dwf_payload_manifest.json").read_text(encoding="utf-8"))
    package_by_name = {item["name"]: item for item in inventory["packages"]}
    packages = {
        "agent2_3dwf_code_bundle.zip": BRIDGE / "code/agent2_3dwf_code_bundle.zip",
        "agent2_3dwf_payload.zip": BRIDGE / "data/agent2_3dwf_payload.zip",
    }
    for name, path in packages.items():
        expected = package_by_name[name]["sha256"]
        deadline = time.monotonic() + 300
        digest = "missing"
        while time.monotonic() < deadline:
            if path.is_file():
                digest = sha256(path)
                if digest == expected:
                    break
            print(f"Waiting for Drive sync of {name}: observed={digest}", flush=True)
            time.sleep(5)
        if digest != expected:
            raise RuntimeError(f"Agent 2 payload hash mismatch: {name}")
        with zipfile.ZipFile(path) as archive:
            archive.extractall(ROOT)
        print(f"Verified and unpacked {name}", flush=True)

    if not (ROOT / "research-data/cgf-geometric-cache.npz").is_file():
        raise FileNotFoundError("The worker did not stage cgf-geometric-cache.npz")
    result = subprocess.run(
        [sys.executable, "-u", "scripts/agent2_colab/score_3dwf_l4.py"], cwd=ROOT, check=True,
    )
    print(f"Agent 2 3DWF L4 evaluation finished: exit={result.returncode}", flush=True)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
