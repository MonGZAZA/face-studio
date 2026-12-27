"""Colab inline entrypoint: verify Agent 2 payloads, unpack, and run the L4 study."""
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

BRIDGE = Path("/content/drive/MyDrive/face-studio-colab")
WORKSPACE = Path("/content/workspace")
inventory_path = BRIDGE / "data/agent2_3dwf_payload_manifest.json"
inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
packages = {item["name"]: item for item in inventory["packages"]}
paths = {
    "agent2_3dwf_code_bundle.zip": BRIDGE / "code/agent2_3dwf_code_bundle.zip",
    "agent2_3dwf_payload.zip": BRIDGE / "data/agent2_3dwf_payload.zip",
}
for name, path in paths.items():
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != packages[name]["sha256"]:
        raise RuntimeError(f"Agent 2 payload SHA-256 mismatch: {name}")
    print(f"verified {name} sha256={digest}", flush=True)

for name, destination in (
    ("agent2_3dwf_code_bundle.zip", WORKSPACE),
    ("agent2_3dwf_payload.zip", WORKSPACE),
):
    with zipfile.ZipFile(paths[name]) as archive:
        archive.extractall(destination)
    print(f"extracted {name}", flush=True)

cache = WORKSPACE / "research-data/cgf-geometric-cache.npz"
if not cache.is_file():
    raise FileNotFoundError(f"Worker geometric cache not staged: {cache}")
result = subprocess.run(
    [sys.executable, "-u", "scripts/agent2_colab/score_3dwf_l4.py"],
    cwd=WORKSPACE, check=True,
)
print(f"3DWF L4 scoring finished with exit {result.returncode}", flush=True)
