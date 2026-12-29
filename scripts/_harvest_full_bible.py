"""Step A — Read-only full repository harvester for the Face Studio Technical Bible.

Crawls research/, src/, scripts/, artifacts/, docs/, public/models/, .agents/skills/,
git log, Python AST, TypeScript exports, PyTorch checkpoints, and .npz cache schemas.
Saves artifacts/project_bible/_harvest_manifest.json without modifying any repo files.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "project_bible"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def harvest_git_log(limit: int = 120) -> list[str]:
    try:
        out = subprocess.check_output(
            ["git", "log", f"--pretty=format:%h | %ad | %s", "--date=short", "-n", str(limit)],
            cwd=str(ROOT),
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return [line.strip() for line in out.splitlines() if line.strip()]
    except Exception as exc:
        return [f"git log error: {exc}"]


def harvest_file_tree(dirs: tuple[str, ...]) -> dict[str, list[dict]]:
    tree: dict[str, list[dict]] = {}
    for d in dirs:
        bp = ROOT / d
        rows = []
        if bp.exists():
            for p in sorted(bp.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and "node_modules" not in p.parts:
                    rows.append({
                        "path": str(p.relative_to(ROOT)).replace("\\", "/"),
                        "bytes": int(p.stat().st_size),
                    })
        tree[d] = rows
    return tree


def harvest_python_ast(rel_path: str) -> dict:
    p = ROOT / rel_path
    if not p.exists():
        return {"path": rel_path, "exists": False}
    src = p.read_text(encoding="utf-8", errors="replace")
    mod = ast.parse(src)
    classes, funcs, consts = [], [], []
    for node in mod.body:
        if isinstance(node, ast.ClassDef):
            methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
            classes.append({
                "name": node.name,
                "line": node.lineno,
                "methods": methods,
                "doc": (ast.get_docstring(node) or "").splitlines()[0] if ast.get_docstring(node) else "",
            })
        elif isinstance(node, ast.FunctionDef):
            args = [a.arg for a in node.args.args]
            funcs.append({
                "name": node.name,
                "line": node.lineno,
                "args": args,
                "doc": (ast.get_docstring(node) or "").splitlines()[0] if ast.get_docstring(node) else "",
            })
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id.isupper():
                    consts.append({"name": t.id, "line": node.lineno})
    return {
        "path": rel_path,
        "exists": True,
        "lines": len(src.splitlines()),
        "bytes": int(p.stat().st_size),
        "classes": classes,
        "functions": funcs,
        "constants": consts,
    }


def harvest_ts_exports(rel_path: str) -> dict:
    p = ROOT / rel_path
    if not p.exists():
        return {"path": rel_path, "exists": False}
    src = p.read_text(encoding="utf-8", errors="replace")
    funcs = re.findall(r"export\s+(?:async\s+)?function\s+([A-Za-z0-9_]+)\s*\(([^)]*)\)", src)
    ifaces = re.findall(r"export\s+(?:interface|type)\s+([A-Za-z0-9_]+)", src)
    consts = re.findall(r"export\s+const\s+([A-Za-z0-9_]+)", src)
    return {
        "path": rel_path,
        "exists": True,
        "lines": len(src.splitlines()),
        "bytes": int(p.stat().st_size),
        "functions": [{"name": n, "sig": s.strip().replace("\n", " ")[:120]} for n, s in funcs],
        "interfaces": sorted(set(ifaces)),
        "constants": sorted(set(consts)),
    }


def inspect_pt_checkpoint(rel_path: str) -> dict:
    p = ROOT / rel_path
    if not p.exists():
        return {"path": rel_path, "exists": False}
    ck = torch.load(p, map_location="cpu", weights_only=False)
    tensors = []
    meta_keys = []

    def _walk(obj, prefix: str = ""):
        if isinstance(obj, torch.Tensor):
            t = obj.detach().float()
            tensors.append({
                "key": prefix,
                "shape": list(obj.shape),
                "dtype": str(obj.dtype),
                "numel": int(obj.numel()),
                "bytes": int(obj.numel() * obj.element_size()),
                "min": round(float(t.min().item()), 6) if obj.numel() > 0 else 0.0,
                "max": round(float(t.max().item()), 6) if obj.numel() > 0 else 0.0,
                "l2": round(float(torch.linalg.norm(t.reshape(-1)).item()), 6) if obj.numel() > 0 else 0.0,
            })
        elif isinstance(obj, dict):
            for k, v in obj.items():
                kp = f"{prefix}.{k}" if prefix else str(k)
                if isinstance(v, (torch.Tensor, dict)):
                    _walk(v, kp)
                elif isinstance(v, (int, float, str, bool)) or v is None:
                    meta_keys.append({"key": kp, "value": v})
                elif isinstance(v, list) and len(v) <= 16:
                    meta_keys.append({"key": kp, "value": v})
                else:
                    meta_keys.append({"key": kp, "value": f"<{type(v).__name__} len={len(v) if hasattr(v, '__len__') else 'N/A'}>"})

    _walk(ck)
    return {
        "path": rel_path,
        "exists": True,
        "fileBytes": int(p.stat().st_size),
        "tensorCount": len(tensors),
        "totalTensorBytes": sum(t["bytes"] for t in tensors),
        "tensors": tensors,
        "metadata": meta_keys,
    }


def inspect_prod_bin_meta() -> dict:
    meta_p = ROOT / "public" / "models" / "cgf-net-v11.2.meta.json"
    bin_p = ROOT / "public" / "models" / "cgf-net-v11.2.bin"
    if not meta_p.exists() or not bin_p.exists():
        return {"exists": False}
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    return {
        "exists": True,
        "metaBytes": int(meta_p.stat().st_size),
        "binBytes": int(bin_p.stat().st_size),
        "topKeys": list(meta.keys()),
        "metaVersion": meta.get("version") or meta.get("model_name") or "cgf-net-v11.2",
        "weightManifest": meta.get("tensors") or meta.get("weights") or meta.get("blobs") or list(meta.keys()),
    }


def inspect_npz_schema(rel_path: str) -> dict:
    p = ROOT / rel_path
    if not p.exists():
        return {"path": rel_path, "exists": False}
    z = np.load(p, allow_pickle=True)
    keys = []
    for k in sorted(z.files):
        a = z[k]
        keys.append({
            "key": k,
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "bytes": int(a.nbytes),
        })
    return {
        "path": rel_path,
        "exists": True,
        "fileBytes": int(p.stat().st_size),
        "keys": keys,
    }


def main():
    print("=== HARVESTING FACE STUDIO TECHNICAL BIBLE MANIFEST ===")
    py_targets = [
        "research/cgf_net.py",
        "research/v12_stage2_solvers/modules.py",
        "research/cgf_v12_complete/cgf_v12.py",
        "research/colab_bridge.py",
    ]
    ts_targets = [
        "src/research/cgfNet.ts",
        "src/reconstruct/cgfProduction.ts",
        "src/reconstruct/reconstruct.ts",
        "src/research/captureGuidance.ts",
        "src/scan/burstMedian.ts",
        "src/app/useStudioEngine.ts",
        "src/app/StudioWorkspace.tsx",
        "src/app/CaptureView.tsx",
    ]
    npz_targets = [
        "research-data/cgf-geometric-cache.npz",
        "artifacts/v7_campaign/rgb_patches_cache.npz",
        "artifacts/v9_campaign/rdf_5023_scan_cache.npz",
        "artifacts/v10_campaign/wild_3d_multidomain_cache.npz",
        "artifacts/v10_campaign/iris_478_cache.npz",
        "artifacts/v10_campaign/sealed_blind_vault.npz",
    ]
    pt_targets = [
        "artifacts/cgf_v12_complete/CGF-v12-Frozen.pt",
        "artifacts/v12_stage3_stack/CGF-v12-Apex-Frozen.pt",
        "artifacts/cgf_v11_2_checkpoints/CGF-v11.2-Full.pt",
    ]

    manifest = {
        "generatedUtc": datetime.now(timezone.utc).isoformat(),
        "gitLog": harvest_git_log(120),
        "fileTree": harvest_file_tree(("research", "src", "scripts", "public", ".agents/skills", "docs", "artifacts")),
        "pythonAst": [harvest_python_ast(p) for p in py_targets],
        "tsExports": [harvest_ts_exports(p) for p in ts_targets],
        "prodBinMeta": inspect_prod_bin_meta(),
        "ptCheckpoints": [inspect_pt_checkpoint(p) for p in pt_targets],
        "npzSchemas": [inspect_npz_schema(p) for p in npz_targets],
    }
    out_p = OUT_DIR / "_harvest_manifest.json"
    out_p.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(f"Manifest saved -> {out_p} ({out_p.stat().st_size:,} bytes)")
    print("File counts:", {k: len(v) for k, v in manifest["fileTree"].items()})
    print("Git log entries:", len(manifest["gitLog"]))


if __name__ == "__main__":
    main()
