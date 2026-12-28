"""Metadata-only feasibility audit for HumanStereo and Multi4D.

This does not download dataset shards, images, papers, or weights. It records
Hub API metadata and Dataset Viewer size/split responses so a later, separately
authorized preview audit can be sized before any bytes are staged.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPOS = [
    ("asergiu/HumanStereo", "dataset"),
    ("asergiu/HumanStereoPreview", "dataset"),
    ("Ubisoft/ubisoft-laforge-multi4D", "dataset"),
]
OUT = Path("artifacts/agent2_research/agent2_w63_humanstereo_feasibility_result_v2.json")
UA = "FaceStudio-Agent2-Research/1.0 (metadata-only feasibility audit; no downloads)"


def get_json(url: str) -> dict | list:
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=25) as response:
        return json.load(response)


def safe_get(label: str, url: str, errors: list[dict]) -> object:
    try:
        return get_json(url)
    except Exception as exc:
        errors.append({"source": label, "url": url, "error": str(exc)})
        return None


def repo_record(repo: str, kind: str, errors: list[dict]) -> dict:
    quoted = urllib.parse.quote(repo, safe="/")
    api_kind = "datasets" if kind == "dataset" else "models"
    detail = safe_get("huggingface_hub", f"https://huggingface.co/api/{api_kind}/{quoted}?blobs=true", errors)
    if not isinstance(detail, dict):
        return {"id": repo, "metadata_error": True}

    card = detail.get("cardData") or {}
    siblings = detail.get("siblings") or []
    files = [item.get("rfilename", "") for item in siblings if item.get("rfilename")]
    sized_files = []
    for item in siblings:
        lfs = item.get("lfs") or {}
        size = lfs.get("size") or item.get("size")
        if isinstance(size, int):
            sized_files.append({"path": item.get("rfilename", ""), "bytes": size})
    largest_files = sorted(sized_files, key=lambda item: item["bytes"], reverse=True)[:15]
    record: dict = {
        "id": repo,
        "private": detail.get("private"),
        "gated": detail.get("gated"),
        "license": card.get("license") or card.get("license_name"),
        "last_modified": detail.get("lastModified"),
        "downloads": detail.get("downloads"),
        "tags": detail.get("tags", []),
        "card_fields": sorted(card.keys()),
        "files_count": len(files),
        "files_with_size": len(sized_files),
        "reported_total_bytes": sum(item["bytes"] for item in sized_files) if sized_files else None,
        "largest_files": largest_files,
        "file_names_only": files[:400],
        "files_truncated": len(files) > 400,
        "card_url": f"https://huggingface.co/{kind}/{repo}",
    }

    viewer = "https://datasets-server.huggingface.co/"
    for endpoint in ("splits", "size"):
        url = viewer + endpoint + "?" + urllib.parse.urlencode({"dataset": repo})
        record[f"viewer_{endpoint}"] = safe_get(f"dataset_viewer_{endpoint}", url, errors)
        time.sleep(0.2)
    return record


def main() -> None:
    errors: list[dict] = []
    records = [repo_record(repo, kind, errors) for repo, kind in REPOS]
    payload = {
        "campaign": "agent2_face_studio_3d_accuracy",
        "experiment": "agent2_w63_humanstereo_five_view_feasibility",
        "collected_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "public metadata only; no data shards, previews, model weights, or paper files downloaded",
        "decision_limits": [
            "Hub visibility does not establish permission beyond the stated license.",
            "Metadata cannot prove that five RGB views share a valid geometry target.",
            "Synthetic HumanStereo is not an independent physical-scan benchmark.",
            "No preview staging is allowed until storage and license checks pass.",
        ],
        "repositories": records,
        "errors": errors,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Repositories reviewed: {len(records)}; metadata errors: {len(errors)}")
    print(f"No dataset bytes downloaded. Result: {OUT}")
    for record in records:
        size = record.get("reported_total_bytes")
        size_text = f"{size / (1024 ** 3):.2f} GiB reported" if isinstance(size, int) else "size metadata unavailable"
        print(f"REPO {record['id']} gated={record.get('gated')} license={record.get('license')} files={record.get('files_count')} {size_text}")
    for error in errors:
        print(f"ERROR {error}")


if __name__ == "__main__":
    main()
