"""Metadata-only scout for public 3D face/head data and recent arXiv work.

No dataset files, model weights, or papers are downloaded. Intended to run as an
inline Colab bridge payload; source remains under scripts/agent2_research.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

OUT = Path("artifacts/agent2_research/agent2_w62_scout_result.json")
UA = "FaceStudio-Agent2-Research/1.0 (public metadata discovery; no downloads)"
HF_QUERIES = [
    "3d face", "face scan", "3d head", "FLAME face", "multiview face",
    "FaceScape", "RealDenseFace", "Ava256",
]
ARXIV_QUERIES = [
    'all:"3D face reconstruction"',
    'all:"3D head reconstruction"',
    'all:"multi-view face"',
]
NS = {"a": "http://www.w3.org/2005/Atom"}


def fetch_json(url: str) -> dict | list:
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=25) as response:
        return json.load(response)


def fetch_text(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8", "replace")


def api_gated(value: object) -> bool:
    return value is True or (isinstance(value, str) and value.lower() not in ("", "false", "none"))


def hf_scout() -> tuple[list[dict], list[dict]]:
    hits: dict[str, set[str]] = {}
    errors: list[dict] = []
    for query in HF_QUERIES:
        url = "https://huggingface.co/api/datasets?" + urllib.parse.urlencode(
            {"search": query, "limit": 30, "full": "true"}
        )
        try:
            rows = fetch_json(url)
            for row in rows if isinstance(rows, list) else []:
                repo = row.get("id")
                if repo:
                    hits.setdefault(repo, set()).add(query)
        except Exception as exc:  # Preserve partial discovery if one query fails.
            errors.append({"source": "huggingface", "query": query, "error": str(exc)})
        time.sleep(0.25)

    datasets: list[dict] = []
    for repo, matched in sorted(hits.items()):
        try:
            detail = fetch_json(f"https://huggingface.co/api/datasets/{urllib.parse.quote(repo, safe='/')}")
            card = detail.get("cardData") or {}
            siblings = detail.get("siblings") or []
            files = [x.get("rfilename", "") for x in siblings if x.get("rfilename")]
            gated = api_gated(detail.get("gated"))
            private = bool(detail.get("private", False))
            license_value = card.get("license") or card.get("license_name")
            datasets.append({
                "id": repo,
                "matched_queries": sorted(matched),
                "private": private,
                "gated": detail.get("gated"),
                "eligible_for_public_review": not private and not gated,
                "license": license_value,
                "license_other": card.get("license_name"),
                "last_modified": detail.get("lastModified"),
                "downloads": detail.get("downloads"),
                "tags": detail.get("tags", []),
                "card_data_fields": sorted(card.keys()),
                "file_names_only": files[:250],
                "files_truncated": len(files) > 250,
                "metadata_url": f"https://huggingface.co/datasets/{repo}",
            })
        except Exception as exc:
            errors.append({"source": "huggingface", "repo": repo, "error": str(exc)})
        time.sleep(0.2)
    return datasets, errors


def arxiv_scout() -> tuple[list[dict], list[dict]]:
    found: dict[str, dict] = {}
    errors: list[dict] = []
    for query in ARXIV_QUERIES:
        params = urllib.parse.urlencode({
            "search_query": query,
            "start": 0,
            "max_results": 50,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        })
        try:
            root = ET.fromstring(fetch_text("https://export.arxiv.org/api/query?" + params))
            for entry in root.findall("a:entry", NS):
                paper_id = (entry.findtext("a:id", default="", namespaces=NS).rsplit("/", 1)[-1])
                published = entry.findtext("a:published", default="", namespaces=NS)
                if not paper_id or not published.startswith(("2024", "2025", "2026")):
                    continue
                record = found.setdefault(paper_id, {
                    "id": paper_id,
                    "title": " ".join(entry.findtext("a:title", default="", namespaces=NS).split()),
                    "published": published,
                    "updated": entry.findtext("a:updated", default="", namespaces=NS),
                    "authors": [a.findtext("a:name", default="", namespaces=NS) for a in entry.findall("a:author", NS)],
                    "abstract": " ".join(entry.findtext("a:summary", default="", namespaces=NS).split()),
                    "categories": [c.attrib.get("term", "") for c in entry.findall("a:category", NS)],
                    "url": f"https://arxiv.org/abs/{paper_id}",
                    "matched_queries": [],
                })
                record["matched_queries"].append(query)
        except Exception as exc:
            errors.append({"source": "arxiv", "query": query, "error": str(exc)})
        time.sleep(3.0)  # Respect the public API's request cadence.
    return sorted(found.values(), key=lambda x: x["published"], reverse=True), errors


def main() -> None:
    datasets, hf_errors = hf_scout()
    papers, arxiv_errors = arxiv_scout()
    payload = {
        "campaign": "agent2_face_studio_3d_accuracy",
        "experiment": "agent2_w62_open_3d_benchmark_discovery",
        "collected_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "public metadata only; no archives, weights, gated data, or PDFs downloaded",
        "huggingface_queries": HF_QUERIES,
        "huggingface_datasets": datasets,
        "arxiv_queries": ARXIV_QUERIES,
        "arxiv_papers_2024_2026": papers,
        "errors": hf_errors + arxiv_errors,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"HF metadata candidates: {len(datasets)}; ungated/public metadata: {sum(x['eligible_for_public_review'] for x in datasets)}")
    print(f"arXiv records (2024-2026): {len(papers)}; request errors: {len(payload['errors'])}")
    print(f"No data downloaded. Result: {OUT}")
    for item in datasets:
        print(f"DATASET {item['id']} gated={item['gated']} license={item['license']} files={len(item['file_names_only'])}")
    for error in payload["errors"]:
        print(f"ERROR {error}")


if __name__ == "__main__":
    main()
