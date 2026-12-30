"""Summarize HumanStereoPreview file types and session grouping from Hub metadata only."""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = "asergiu/HumanStereoPreview"
OUT = Path("artifacts/agent2_research/agent2_w63_preview_structure_result.json")
UA = "FaceStudio-Agent2-Research/1.0 (metadata-only file inventory; no downloads)"
PREFIXES = sorted(
    (
        "depth_map_phys_left", "depth_map_phys_right", "depth_map_norm_left",
        "depth_map_norm_right", "normal_map_left", "normal_map_right",
        "image_left", "image_right", "mask_left", "mask_right",
        "calibration", "metadata",
    ),
    key=len,
    reverse=True,
)


def main() -> None:
    url = f"https://huggingface.co/api/datasets/{urllib.parse.quote(REPO, safe='/')}?blobs=true"
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=60) as response:
        detail = json.load(response)

    type_counts: Counter[str] = Counter()
    sessions: dict[str, set[str]] = defaultdict(set)
    subject_sessions: Counter[str] = Counter()
    subject_ids: set[str] = set()
    unclassified: Counter[str] = Counter()
    mesh_files: list[str] = []
    reported_sizes: dict[str, int] = {}

    for item in detail.get("siblings", []):
        path = item.get("rfilename", "")
        if not path:
            continue
        parts = path.split("/")
        subject = parts[0] if len(parts) > 1 else "<root>"
        basename = parts[-1]
        suffix = Path(basename).suffix.lower()
        if suffix in {".ply", ".obj", ".stl", ".glb", ".gltf", ".mesh"}:
            mesh_files.append(path)

        found = False
        for prefix in PREFIXES:
            marker = prefix + "_"
            if not basename.startswith(marker):
                continue
            stem = basename[len(marker):].rsplit(".", 1)[0]
            identity_marker = f"_{subject}_"
            if identity_marker in stem:
                location, tail = stem.split(identity_marker, 1)
                session_key = f"{subject}|{location}|{tail}"
                sessions[session_key].add(prefix)
                subject_ids.add(subject)
            else:
                unclassified[prefix] += 1
            type_counts[prefix] += 1
            found = True
            break
        if not found:
            unclassified[suffix or "<no extension>"] += 1

        lfs = item.get("lfs") or {}
        size = lfs.get("size") or item.get("size")
        if isinstance(size, int):
            reported_sizes[path] = size

    by_subject: Counter[str] = Counter()
    complete_rgb = 0
    complete_depth = 0
    complete_normals = 0
    complete_masks = 0
    calibrated = 0
    for key, kinds in sessions.items():
        subject = key.split("|", 1)[0]
        by_subject[subject] += 1
        complete_rgb += {"image_left", "image_right"}.issubset(kinds)
        complete_depth += {"depth_map_phys_left", "depth_map_phys_right"}.issubset(kinds)
        complete_normals += {"normal_map_left", "normal_map_right"}.issubset(kinds)
        complete_masks += {"mask_left", "mask_right"}.issubset(kinds)
        calibrated += any(kind.startswith("calibration") for kind in kinds)

    payload = {
        "campaign": "agent2_face_studio_3d_accuracy",
        "experiment": "agent2_w63_preview_structure_audit",
        "collected_utc": datetime.now(timezone.utc).isoformat(),
        "repo": REPO,
        "scope": "Hub filename and byte-size metadata only; no dataset bytes downloaded",
        "repository_file_count": len(detail.get("siblings", [])),
        "reported_total_bytes": sum(reported_sizes.values()) if reported_sizes else None,
        "subject_folder_count": len(subject_ids),
        "session_count": len(sessions),
        "sessions_per_subject": {"min": min(by_subject.values(), default=0), "median": sorted(by_subject.values())[len(by_subject) // 2] if by_subject else 0, "max": max(by_subject.values(), default=0)},
        "complete_session_components": {
            "rgb_left_right_pairs": int(complete_rgb),
            "metric_depth_left_right_pairs": int(complete_depth),
            "normal_left_right_pairs": int(complete_normals),
            "mask_left_right_pairs": int(complete_masks),
            "sessions_with_calibration_file": int(calibrated),
        },
        "file_type_counts": dict(sorted(type_counts.items())),
        "unclassified_counts": dict(sorted(unclassified.items())),
        "mesh_file_count": len(mesh_files),
        "mesh_file_examples": mesh_files[:20],
        "subjects_with_at_least_three_complete_rgb_pairs": sum(
            1 for subject in subject_ids
            if sum(
                {"image_left", "image_right"}.issubset(kinds)
                for key, kinds in sessions.items()
                if key.split("|", 1)[0] == subject
            ) >= 3
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    print(f"No data downloaded. Result: {OUT}", flush=True)


if __name__ == "__main__":
    main()
