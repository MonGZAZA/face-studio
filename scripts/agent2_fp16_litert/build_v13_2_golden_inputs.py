#!/usr/bin/env python3
"""Rebuild the missing model inputs for the Agent 1 v13.2 golden fixture.

This script is CPU-only and does not modify Agent 1 artifacts. It writes an
Agent 2 supplement containing xGeom, SH9 summaries, and X0 for the three
subjects named by READY_FOR_BROWSER/golden_parity_fixture.json.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts" / "cgf_v13_2_glr"
READY = ART / "READY_FOR_BROWSER"
CACHE_PATH = ART / "v13_2_multienv_dev_cache.npz"
SHADING_PATH = ROOT / "artifacts" / "agent2_colab_explorer" / "agent2_wave3_shading_vertex_features.npz"
GEO_PATH = ART / "W_geo_canonical_v13_2.npz"
OUTPUT_PATH = ROOT / "artifacts" / "agent2_fp16_litert" / "v13_2_golden_inputs_supplement.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    fixture = json.loads((READY / "golden_parity_fixture.json").read_text(encoding="utf-8"))
    model_path = READY / "cgf-net-v13.2-glr.bin"
    cache = np.load(CACHE_PATH, allow_pickle=False)
    shading = np.load(SHADING_PATH, allow_pickle=False)
    geometry = np.load(GEO_PATH, allow_pickle=False)
    cache_rows = {int(subject): i for i, subject in enumerate(cache["tr_sids"])}
    shading_rows = {int(subject): i for i, subject in enumerate(shading["tr_subject"])}
    canonical_663 = geometry["canon_663"].astype(np.float32)

    samples = []
    for fixture_sample in fixture["samples"]:
        subject_id = int(fixture_sample["subjectId"])
        if subject_id not in cache_rows or subject_id not in shading_rows:
            raise ValueError(f"Subject {subject_id} is missing from a source feature cache")

        cache_row = cache_rows[subject_id]
        shading_row = shading_rows[subject_id]
        prefix = "env0_clean5"
        points_663 = cache[f"{prefix}_P663"][cache_row].astype(np.float32)
        log_eigenvalues = np.log(np.clip(cache[f"{prefix}_lam"][cache_row], 1e-6, 1e6)).astype(np.float32)
        nasal_obs = cache[f"{prefix}_nobs"][cache_row].astype(np.float32)
        z_cam = cache[f"{prefix}_zcam"][cache_row].astype(np.float32)
        x_geom = np.concatenate(
            [(points_663 - canonical_663).reshape(-1), log_eigenvalues, nasal_obs, z_cam]
        ).astype(np.float32)

        shading_vertices = shading["tr_features"][shading_row].astype(np.float32)
        sh9_summary = np.concatenate(
            [shading_vertices.mean(axis=0), shading_vertices.std(axis=0)]
        ).astype(np.float32)
        x0 = cache[f"{prefix}_X0"][cache_row].astype(np.float32)

        if x_geom.shape != (2676,) or sh9_summary.shape != (36,) or x0.shape != (468, 3):
            raise ValueError(f"Unexpected feature shape for subject {subject_id}")
        if np.max(np.abs(z_cam - np.asarray(fixture_sample["zCam"], dtype=np.float32))) >= 1e-5:
            raise ValueError(f"zCam mismatch for subject {subject_id}")
        if np.max(np.abs(nasal_obs - np.asarray(fixture_sample["nasalObs"], dtype=np.float32))) >= 1e-5:
            raise ValueError(f"nasalObs mismatch for subject {subject_id}")

        samples.append(
            {
                "subjectId": subject_id,
                "xGeom": x_geom.tolist(),
                "sh9Summary": sh9_summary.tolist(),
                "x0CmFlat": x0.reshape(-1).tolist(),
            }
        )

    document = {
        "description": (
            "Agent 2 CPU-reconstructed v13.2 forward inputs supplement. It restores xGeom, "
            "SH9 summary, and per-sample X0 omitted from Agent 1 golden_parity_fixture.json. "
            "This contains inputs only, not a prediction or parity result."
        ),
        "sourceHashes": {
            "modelBin": sha256(model_path),
            "cache": sha256(CACHE_PATH),
            "shading": sha256(SHADING_PATH),
            "geometry": sha256(GEO_PATH),
        },
        "featureContract": (
            "xGeom = concat(flat(P663 - canon_663), log(clip(lam, 1e-6, 1e6)), "
            "nasalObs, zCam), dimension 2676. sh9Summary = concat(mean(tr_features over "
            "468 vertices), std(tr_features over 468 vertices)), dimension 36."
        ),
        "samples": samples,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size} bytes) for {len(samples)} subjects")


if __name__ == "__main__":
    main()
