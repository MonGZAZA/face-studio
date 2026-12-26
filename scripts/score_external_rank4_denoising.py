"""Test exact B0 rank-4 denoising on existing five-view external ratio cohorts."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from resolve_ratio_secant_gap import ANCHORS, OUT, PAPER, ROOT, ape, ratio
from rnd_landmark_epipolar_denoiser import robust_rank4_denoise

DATA = ROOT / "research-data"
STAGE = ROOT / "data/external_bench/denoising_replay"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def references(cohort, directory):
    if cohort.startswith("pan-shot"):
        return {int(s): float(r["ratio"]) for s, r in read(directory / "reference-results.json")["subjects"].items()
                if r.get("ratio") is not None and np.isfinite(r["ratio"]) and r["ratio"] > 0}
    ref = directory / "reference-ratios.json"
    if ref.exists():
        return {int(r["subject"]): float(r["reference"]["ratio"]) for r in read(ref)["rows"]}
    key = {"multiface-expansion": "multiface_expansion_cameras", "multiface-holdout": "multiface_heldout_cameras"}[cohort]
    return {int(sid): float(row["reference"]["measurements"][2])
            for sid, row in read(DATA / "cross-dataset-ratios.json")[key].items()}


def main():
    experiment = {}
    payload = []
    for cohort in ("multiface-holdout", "multiface-expansion", "multiface-fresh-v1", "multiface-fresh-v2", "pan-shot", "pan-shot-final"):
        directory = DATA / cohort
        manifest = directory / "input-manifest.json"
        spec = {int(r["subject"]): r for r in read(manifest)["rows"]}
        replay = read(directory / "face-studio-replay.json")
        assert replay["manifestSha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
        reference = references(cohort, directory)
        experiment[cohort] = []
        for row in replay["rows"]:
            sid = int(row["subject"])
            if sid not in reference or not row.get("landmarks") or len(row["landmarks"]) != 5:
                continue
            spatial = [np.asarray(item, dtype=np.float32).reshape(-1, 3) for item in row["landmarks"] if item]
            if len(spatial) != 5 or any(len(view)<468 for view in spatial):
                continue
            xyz = np.stack([view[:468] for view in spatial])
            hashes = []
            size = []
            for v in range(5):
                filename = directory / "captures" / str(sid) / f"{v}.png"
                hashes.append(hashlib.sha256(filename.read_bytes()).hexdigest())
                with Image.open(filename) as image:
                    size.append(image.size)
            assert hashes == row["sha256"]
            documented = [view["sha256"] for view in spec[sid]["photos"]]
            assert hashes == documented
            estimate, _ = robust_rank4_denoise(xyz[:, :, :2])
            denoised = xyz.copy()
            denoised[:, :, :2] = estimate
            experiment[cohort].append((sid, reference[sid], len(payload)))
            for candidate in (xyz, denoised):
                payload.append({"views":[{"landmarks":candidate[v].tolist(), "width":size[v][0],
                                          "height":size[v][1], "weight":1.5 if v == 0 else 1.0} for v in range(5)]})
    STAGE.mkdir(parents=True, exist_ok=True)
    data, out = STAGE / "input.json", STAGE / "meshes.f32"
    data.write_text(json.dumps({"rows":payload}, separators=(",", ":")), encoding="utf-8")
    subprocess.run(["node", str(ROOT/"scripts/replay_exact_fuseshape_node.mjs"), str(data), str(out)],
                   cwd=ROOT, check=True)
    all_meshes = np.fromfile(out, dtype=np.float32).reshape(len(payload), 6, 468, 3)[:, 0].astype(float)
    with np.load(DATA / "cgf-geometric-cache.npz", allow_pickle=False) as cache:
        faces = cache["triangles"]
    def normal(mesh):
        a,b,c = np.moveaxis(mesh[faces], 1, 0)
        return np.cross(b-a, c-a)
    results = {}
    for cohort, samples in experiment.items():
        rows = []
        for sid, reference, location in samples:
            raw, den = all_meshes[location:location+2]
            flips = int(np.count_nonzero(np.sum(normal(raw)*normal(den), axis=1) <= 0))
            if flips:
                den = raw
            assert np.all(np.sum(normal(raw)*normal(den), axis=1) > 0)
            rows.append({"subject":sid,"rawApePercent":float(ape(ratio(raw[ANCHORS]),reference)),
                         "denoisedApePercent":float(ape(ratio(den[ANCHORS]),reference)),
                         "rawDenoisedFlipsBeforeFallback":flips})
        results[cohort] = rows
    pools = {}
    for group in ("multiface","pan-shot"):
        rows = [r for cohort, members in results.items() if cohort.startswith(group) for r in members]
        assert rows and len({r["subject"] for r in rows}) == len(rows)
        raw = np.array([r["rawApePercent"] for r in rows])
        den = np.array([r["denoisedApePercent"] for r in rows])
        delta = den-raw
        bins = np.random.default_rng(1991).integers(len(rows), size=(10000, len(rows)))
        pools[group] = {"subjects":len(rows), "rawMape":float(raw.mean()), "denoisedMape":float(den.mean()),
                        "pairedDeltaPp":float(delta.mean()), "ci95Pp":np.quantile(delta[bins].mean(axis=1), [.025,.975]).tolist(),
                        "guardFallbacks":sum(bool(r["rawDenoisedFlipsBeforeFallback"]) for r in rows)}
    path=OUT.parent/"external_existing_rank4_denoising.json"
    path.write_text(json.dumps({"study":"Frozen B0 raw versus robust rank-4 plus pairwise epipolar denoising",
        "references":{"multiface":"input-exclusive landmark triangulation", "pan-shot":"independent Kinect reference ratios"},
        "bootstrapResamples":10000,"pools":pools,"cohorts":results}, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
