"""Audit model coverage and compare exact raw/denoised B0 replay on existing RDF."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/external_benchmarks"
RND = ROOT / "artifacts/rnd_signals"
PAPER = ROOT / "artifacts/paper_studies"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def normals(mesh, faces):
    a, b, c = np.moveaxis(mesh[faces], 1, 0)
    return np.cross(b-a, c-a)


def compare_denoising():
    from resolve_ratio_secant_gap import ANCHORS, ratio, ape

    result = {}
    with np.load(ROOT / "research-data/cgf-geometric-cache.npz", allow_pickle=False) as cache:
        faces = cache["triangles"].astype(int)
        nose = cache["region_labels"] == 3
        for split, prefix, n in (("rdf232", "tr", 232), ("rdf11", "va", 11)):
            rows = load(RND / f"fuseshape_landmark_denoiser_{split}.json")["rows"]
            index = {int(s): i for i, s in enumerate(cache[f"{prefix}_b_subject"])}
            assert len(rows) == n and {int(row["subject"]) for row in rows} == index.keys()
            scored = []
            for row in rows:
                i = index[int(row["subject"])]
                raw = np.asarray(row["rawPositionsCm"], float).reshape(468, 3)
                den = np.asarray(row["denoisedPositionsCm"], float).reshape(468, 3)
                target = cache[f"{prefix}_b_target"][i].astype(float)
                reference = float(cache[f"{prefix}_b_ref_ratio"][i])
                # Use the production raw output as the orientation reference.
                flipped = np.any(np.sum(normals(raw, faces)*normals(den, faces), axis=1) <= 0)
                if flipped:
                    den = raw.copy()
                assert np.all(np.sum(normals(raw, faces)*normals(den, faces), axis=1) > 0)
                def errors(mesh):
                    sq = np.sum((mesh-target)**2, axis=1)
                    return [10*np.sqrt(sq.mean()), 10*np.sqrt(sq[nose].mean()), ape(ratio(mesh[ANCHORS]), reference)]
                scored.append([errors(raw), errors(den), bool(flipped)])
            rng = np.random.default_rng(2026)
            ids = rng.integers(n, size=(10_000, n))
            raw = np.array([r[0] for r in scored])
            den = np.array([r[1] for r in scored])
            summary = {}
            for j, label in enumerate(("wholeRmseMm", "noseRmseMm", "directRatioApePercent")):
                delta = (den-raw)[:, j]
                summary[label] = {"rawMean": float(raw[:, j].mean()), "denoisedMean": float(den[:, j].mean()),
                                  "denoisedMinusRaw": float(delta.mean()),
                                  "ci95": np.quantile(delta[ids].mean(axis=1), [.025, .975]).tolist()}
            result[split] = {"n": n, "guardFallbackSubjects": sum(r[2] for r in scored),
                             "retainedTriangleFlips": 0, "summary": summary}
    return result


def main():
    models = ("B0", "VGGTFace-LapBA", "Wood-Prob3DMM-MV", "UV-GeoMLP-Fusion", "CGF-v6", "CGF-v8", "CGF-v9")
    prior = load(RND / "m3dfb_dense_metrology.json")
    coverage = {}
    for model in models:
        prior_splits = prior["splits"].get(model, {})
        slug = model.lower()
        exports = sorted({p.name for pattern in (f"{slug}*_predictions.json",)
                          for folder in (OUT, PAPER) for p in folder.glob(pattern)})
        checkpoints = [str(p.relative_to(ROOT)) for p in sorted(
            (ROOT / f"artifacts/{slug.replace('-', '_')}_checkpoints").glob("*.pt"))]
        coverage[model] = {"matchedPredictionExportsFound": exports, "localCheckpointFilesFound": checkpoints,
                           "priorDenseStudy": {name: {k: split[k] for k in ("subjects", "summary", "allTriangleFlips")}
                                               for name, split in prior_splits.items()}}
    staged_external = []
    for metadata_path in sorted((ROOT / "data/external_bench").glob("*/test_*_*.json")):
        try:
            metadata = load(metadata_path)
        except (json.JSONDecodeError, OSError):
            continue
        if not all(key in metadata for key in ("subjects", "vertexCount", "landmarksPerView")):
            continue
        if metadata["vertexCount"] != 5023 or metadata["landmarksPerView"] != 478:
            continue
        staged_external.append({"dataset": metadata.get("dataset", metadata_path.parent.name),
                                "split": metadata.get("split"), "viewRegime": metadata.get("viewRegime"),
                                "subjects": metadata["subjects"], "excludedIncomplete": metadata.get("excludedIncomplete", []),
                                "groundTruthStatus": metadata.get("groundTruthStatus", "unspecified"),
                                "anchorProvenance": metadata.get("anchorProvenance", "unspecified"),
                                "scoredModels": []})
    external_scores = {}
    cafca_scores_path = OUT / "cafca_mini_model_scores.json"
    if cafca_scores_path.is_file():
        cafca_scores = load(cafca_scores_path)
        assert cafca_scores["subjects"] == 5 and cafca_scores["trainingIdentityOverlap"] == 0
        assert cafca_scores["peakCudaAllocatedMiB"] < 2500
        assert cafca_scores["allTriangleFlips"] == 0
        assert all(row["triangleFlips"] == 0 for model_rows in cafca_scores["rows"].values()
                   for row in model_rows)
        assert cafca_scores["groundTruthStatus"].startswith("synthetic fitted FLAME")
        external_scores["cafca_mini"] = {"models": cafca_scores["modelsScored"],
                                          "bootstrapResamples": cafca_scores["bootstrapResamples"],
                                          "peakCudaAllocatedMiB": cafca_scores["peakCudaAllocatedMiB"],
                                          "summary": cafca_scores["summary"],
                                          "pairedDeltasVsB0": cafca_scores["pairedDeltasVsB0"],
                                          "pairedDeltasRayConsensusVsCGFv9":
                                              cafca_scores["pairedDeltasRayConsensusVsCGFv9"],
                                          "flipAudit": cafca_scores["flipAudit"],
                                          "micaRayConsensusAudit": cafca_scores["micaRayConsensusAudit"],
                                          "micaCheckpointSha256": cafca_scores["micaCheckpointSha256"],
                                          "micaInferenceProtocol": cafca_scores["micaInferenceProtocol"]}
        for record in staged_external:
            if record["dataset"] == "cafca_mini":
                record["scoredModels"] = cafca_scores["modelsScored"]
    output = {"protocol": "Existing exact production B0 replay, 10,000 paired resamples, locked targets for scoring only. Raw fallback on any orientation reversal.",
              "newExternalCohortsScored": sum(bool(row["scoredModels"]) for row in staged_external),
              "newExternalCohortsStaged": staged_external, "newExternalCohortScores": external_scores,
              "modelCoverage": coverage, "rdfDenoiserB0": compare_denoising(),
              "priorDenseStudy": {"artifact": "artifacts/rnd_signals/m3dfb_dense_metrology.json",
                                  "peakCudaAllocatedMiB": prior["peakCudaAllocatedMiB"]}}
    trifocal_path = OUT / "trifocal_landmark_denoising.json"
    if trifocal_path.is_file():
        trifocal = load(trifocal_path)
        assert trifocal["selfTest"]["passed"]
        assert trifocal["peakCudaAllocatedMiB"] < 2500 and trifocal["allTriangleFlips"] == 0
        assert {name: block["subjects"] for name, block in trifocal["summary"].items()} == {
            "rdf232": 232, "rdf11": 11, "cafca_mini": 5}
        assert all(row["retainedTriangleFlips"] == 0
                   for variants in trifocal["rows"].values()
                   for rows in variants.values() for row in rows)
        output["trifocalLandmarkDenoising"] = {
            "artifact": "artifacts/external_benchmarks/trifocal_landmark_denoising.json",
            "selfTest": trifocal["selfTest"], "bootstrapResamples": trifocal["bootstrapResamples"],
            "peakCudaAllocatedMiB": trifocal["peakCudaAllocatedMiB"],
            "allTriangleFlips": trifocal["allTriangleFlips"], "summary": trifocal["summary"]}
    consensus_artifact = OUT / "rdf_mica_ray_consensus.json"
    if consensus_artifact.exists():
        consensus = load(consensus_artifact)
        assert consensus["topologyFlips"] == 0 and consensus["peakCudaMiB"] < 2500
        assert len(consensus["rows"]) == 11
        output["rdfMicaConsensus"] = {
            key: consensus[key] for key in ("study", "cohort", "bootstrapResamples",
                                          "topologyFlips", "peakCudaMiB", "summary")
        }
    frozen_artifact = OUT / "rdf_locked_frozen_models.json"
    if frozen_artifact.exists():
        frozen = load(frozen_artifact)
        assert frozen["cohort"] == "RDF-11 locked only"
        b0 = frozen["models"]["B0"]["rows"]
        frozen_rows = {"B0": {int(row["subject"]): row for row in b0}}
        for model, block in frozen["models"].items():
            assert block["subjects"] == 11 and block["peakCudaMiB"] < 2500
            assert all(row["triangleFlips"] == 0 for row in block["rows"])
            frozen_rows[model] = {int(row["subject"]): row for row in block["rows"]}
            assert frozen_rows[model].keys() == frozen_rows["B0"].keys()
        pairs = {}
        for model in frozen["models"]:
            if model == "B0":
                continue
            common = ("predToScanMeanMm", "symmetricMeanMm", "centralSymmetricMeanMm",
                      "centralMeanCurvatureAbsErrorPerMm")
            indices = sorted(frozen_rows[model])
            draws = np.random.default_rng(378).integers(len(indices), size=(10000, len(indices)))
            metrics = {}
            for key in common:
                delta = np.array([frozen_rows[model][sid][key]-frozen_rows["B0"][sid][key] for sid in indices])
                metrics[key] = {"delta": float(delta.mean()),
                                "ci95": np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()}
            pairs[model] = metrics
        output["rdfLockedFrozenModels"] = {"protocol": frozen["protocol"], "models": frozen["models"],
                                           "pairedDenseMinusB0": pairs}
        if "CGF-v9-Full" in frozen_rows:
            rows = frozen_rows["CGF-v9-Full"].values()
            pn = np.array([row["pnReadoutApePercent"] for row in rows])
            direct = np.array([row["directRatioApePercent"] for row in rows])
            delta = pn-direct
            draws = np.random.default_rng(1771).integers(len(rows), size=(10_000, len(rows)))
            output["rdfLockedFrozenModels"]["v9CurvedReadoutMinusVertex"] = {
                "subjects": len(rows), "bootstrapResamples": 10_000, "pnMapePercent": float(pn.mean()),
                "directMapePercent": float(direct.mean()), "pairedDeltaPp": float(delta.mean()),
                "ci95Pp": np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()}
    lapba = {}
    for split, expected in (("oof", 232), ("locked", 11)):
        path = OUT / f"rdf_vggtface_lapba_{split}.json"
        if not path.exists():
            continue
        payload = load(path)
        assert payload["subjects"] == len({row["subject"] for row in payload["rows"]}) == expected
        assert payload["peakCudaMiB"] < 2500
        assert all(row[model]["triangleFlips"] == 0 for row in payload["rows"] for model in ("B0", "VGGTFace-LapBA"))
        lapba[split] = {key: payload[key] for key in (
            "subjects", "b0Fallbacks", "bootstrapResamples", "peakCudaMiB", "summary")}
    if lapba:
        output["rdfLapba"] = lapba
    scored = {}
    for slug, name in (("wood", "Wood-Prob3DMM-MV"), ("uv", "UV-GeoMLP-Fusion"),
                       ("uv_ray_consensus", "CGF-v5 Full + UV-GeoMLP"), ("v6", "CGF-v6-Full")):
        splits = {}
        for split, expected in (("oof", 232), ("locked", 11)):
            path = OUT / f"rdf_{slug}_{split}.json"
            if not path.exists():
                continue
            result = load(path)
            assert result["subjects"] == len({row["subject"] for row in result["rows"]}) == expected
            if slug == "uv_ray_consensus":
                assert result["topologyFlips"] == 0 and result["peakCudaMiB"] < 2500
            else:
                assert max(result["peakTrainingCudaMiB"], result["peakScoringCudaMiB"]) < 2500
                assert all(row[key]["triangleFlips"] == 0 for row in result["rows"] for key in ("B0", name))
            splits[split] = {key: value for key, value in result.items() if key != "rows"}
        if splits:
            scored[name] = splits
    if scored:
        output["rdfTrainedComparatorsAndConsensus"] = scored
    repeats = []
    repeat_paths = [OUT / f"rdf_v8_oof_repeat_{i}.json" for i in range(3)]
    for path in repeat_paths:
        if not path.exists():
            continue
        record = load(path)
        assert record["subjects"] == len({r["subject"] for r in record["rows"]}) == 232
        assert max(record["peakTrainingCudaMiB"], record["peakScoringCudaMiB"]) < 2500
        assert all(r[model]["triangleFlips"] == 0 for r in record["rows"] for model in ("B0", "CGF-v8-Full"))
        repeats.append((path.name, record))
    if repeats:
        output["rdfV8RepeatedOof"] = {"completedRepeats": len(repeats),
            "perRepeat": {path: {key: val for key, val in record.items() if key != "rows"}
                          for path, record in repeats}}
    if len(repeats) == 3:
        subjects = sorted(r["subject"] for r in repeats[0][1]["rows"])
        index = [{r["subject"]: r for r in result["rows"]} for _, result in repeats]
        assert all(set(rows) == set(subjects) for rows in index)
        draws = np.random.default_rng(822).integers(232, size=(10_000, 232))
        pooled = {}
        for key in repeats[0][1]["summary"]:
            baseline = np.array([index[0][sid]["B0"][key] for sid in subjects])
            assert all(np.allclose(baseline, [rows[sid]["B0"][key] for sid in subjects]) for rows in index)
            score = np.mean([[rows[sid]["CGF-v8-Full"][key] for sid in subjects] for rows in index], axis=0)
            delta = score-baseline
            pooled[key] = {"baseline": float(baseline.mean()), "model": float(score.mean()),
                           "pairedDelta": float(delta.mean()), "ci95": np.quantile(delta[draws].mean(axis=1), [.025,.975]).tolist()}
        output["rdfV8RepeatedOof"]["pooledBySubject"] = {
            "subjects": 232, "repeatsPerSubject": 3, "bootstrapResamples": 10_000, "summary": pooled}
    external_denoise = {}
    for name, filename in (
        ("B0", "external_existing_rank4_denoising.json"),
        ("CGF-v5.1-Full", "external_existing_rank4_cgf_v51.json"),
    ):
        path = OUT / filename
        if not path.exists():
            continue
        study = load(path)
        assert study["bootstrapResamples"] == 10_000
        for group, pool in study["pools"].items():
            matched = {row["subject"] for key, rows in study["cohorts"].items()
                       if key.startswith(group) for row in rows}
            assert len(matched) == pool["subjects"]
        if name != "B0":
            assert study["triangleFlips"] == 0 and study["peakCudaMiB"] < 2500
        external_denoise[name] = study["pools"]
    if external_denoise:
        output["existingExternalDenoiserRatioOnly"] = external_denoise
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "expanded_benchmark_progress.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
