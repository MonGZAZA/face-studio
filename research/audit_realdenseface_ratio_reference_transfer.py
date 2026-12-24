"""Audit scan-atlas versus mapped Face Studio endpoint locations."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from score_realdenseface_calibrated_uv_triangulation import DATA, TARGETS_PATH
from prepare_realdenseface_shape_targets import similarity_transform, ANCHOR_IDS

OUT = DATA / "realdenseface-ratio-reference-transfer-audit.json"
NAMES = ("alarRight", "alarLeft", "innerEyeRight", "innerEyeLeft")


def audit_rows(rows: list[dict]) -> dict:
    per_subject = []
    distances = {name: [] for name in NAMES}
    width_delta, eye_delta, ratio_ape = [], [], []
    for row in rows:
        source = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
        mapped = np.asarray(row["targetPositionsCm"], dtype=np.float64).reshape(468, 3) * 10.
        anchors = np.asarray(row["referencePointsWorld"], dtype=np.float64)
        rotation, scale, translation = similarity_transform(source[ANCHOR_IDS], anchors)
        mapped_world = scale * mapped @ rotation + translation
        endpoint_delta = mapped_world[ANCHOR_IDS] - anchors
        endpoint_mm = np.linalg.norm(endpoint_delta, axis=1)
        for name, value in zip(NAMES, endpoint_mm):
            distances[name].append(float(value))
        mapped_width = float(np.linalg.norm(mapped_world[129] - mapped_world[358]))
        mapped_eye = float(np.linalg.norm(mapped_world[133] - mapped_world[362]))
        reference_width = float(np.linalg.norm(anchors[0] - anchors[1]))
        reference_eye = float(np.linalg.norm(anchors[2] - anchors[3]))
        ref_ratio = reference_width / reference_eye
        mapped_ratio = mapped_width / mapped_eye
        width_delta.append(mapped_width - reference_width)
        eye_delta.append(mapped_eye - reference_eye)
        ratio_ape.append(abs(mapped_ratio / ref_ratio - 1) * 100)
        per_subject.append({"subject": int(row["subject"]), "endpointErrorMm": endpoint_mm.tolist(),
                            "referenceAlarWidthMm": reference_width, "mappedAlarWidthMm": mapped_width,
                            "referenceInnerCanthalMm": reference_eye, "mappedInnerCanthalMm": mapped_eye,
                            "referenceRatio": ref_ratio, "mappedRatio": mapped_ratio,
                            "ratioApePercent": float(ratio_ape[-1])})
    summary = {name: {"meanMm": float(np.mean(values)), "medianMm": float(np.median(values)),
                      "p90Mm": float(np.quantile(values, .9))} for name, values in distances.items()}
    all_errors = np.asarray([p["endpointErrorMm"] for p in per_subject])
    return {"subjects": len(rows), "endpointDisplacementMm": summary,
            "meanAlarWidthDeltaMappedMinusReferenceMm": float(np.mean(width_delta)),
            "meanInnerCanthalDeltaMappedMinusReferenceMm": float(np.mean(eye_delta)),
            "ratioApeMeanPercent": float(np.mean(ratio_ape)),
            "subjectMeanFourEndpointErrorMm": float(np.mean(all_errors)),
            "rows": per_subject}


def main() -> None:
    data = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    result = {split: audit_rows(section["rows"]) for split, section in data["datasets"].items()}
    result["protocol"] = "The target Face Studio mesh is rigid/similarity aligned to the four UV-atlas scan anchors exactly as in target generation. Each mapped indexed endpoint is compared in registered scan coordinates with the corresponding UV-atlas anchor point. Distances are in millimeters. This audits the two endpoint-transfer paths; neither path is manual clinical annotation."
    OUT.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({split: {k: v for k, v in summary.items() if k != "rows"}
                      for split, summary in result.items() if split != "protocol"}, indent=2))


if __name__ == "__main__":
    main()
