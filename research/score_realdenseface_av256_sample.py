"""Score the staged RealDenseFace-Ava256 case against its registered mesh."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dense_ply_io import read_ply
from score_dense_benchmark import measure, reference_anchors, vgg_reference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("research-data"))
    parser.add_argument("--sample", type=Path, default=Path("research-data/realdenseface-av256-sample"))
    parser.add_argument("--run", type=Path, default=None)
    args = parser.parse_args()
    run = args.run or (args.data / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-sample-all")
    template, faces = read_ply(args.data / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    import numpy as np
    uvs = np.load(args.data / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    reference = float(json.loads((args.sample / "reference-ratios.json").read_text(encoding="utf-8"))["ratio"])
    uv_prediction, _ = measure(read_ply(run / "subjects" / "1" / "result.ply")[0], anchors)
    _, _, vgg_anchors = vgg_reference(args.data, anchors)
    vgg_run = args.data / "dense-benchmark" / "vggtface" / "realdenseface-av256-sample-all"
    vgg_prediction, _ = measure(read_ply(vgg_run / "subjects" / "1" / "result.ply")[0], vgg_anchors)
    replay = json.loads((args.sample / "face-studio-replay.json").read_text(encoding="utf-8"))
    replay_row = replay["rows"][0]
    rows = []
    for method, prediction, source in [
        ("Face Studio", replay_row.get("ratio"), "production replay fallback: exact landmark readout"),
        ("UVFaceFusion", uv_prediction, "official model"),
        ("VGGTFace", vgg_prediction, "official model"),
    ]:
        if prediction is None:
            continue
        rows.append({"method": method, "source": source, "prediction": float(prediction),
                     "reference": reference, "mape_percent": float(abs(prediction / reference - 1.0) * 100.0)})
    result = {"dataset": "RealDenseFace-Ava256", "subjects": 1,
              "source_subject": json.loads((args.sample / "reference-ratios.json").read_text(encoding="utf-8"))["source_subject"],
              "source_frame": json.loads((args.sample / "reference-ratios.json").read_text(encoding="utf-8"))["source_frame"],
              "reference": reference, "rows": rows,
              "note": "One validation subject/frame pilot; reference is transferred through the shared FLAME UV atlas.",
              "runs": {"uvfacefusion": str(run), "vggtface": str(vgg_run)}}
    output = args.data / "realdenseface-av256-comparison.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
