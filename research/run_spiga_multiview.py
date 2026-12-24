"""Run the official SPIGA WFLW landmark model on the five benchmark photos."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from spiga.inference.config import ModelConfig
from spiga.inference.framework import SPIGAFramework


def bbox_from_mediapipe(points, shape):
    h, w = shape[:2]
    xy = np.asarray(points, float).reshape(-1, 3)[:, :2] * [w, h]
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    size = hi - lo
    lo -= .08 * size
    hi += .08 * size
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [w - 1, h - 1])
    return [float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1])]


def main(data=Path("research-data"), dataset_name="multiface-fresh-v2"):
    root = data / dataset_name
    replay = json.loads((root / "face-studio-replay.json").read_text())
    framework = SPIGAFramework(ModelConfig("wflw"), gpus=[0])
    output_rows = []
    for row in replay["rows"]:
        subject = row["subject"]
        frames = [cv2.imread(str(root / "captures" / str(subject) / f"{i}.png")) for i in range(5)]
        if any(frame is None for frame in frames):
            raise ValueError("missing benchmark photo")
        mediapipe = [np.asarray(x, float) for x in row["landmarks"]]
        bboxes = [bbox_from_mediapipe(x, frame.shape) for x, frame in zip(mediapipe, frames, strict=True)]
        predictions = []
        for index, (frame, bbox) in enumerate(zip(frames, bboxes, strict=True)):
            result = framework.inference(frame, [bbox])
            landmarks = np.asarray(result["landmarks"][0], float)
            if landmarks.shape != (98, 2):
                raise ValueError(f"unexpected SPIGA output shape {landmarks.shape}")
            predictions.append(landmarks)
            print(subject, index, "bbox", np.round(bbox, 1), "nose", np.round(landmarks[[51, 55, 59]], 1),
                  "eyes", np.round(landmarks[[60, 67, 68, 75]], 1), flush=True)
        output_rows.append({"subject": subject,
                            "photo_sha256": [sha256((root / "captures" / str(subject) / f"{i}.png").read_bytes()).hexdigest() for i in range(5)],
                            "bboxes": bboxes, "landmarks_98": [x.tolist() for x in predictions]})
    output = {"method": "SPIGA WFLW pretrained", "dataset": dataset_name, "rows": output_rows}
    out = root / "spiga-landmarks.json"
    out.write_text(json.dumps(output, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("research-data"))
    parser.add_argument("--dataset", default="multiface-fresh-v2")
    args = parser.parse_args()
    main(args.data, args.dataset)
