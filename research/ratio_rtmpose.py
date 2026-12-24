"""Run the WFLW RTMPose export on the same replayed full-resolution frames."""
import cv2
import numpy as np
import onnxruntime as ort

PROXY_POINTS = [55, 59, 64, 68]


class FaceLandmarks:
    def __init__(self, path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.model = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        self.input = self.model.get_inputs()[0].name

    def distributions(self, frame, bounds_points):
        # Same observation-derived face crop for every RTMPose view. No reference scan is involved.
        low, high = bounds_points.min(axis=0), bounds_points.max(axis=0)
        center = (low + high) / 2
        size = (high - low).max() * 1.25
        origin = center - size / 2
        scale = 256 / size
        transform = np.array([[scale, 0, -scale * origin[0]], [0, scale, -scale * origin[1]]])
        patch = cv2.warpAffine(frame, transform, (256, 256))
        rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
        norm = ((rgb - np.array([123.675, 116.28, 103.53])) / np.array([58.395, 57.12, 57.375])).astype(np.float32)
        horizontal, vertical = self.model.run(None, {self.input: np.ascontiguousarray(norm.transpose(2, 0, 1)[None])})
        if horizontal.shape != (1, 98, 512) or vertical.shape != horizontal.shape:
            raise ValueError('Expected RTMPose WFLW x/y SimCC tensors')
        if not np.isfinite(horizontal).all() or not np.isfinite(vertical).all():
            raise ValueError('RTMPose returned non-finite output')
        return horizontal[0], vertical[0], origin, 2 * scale

    def detect(self, frame, bounds_points):
        horizontal, vertical, origin, scale = self.distributions(frame, bounds_points)
        points = np.column_stack((horizontal.argmax(axis=1), vertical.argmax(axis=1)))
        return points[PROXY_POINTS] / scale + origin
