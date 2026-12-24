"""Scale-free alare and inner-canthus readout from local mesh depth profiles."""
import numpy as np
from scipy.signal import savgol_filter

from score_dense_benchmark import FRONTAL_ANCHORS, barycentric, measure


class DepthProfileReadout:
    """Find local rolls and valleys while retaining the model's semantic anchors."""

    def __init__(self, template, faces, anchors):
        self.anchors = anchors
        self.offsets = np.linspace(-.10, .10, 41)
        self.limits = np.linspace(-.045, .045, 19)
        self.profiles = []
        front = template[faces, :2]
        for index, xy in enumerate(FRONTAL_ANCHORS):
            outward = np.sign(xy[0])
            # The FLAME face-only mesh has open nostril and eye boundaries.
            # Choose the adjacent continuous surface bands in the template.
            offsets_y = (-.034, .012, .024, .034, .044) if index < 2 else (-.018, -.024, -.028, -.036, -.044)
            bands = np.stack([np.c_[xy[0] + outward * self.offsets,
                                    np.full(len(self.offsets), xy[1] + dy)]
                              for dy in sorted(offsets_y, key=abs)])
            samples = []
            for band in bands:
                rows = []
                weights = []
                for pixel in band:
                    hits, blend = barycentric(pixel, front)
                    if not len(hits):
                        break
                    depth = np.einsum('ij,ij->i', template[faces[hits], 2], blend)
                    selected = np.argmax(depth)
                    rows.append(faces[hits[selected]])
                    weights.append(blend[selected])
                if len(rows) == len(band):
                    samples.append((np.asarray(rows), np.asarray(weights)))
            if len(samples) < 2:
                raise ValueError(f'Too little mesh support around landmark {index}')
            self.profiles.append(tuple(np.stack(items) for items in zip(*samples, strict=True)))
        self.canonical_peaks, _ = self._peaks(template)
        self.canonical_curvature = self._curvature(template)

    def _curvature(self, mesh):
        results = []
        for triangles, weights in self.profiles:
            depth = np.einsum('bsk,bsk->bs', mesh[triangles, 2], weights)
            results.append(savgol_filter(depth, 11, 3, deriv=2,
                                         delta=self.offsets[1] - self.offsets[0], axis=-1))
        return results

    def _peaks(self, mesh):
        choices = []
        strengths = []
        for index, curvature in enumerate(self._curvature(mesh)):
            # As we move away from the midline, the alar roll is convex and
            # the transition from the nose bridge to the medial canthus is a valley.
            evidence = np.median(curvature * (-1 if index < 2 else 1), axis=0)
            window = np.interp(self.limits, self.offsets, evidence)
            magnitude = np.max(np.abs(window))
            if magnitude <= 1e-8:
                choices.append(0.)
                strengths.append(0.)
                continue
            penalized = window / magnitude - .18 * np.abs(self.limits) / self.limits[-1]
            peak = int(np.argmax(penalized))
            choices.append(float(self.limits[peak]))
            strengths.append(float(window[peak] / magnitude))
        return np.asarray(choices), np.asarray(strengths)

    def matched_shifts(self, mesh):
        """Match the shape of each multi-band curvature profile across offsets."""
        def unit_signal(signal):
            centered = signal - signal.mean(axis=1, keepdims=True)
            return centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-8)

        window = np.flatnonzero(abs(self.offsets) <= .05)
        deltas = np.arange(-8, 9)
        offsets = []
        confidence = []
        for template, fitted in zip(self.canonical_curvature, self._curvature(mesh), strict=True):
            anchor = unit_signal(template[:, window])
            agreement = np.array([np.median(np.sum(anchor * unit_signal(fitted[:, window + step]), axis=1))
                                  for step in deltas])
            best = np.argmax(agreement - .10 * (deltas / 8) ** 2)
            offsets.append(float(deltas[best] * (self.offsets[1] - self.offsets[0])))
            confidence.append(float(agreement[best]))
        accepted = np.asarray(confidence).reshape(2, 2).min(axis=1) > .65
        return np.where(np.repeat(accepted, 2), offsets, 0.), confidence

    def adjusted_points(self, initial, mesh, shifts):
        points = []
        for index, (triangles, weights) in enumerate(self.profiles):
            samples = np.einsum('sk,skc->sc', weights[0], mesh[triangles[0]])
            # Keep the original anchor at zero offset even if its nearest
            # continuous depth profile runs just below or above it.
            at = np.array([np.interp(shifts[index], self.offsets, axis) for axis in samples.T])
            points.append(initial[index] + at - samples[len(self.offsets) // 2])
        return np.asarray(points)

    def ratios(self, mesh):
        _, initial = measure(mesh, self.anchors)
        peaks, strengths = self._peaks(mesh)
        # A consistent template landmark need not coincide with the center of
        # a curvature extremum. Track the change in extremum from the template.
        shifts = np.clip(peaks - self.canonical_peaks, -.045, .045)
        accepted = strengths.reshape(2, 2).min(axis=1) >= .25
        shifts[~np.repeat(accepted, 2)] = 0.
        points = self.adjusted_points(initial, mesh, shifts)
        matched_shifts, similarity = self.matched_shifts(mesh)
        matched = self.adjusted_points(initial, mesh, matched_shifts)
        old_nose, old_eyes = np.linalg.norm(initial[::2] - initial[1::2], axis=1)
        new_nose, new_eyes = np.linalg.norm(points[::2] - points[1::2], axis=1)
        matched_nose, matched_eyes = np.linalg.norm(matched[::2] - matched[1::2], axis=1)
        return (new_nose / old_eyes, old_nose / new_eyes, new_nose / new_eyes, matched_nose / matched_eyes), {
            'shifts_canonical_units': shifts.tolist(), 'pair_support': accepted.tolist(),
            'matched_shifts_canonical_units': matched_shifts.tolist(), 'matched_profile_similarity': similarity}
