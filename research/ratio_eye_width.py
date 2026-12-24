"""Fit bilateral inner-eye width to RTMPose observations from visible views."""
import numpy as np
from scipy.optimize import least_squares

from ratio_contour import points_frontmost
from ratio_geometry import project
from ratio_rtmpose import PROXY_POINTS


def visible_eyes(mesh, faces, cameras, eyes):
    vertices = np.vstack((mesh, eyes))
    pixels = project(cameras, vertices)
    depths = np.c_[vertices, np.ones(len(vertices))] @ cameras[:, 2].T
    visibility = []
    for view, depth in zip(pixels, depths.T, strict=True):
        # Only compare surfaces in front of the camera. The tolerance grows
        # with face depth in camera units and is invariant to projection scale.
        front = faces[np.all(depth[faces] > 0, axis=1)]
        tolerance = .002 * float(np.median(depth[:-2]))
        visibility.append((depth[-2:] > 0) & points_frontmost(
            np.c_[view[-2:], depth[-2:]], view[:-2], depth[:-2], front, tolerance))
    return np.asarray(visibility)


def eye_observations(distributions):
    keypoints = PROXY_POINTS[2:]
    points, deviations = [], []
    for x, y, origin, scale in distributions:
        logits = np.stack((x[keypoints], y[keypoints]), axis=1)
        peak = logits.argmax(axis=-1)
        weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
        squared = (np.arange(logits.shape[-1]) - peak[..., None]) ** 2
        spread = np.sqrt(np.sum(weights * squared, axis=-1) / np.sum(weights, axis=-1))
        points.append(peak / scale + origin)
        deviations.append(np.clip(spread, 4, 20) / scale)
    return np.asarray(points), np.asarray(deviations)


def fit_eye_width(mesh, faces, cameras, eyes, pixels, sigma, camera_error=None, reliability=None):
    """Fit a shared translation and width change without modifying the nose."""
    visible = visible_eyes(mesh, faces, cameras, eyes)
    if camera_error is not None:
        sigma = np.hypot(sigma, np.asarray(camera_error)[:, None, None])
    separation = np.linalg.norm(eyes[1] - eyes[0])
    axis = (eyes[1] - eyes[0]) / separation
    fitted = {}
    for name, used, coupled in (
        ('Independent peaks, all views', np.ones_like(visible), False),
        ('Independent peaks, visible views', visible, False),
        ('Paired width, visible views', visible, True),
    ):
        support = used.sum(axis=0)
        # A single view does not constrain the 3D displacement.
        values = eyes.copy()
        if np.all(support >= 2):
            def shifted(parameters):
                if coupled:
                    translation = parameters[:3]
                    extent = np.outer([-1., 1.], axis) * parameters[3] / 2
                    return eyes + separation * (translation + extent)
                return eyes + separation * parameters.reshape(2, 3)

            def residual(parameters):
                errors = (project(cameras, shifted(parameters)) - pixels) / sigma
                if reliability is not None:
                    errors *= np.sqrt(reliability[:, None, None])
                return np.r_[errors[used].ravel(), parameters / .10]

            fit = least_squares(residual, np.zeros(4 if coupled else 6), bounds=(-.35, .35),
                                loss='soft_l1', f_scale=2, max_nfev=70)
            if fit.success and np.isfinite(fit.x).all():
                values = shifted(fit.x)
        fitted[name] = {'points': values, 'views_per_eye': support.tolist()}
    return fitted, visible
