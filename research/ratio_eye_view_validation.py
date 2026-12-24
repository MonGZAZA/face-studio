"""Select an inner-eye width correction by predicting omitted detector observations."""
import numpy as np
from scipy.optimize import least_squares

from ratio_geometry import project


FRACTIONS = np.array([0., .25, .5, .75, 1.])


def cross_validate_eye_width(case, fitted_width, default=.25, cap=1.):
    eyes = np.asarray(case['initial_eye_points'])
    cameras = np.asarray(case['projections'])
    pixels = np.asarray(case['detector_pixels'])
    camera_error = np.asarray(case['registration']['camera_median_residual_px'])
    sigma = np.hypot(case['detector_sigma_px'], camera_error[:, None, None])
    visible = np.asarray(case['predicted_visibility'])
    extent = eyes - eyes.mean(axis=0)
    separation = np.linalg.norm(eyes[1] - eyes[0])

    def centered(parameters, width_factor):
        return eyes.mean(axis=0) + separation * parameters[:3] + extent * width_factor

    def fit(used):
        if np.any(used.sum(axis=0) < 2):
            return None

        def residual(parameters):
            estimate = project(cameras, centered(parameters, 1 + parameters[3]))
            return np.r_[((estimate - pixels) / sigma)[used].ravel(), parameters / .10]

        result = least_squares(residual, np.zeros(4), bounds=(-.35, .35),
                               loss='soft_l1', f_scale=2, max_nfev=70)
        return result.x if result.success and np.isfinite(result.x).all() else None

    full_log_change = np.log(fitted_width / separation)
    scores = []
    for view in np.flatnonzero(visible.all(axis=1)):
        training = visible.copy()
        training[view] = False
        params = fit(training)
        if params is None:
            continue
        held_camera = cameras[view:view + 1]
        target = pixels[view, 1] - pixels[view, 0]
        uncertainty = np.hypot(sigma[view, 0], sigma[view, 1])
        log_change = np.clip(np.log1p(params[3]), -cap, cap)
        losses = []
        for fraction in FRACTIONS:
            projected = project(held_camera, centered(params, np.exp(fraction * log_change)))[0]
            error = (projected[1] - projected[0] - target) / uncertainty
            losses.append(float(np.sum(np.hypot(2, error) - 2)))
        scores.append(losses)

    winner, loss = default, None
    if len(scores) >= 3:
        loss = np.mean(scores, axis=0)
        # Near ties favor the existing quarter correction.
        best = np.lexsort((abs(FRACTIONS - default), np.round(loss, 10)))[0]
        winner = float(FRACTIONS[best])
    return {'fraction': winner, 'validation_views': len(scores),
            'validation_losses': None if loss is None else loss.tolist(),
            'raw_width': float(separation), 'fitted_width': float(fitted_width),
            'corrected_width': float(separation * np.exp(winner * np.clip(full_log_change, -cap, cap)))}
