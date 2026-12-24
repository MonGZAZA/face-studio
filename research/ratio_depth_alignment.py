"""Align a predicted relative-depth field to non-target mesh samples."""
import numpy as np
from scipy.optimize import least_squares


def align_relative_depth(predicted, mesh_depth, uncertainty):
    """Fit per-view scale and offset without using target landmarks.

    Depth and uncertainty arrays contain corresponding visible forehead and
    cheek samples. The caller must exclude the nose and eyes. A positive scale
    preserves the depth ordering predicted by the network.
    """
    predicted = np.asarray(predicted, dtype=float)
    mesh_depth = np.asarray(mesh_depth, dtype=float)
    uncertainty = np.asarray(uncertainty, dtype=float)
    valid = (np.isfinite(predicted) & np.isfinite(mesh_depth)
             & np.isfinite(uncertainty) & (uncertainty > 0))
    x, y, sigma = predicted[valid], mesh_depth[valid], uncertainty[valid]
    if len(x) < 20 or np.ptp(x) < 1e-6 or np.ptp(y) < 1e-6:
        raise ValueError('Insufficient non-target depth variation')
    center_x, center_y = np.median(x), np.median(y)
    scale = np.ptp(y) / np.ptp(x)

    def residual(parameters):
        slope = np.exp(parameters[0])
        return (slope * (x - center_x) + parameters[1] - (y - center_y)) / (scale * sigma)

    result = least_squares(residual, [np.log(scale), 0], loss='soft_l1', f_scale=2,
                           bounds=([np.log(scale / 10), -np.inf], [np.log(scale * 10), np.inf]))
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError('Depth alignment failed')
    slope = float(np.exp(result.x[0]))
    offset = float(center_y + result.x[1] - slope * center_x)
    error = y - (slope * x + offset)
    return {'scale': slope, 'offset': offset, 'median_absolute_residual': float(np.median(abs(error))),
            'sample_count': int(len(x))}
