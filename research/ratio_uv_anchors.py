"""Fit the four anatomical UV locations from the five images."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ratio_geometry import project


def uv_observations(folder, targets, image_sizes):
    """Invert per-image Pixel3DMM UV using the local agreement of nearby pixels."""
    observations, uncertainties = [], []
    for view, (width, height) in enumerate(image_sizes):
        uv = np.load(folder / 'uv' / f'{view}_uv.npy', allow_pickle=False)
        mask = np.load(folder / 'mask' / f'{view}.npy', allow_pickle=False)
        yy, xx = np.where(mask > .70)
        if len(xx) < 8:
            observations.append(np.full((len(targets), 2), np.nan))
            uncertainties.append(np.full(len(targets), np.inf))
            continue
        distance, indices = cKDTree(uv[yy, xx]).query(targets, k=8)
        coords = np.stack((xx[indices], yy[indices]), axis=-1)
        # Discount separated image patches with similar UV predictions.
        radius = np.linalg.norm(coords - coords[:, :1], axis=2)
        weights = np.exp(-0.5 * (distance / .006) ** 2 - 0.5 * (radius / 6) ** 2)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-20)
        pixels = (coords * weights[..., None]).sum(axis=1)
        spread = np.sqrt((weights * ((coords - pixels[:, None]) ** 2).sum(axis=2)).sum(axis=1))
        side = min(width, height)
        origin = np.array([(width - side) // 2, (height - side) // 2])
        points = (pixels + .5) * (side / uv.shape[0]) + origin - .5
        points[distance[:, 0] > .012] = np.nan
        observations.append(points)
        uncertainties.append((2 + spread + 200 * distance[:, 0]) * side / uv.shape[0])
    return np.array(observations), np.array(uncertainties)


def estimate_uv_cameras(mesh, observations, image_sizes, allow_missing=False):
    """Estimate separate photo cameras using mesh correspondences outside the measured regions."""
    cameras = []
    diagnostics = []
    for pixels, (width, height) in zip(observations, image_sizes, strict=True):
        mask = np.isfinite(pixels).all(axis=1)
        vertices = np.ascontiguousarray(mesh[mask])
        pixels = np.ascontiguousarray(pixels[mask])
        if len(pixels) < 12:
            if allow_missing:
                cameras.append(np.full((3, 4), np.nan))
                diagnostics.append(float('nan'))
                continue
            raise ValueError('Too few non-target UV observations for camera estimation')
        center = np.array([width / 2, height / 2])
        focal = max(width, height) * 1.2

        def intrinsic(f):
            return np.array([[f, 0, center[0]], [0, f, center[1]], [0, 0, 1.]])

        success, rotation, translation, _ = cv2.solvePnPRansac(
            vertices, pixels, intrinsic(focal), None, iterationsCount=160,
            reprojectionError=5. * min(width, height) / 512, flags=cv2.SOLVEPNP_EPNP,
        )
        if not success:
            if allow_missing:
                cameras.append(np.full((3, 4), np.nan))
                diagnostics.append(float('nan'))
                continue
            raise ValueError('Could not estimate a camera from non-target UV points')

        def projection(x):
            return intrinsic(focal * np.exp(x[6])) @ np.c_[Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6]]

        def residual(x):
            error = project(projection(x)[None], vertices)[0] - pixels
            return np.r_[error.ravel() * 512 / min(width, height), 3. * x[6]]

        init = np.r_[rotation[:, 0], translation[:, 0], 0.]
        limits = np.repeat(np.inf, 7)
        limits[-1] = 1.
        fit = least_squares(residual, init, bounds=(-limits, limits), loss='soft_l1', f_scale=3, max_nfev=60)
        camera = projection(fit.x)
        if not np.isfinite(camera).all() or np.any(vertices @ camera[2, :3] + camera[2, 3] <= 0):
            if allow_missing:
                cameras.append(np.full((3, 4), np.nan))
                diagnostics.append(float('nan'))
                continue
            raise ValueError('Estimated camera places face behind the lens')
        cameras.append(camera)
        diagnostics.append(float(np.median(np.linalg.norm(fit.fun[:-1].reshape(-1, 2), axis=1))))
    return np.array(cameras), diagnostics


def share_camera_focal_length(cameras, mesh, observations, image_sizes):
    """Refit five poses with one focal length expressed as a fraction of image size."""
    centers = np.array(image_sizes, dtype=float) / 2
    focal_units = np.max(image_sizes, axis=1)
    pixel_units = np.min(image_sizes, axis=1) / 512
    focals, poses = [], []
    for camera, unit in zip(cameras, focal_units, strict=True):
        intrinsics, rotation, center, *_ = cv2.decomposeProjectionMatrix(camera)
        focals.append(intrinsics[0, 0] / intrinsics[2, 2] / unit)
        translation = -rotation @ (center[:3, 0] / center[3, 0])
        poses.append(np.r_[Rotation.from_matrix(rotation).as_rotvec(), translation])
    valid = np.isfinite(observations).all(axis=2)

    def projections(x):
        focal = focal_units * np.exp(x[-1])
        pose = x[:-1].reshape(len(cameras), 6)
        matrices = [np.array([[f, 0., u], [0., f, v], [0., 0., 1.]])
                    @ np.c_[Rotation.from_rotvec(row[:3]).as_matrix(), row[3:]]
                    for f, (u, v), row in zip(focal, centers, pose, strict=True)]
        return np.asarray(matrices)

    def residual(x):
        errors = (project(projections(x), mesh) - observations) / pixel_units[:, None, None]
        return np.r_[errors[valid].ravel(), 3. * (x[-1] - np.log(1.2))]

    mask = lil_matrix((2 * valid.sum() + 1, 6 * len(cameras) + 1), dtype=int)
    start = 0
    for i, count in enumerate(valid.sum(axis=1)):
        end = start + 2 * count
        mask[start:end, 6*i:6*i + 6] = 1
        start = end
    mask[:, -1] = 1
    initial = np.r_[np.ravel(poses), np.log(np.median(focals))]
    fit = least_squares(residual, initial, jac_sparsity=mask.tocsr(), loss='soft_l1',
                        f_scale=3, max_nfev=80)
    fitted = projections(fit.x)
    if not np.isfinite(fitted).all() or np.any((mesh @ fitted[:, 2, :3].T + fitted[:, 2, 3]) <= 0):
        raise ValueError('Shared focal fit places the face behind the lens')
    endpoints = np.cumsum(valid.sum(axis=1))[:-1]
    per_view = np.split(fit.fun[:-1].reshape(-1, 2), endpoints)
    diagnostics = [float(np.median(np.linalg.norm(errors, axis=1))) for errors in per_view]
    return fitted, diagnostics, float(np.exp(fit.x[-1]))


def refine_uv_anchors(initial, cameras, pixels, sigma, regularized, reliability=None):
    """Optimize local 3D points with robust reprojection and optional mesh prior."""
    scale = np.linalg.norm(initial[2] - initial[3])
    refined = initial.copy()
    support = []
    for index, origin in enumerate(initial):
        pos = pixels[:, index]
        valid = np.isfinite(pos).all(axis=1)
        distance = np.linalg.norm(project(cameras, origin[None])[:, 0] - pos, axis=1)
        valid &= distance < 9 * sigma[:, index]
        if reliability is not None:
            valid &= reliability[:, index] > 0
        count = int(valid.sum())
        support.append(count)
        if count < 2:
            continue

        def residual(offset):
            predicted = project(cameras[valid], (origin + scale * offset)[None])[:, 0]
            error = (predicted - pos[valid]) / sigma[valid, index, None]
            if reliability is not None:
                error *= np.sqrt(reliability[valid, index, None])
            if regularized:
                return np.r_[error.ravel(), offset / .08]
            return error.ravel()

        fit = least_squares(residual, np.zeros(3), bounds=(-.35, .35), loss='soft_l1', f_scale=2, max_nfev=40)
        if np.isfinite(fit.x).all():
            refined[index] += scale * fit.x
    return refined, support
