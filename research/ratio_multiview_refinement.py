"""Fit calibrated UVFaceFusion geometry and refine four anthropometric endpoints."""
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares, minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ratio_contour import local_edges, points_frontmost
from ratio_geometry import dlt, project
from ratio_rtmpose import PROXY_POINTS


def spread_camera_anchors(template, uvs, uv_targets):
    """Sample the forehead, cheeks and chin with an approximately uniform spatial grid."""
    x, y, z = template.T
    target_distance = np.linalg.norm(uvs[:, None] - uv_targets[None], axis=-1).min(axis=1)
    usable = ((abs(x) < .50) & (y > -.58) & (y < .66) & (z > -.19)
              & (target_distance > .09) & ((y > -.17) | (abs(x) > .20) | (y < -.44)))
    eligible = np.flatnonzero(usable)
    step = .065
    coords = template[eligible, :2] / step
    grid = np.floor(coords).astype(int)
    distance_to_center = np.sum((coords - grid - .5) ** 2, axis=1)
    ordered = np.argsort(distance_to_center, kind='stable')
    _, first = np.unique(grid[ordered], axis=0, return_index=True)
    return eligible[ordered[first]]


def photo_correspondences(folder, template, uvs, frames, ids=None):
    """Invert each saved Pixel3DMM UV map outside the regions being measured."""
    if ids is None:
        x, y, z = template.T
        eligible = np.flatnonzero((abs(x) < .58) & (y > -.44) & (y < .61) & (z > .15)
                                  & ((abs(x) > .31) | (y > .36) | (y < -.27)))
        ids = eligible[::max(1, len(eligible) // 240)]
    observations = []
    for view, frame in enumerate(frames):
        uv = np.load(folder / 'uv' / f'{view}_uv.npy', allow_pickle=False)
        mask = np.load(folder / 'mask' / f'{view}.npy', allow_pickle=False)
        # VGGTFace stores its mask at 518 px while its UV map is 512 px. Both
        # are normalized square crops, so resample the mask before indexing the
        # UV map instead of silently pairing incompatible coordinate grids.
        if mask.shape[:2] != uv.shape[:2]:
            mask = cv2.resize(mask, (uv.shape[1], uv.shape[0]), interpolation=cv2.INTER_LINEAR)
        yy, xx = np.nonzero(mask > .8)
        distances, match = cKDTree(uv[yy, xx]).query(uvs[ids], k=4)
        near = distances[:, 0] < .009
        coords = np.stack((xx[match], yy[match]), axis=-1)
        weights = 1 / np.maximum(distances, .0001)
        pixels = np.sum(coords * weights[..., None], axis=1) / weights.sum(axis=1)[:, None]
        # Undo the official center-square crop and cv2 resize.
        height, width = frame.shape[:2]
        side = min(height, width)
        origin = np.array([(width - side) // 2, (height - side) // 2])
        pixels = (pixels + .5) * (side / uv.shape[0]) + origin - .5
        pixels[~near] = np.nan
        observations.append(pixels)
    return ids, np.array(observations)


def register_to_cameras(vertices, projection, ids, pixels):
    """Recover a single similarity transform from the photos and calibrated camera rig."""
    valid = np.isfinite(pixels[..., 0])
    enough = valid.sum(axis=0) >= 3
    if enough.sum() < 8:
        raise ValueError('Too few multiview non-target correspondences for metric registration')
    landmarks = []
    for index in np.flatnonzero(enough):
        visible = valid[:, index]
        landmarks.append(dlt(projection[visible], pixels[visible, index]))
    xyz = np.asarray(landmarks)
    model = vertices[ids]
    source_mean, world_mean = model[enough].mean(axis=0), xyz.mean(axis=0)
    a, b = model[enough] - source_mean, xyz - world_mean
    u, _, vh = np.linalg.svd(a.T @ b)
    hand = np.diag([1., 1., np.sign(np.linalg.det(u @ vh))])
    rotation = (u @ hand @ vh).T
    scale = np.sum((a @ rotation.T) * b) / np.sum(a * a)
    offset = world_mean - scale * source_mean @ rotation.T

    def transform(points, x):
        return np.exp(x[0]) * points @ Rotation.from_rotvec(x[1:4]).as_matrix().T + x[4:]

    def residual(x):
        return (project(projection, transform(model, x)) - pixels)[valid].ravel()

    fit = least_squares(residual, np.r_[np.log(scale), Rotation.from_matrix(rotation).as_rotvec(), offset],
                        loss='soft_l1', f_scale=7, max_nfev=150)
    if not fit.success:
        raise ValueError(f'Metric registration failed: {fit.message}')
    return transform(vertices, fit.x), {
        'mm_per_mesh_unit': float(np.exp(fit.x[0])),
        'non_target_correspondences': valid.sum(axis=1).tolist(),
        'median_reprojection_px': float(np.median(np.linalg.norm(fit.fun.reshape(-1, 2), axis=1))),
    }


def refine_eyes(initial, projections, distributions):
    """Fuse the RTMPose SimCC x/y distributions at each projected 3D eye corner."""
    refined = initial.copy()
    peak_only = initial.copy()
    grid = np.arange(distributions[0][0].shape[-1])
    for side, keypoint in enumerate(PROXY_POINTS[2:]):
        origin3d = initial[side]

        def objective(offset, point_only):
            pixels = project(projections, (origin3d + offset)[None])[:, 0]
            costs = []
            for pixel, (x, y, origin, scale) in zip(pixels, distributions, strict=True):
                for index, logits in zip((pixel - origin) * scale, (x[keypoint], y[keypoint]), strict=True):
                    if point_only:
                        peak = logits.argmax()
                        weights = np.exp(logits - logits[peak])
                        sigma = np.sqrt(np.average((grid - peak) ** 2, weights=weights))
                        costs.append(min(((index - peak) / max(2, sigma)) ** 2 / 2, 12))
                    else:
                        costs.append(min(logits.max() - np.interp(index, grid, logits, left=-100, right=-100), 12))
            return np.mean(costs) + np.sum((offset / 10) ** 2) * .15

        for destination, point_only in ((refined, False), (peak_only, True)):
            result = minimize(objective, np.zeros(3), args=(point_only,), method='Powell',
                              bounds=[(-12, 12)] * 3, options={'xtol': .03, 'ftol': 1e-4})
            if np.isfinite(result.fun) and result.fun < objective(np.zeros(3), point_only):
                destination[side] += result.x
    return refined, peak_only


def refine_nose(mesh, faces, endpoints, extrinsics, intrinsics, frames,
                directional=False, step_schedule=(2., .5)):
    """Deform the alar surface to explain view-dependent apparent contours."""
    groups = local_edges(mesh, faces, cKDTree(mesh).query(endpoints)[1], radius=13)
    distances = np.linalg.norm(mesh[:, None] - endpoints, axis=2)
    basis = np.maximum(0, 1 - (distances / 14) ** 2) ** 2
    axis = endpoints[1] - endpoints[0]
    axis /= np.linalg.norm(axis)
    maps = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 18, 54)
        maps.append(cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5))

    def observations(shift):
        vertices = mesh + (basis @ shift)[:, None] * axis
        results = {}
        for view, (camera, k, edge_map) in enumerate(zip(extrinsics, intrinsics, maps, strict=True)):
            points = vertices @ camera[:, :3].T + camera[:, 3]
            xy = (points / points[:, 2:]) @ k[:2].T
            tri = points[faces]
            normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            front = np.sum(normals * -tri[:, 0], axis=1) > 0
            for side, (edges, adjacent) in enumerate(groups):
                if not len(edges):
                    continue
                contour = edges[front[adjacent[:, 0]] != front[adjacent[:, 1]]]
                if not len(contour):
                    continue
                mid = points[contour].mean(axis=1)
                pix = (mid / mid[:, 2:]) @ k[:2].T
                lo, hi = pix.min(axis=0), pix.max(axis=0)
                local = faces[np.all((xy[faces].max(axis=1) >= lo) & (xy[faces].min(axis=1) <= hi), axis=1)]
                seen = points_frontmost(np.c_[pix, mid[:, 2]], xy, points[:, 2], local, tolerance=.35)
                if seen.any():
                    if directional:
                        p0 = (points[contour[:, 0]] / points[contour[:, 0], 2:]) @ k[:2].T
                        p1 = (points[contour[:, 1]] / points[contour[:, 1], 2:]) @ k[:2].T
                        tangent = p1 - p0
                        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
                        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
                        xi = np.clip(np.rint(pix[:, 0]).astype(int), 0, edge_map.shape[1] - 1)
                        yi = np.clip(np.rint(pix[:, 1]).astype(int), 0, edge_map.shape[0] - 1)
                        sobel_x = cv2.Sobel(cv2.cvtColor(frames[view], cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 0, ksize=3)
                        sobel_y = cv2.Sobel(cv2.cvtColor(frames[view], cv2.COLOR_BGR2GRAY), cv2.CV_32F, 0, 1, ksize=3)
                        gx, gy = sobel_x[yi, xi], sobel_y[yi, xi]
                        magnitude = np.hypot(gx, gy)
                        alignment = np.abs((gx * normal[:, 0] + gy * normal[:, 1]) /
                                           np.maximum(magnitude, 1e-6))
                        oriented = (magnitude >= 12) & (alignment >= .25)
                        if oriented.sum() >= 2:
                            seen &= oriented
                    
                    error = map_coordinates(edge_map, pix[seen, ::-1].T, order=1, mode='constant', cval=20)
                    results[view, side] = error
        return results

    base = observations(np.zeros(2))
    support = {key: len(errors) for key, errors in base.items()
               if len(errors) >= 2 and np.median(errors) < 16}
    sides = {side for _, side in support}

    def score(shift):
        current = observations(shift)
        costs = []
        for key, count in support.items():
            errors = current.get(key, np.empty(0))
            missing = max(0, count - len(errors))
            costs.append((np.minimum(errors, 20).sum() + 20 * missing) / max(len(errors), count))
        return np.mean(costs) + .12 * float(shift @ shift)

    chosen = np.zeros(2)
    if support:
        for step in step_schedule:
            for side in sorted(sides):
                candidates = []
                for delta in (-2 * step, -step, 0., step, 2 * step):
                    candidate = chosen.copy()
                    candidate[side] = np.clip(candidate[side] + delta, -5, 5)
                    candidates.append(candidate)
                chosen = min(candidates, key=score)
    return endpoints + chosen[:, None] * axis, {
        'active_view_sides': [[view, side, count] for (view, side), count in support.items()],
        'alar_shift_mm': chosen.tolist(),
    }
