"""Refine mesh-based camera poses using facial texture matches across photographs."""
from functools import lru_cache
from itertools import combinations
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from ratio_geometry import project


def face_regions(folder, frames, targets):
    """Yield aligned texture crops and masks that exclude the four measurement regions."""
    for i, frame in enumerate(frames):
        height, width = frame.shape[:2]
        side = min(width, height)
        x, y = (width - side) // 2, (height - side) // 2
        size = 768
        crop = cv2.resize(frame[y:y+side, x:x+side], (size, size),
                          interpolation=cv2.INTER_AREA if side >= size else cv2.INTER_LINEAR)
        mask = np.load(folder / 'mask' / f'{i}.npy', allow_pickle=False) > .8
        uv = np.load(folder / 'uv' / f'{i}_uv.npy', allow_pickle=False)
        # Mask before extraction so that the SIFT budget is spent on the face.
        for u, v in targets:
            mask &= (uv[..., 0] - u) ** 2 + (uv[..., 1] - v) ** 2 > .055 ** 2
        screen_mask = cv2.resize(mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
        yield crop, screen_mask, uv, side, np.array([x - .5, y - .5])


def feature_coordinates(pixels, uv, side, offset, size):
    samples = np.round((pixels + .5) * uv.shape[0] / size - .5).astype(int).clip(0, uv.shape[0] - 1)
    points = ((pixels + .5) * side / size + offset) * (512 / side)
    return points, uv[samples[:, 1], samples[:, 0]]


def facial_features(folder, frames, targets):
    sift = cv2.SIFT_create(nfeatures=450, contrastThreshold=.018)
    features = []
    for crop, mask, uv, side, offset in face_regions(folder, frames, targets):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = sift.detectAndCompute(gray, mask * 255)
        if descriptors is None:
            features.append((np.empty((0, 2)), np.empty((0, 2)), np.empty((0, 128))))
            continue
        px = np.array([kp.pt for kp in keypoints])
        points, image_uv = feature_coordinates(px, uv, side, offset, crop.shape[0])
        descriptors = np.sqrt(descriptors / np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-8))
        # Common 512-pixel crop units keep the epipolar loss comparable across images.
        features.append((points, image_uv, descriptors))
    return features


def camera_pairs(features):
    """Find mutually supported appearance matches within a local canonical UV neighborhood."""
    matches = []
    for i, j in combinations(range(len(features)), 2):
        one, au, ad = features[i]
        two, bu, bd = features[j]
        if min(len(one), len(two)) < 2:
            continue
        distances = cdist(ad, bd)
        nearest_two = np.argsort(distances, axis=1)[:, :2]
        first, second = nearest_two.T
        row = np.arange(len(one))
        valid = ((distances[row, first] < .82 * distances[row, second])
                 & (distances.argmin(axis=0)[first] == row)
                 & (np.linalg.norm(au - bu[first], axis=1) < .06))
        if valid.sum() >= 4:
            matches.append((i, j, np.c_[one[valid], np.ones(valid.sum())],
                            np.c_[two[first[valid]], np.ones(valid.sum())]))
    return matches


@lru_cache(maxsize=1)
def lightglue_models(device):
    from lightglue import ALIKED, LightGlue

    extractor = ALIKED(max_num_keypoints=1200).eval().to(device)
    matcher = LightGlue(features='aliked', filter_threshold=.15).eval().to(device)
    return extractor, matcher


def lightglue_pairs(folder, frames, targets):
    import torch

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    extractor, matcher = lightglue_models(device)
    features = []
    matches = []
    with torch.inference_mode():
        for crop, mask, uv, side, offset in face_regions(folder, frames, targets):
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            image = torch.from_numpy(rgb).to(device).permute(2, 0, 1).float() / 255
            feat = extractor.extract(image, resize=None)
            xy = feat['keypoints'][0].cpu().numpy()
            ij = np.round(xy).astype(int).clip(0, crop.shape[0]-1)
            keep = mask[ij[:, 1], ij[:, 0]].astype(bool)
            selected = torch.as_tensor(keep, device=device)
            for key in ('keypoints', 'descriptors'):
                feat[key] = feat[key][:, selected]
            points, mapped = feature_coordinates(xy[keep], uv, side, offset, crop.shape[0])
            features.append((points, mapped, feat))
        for i, j in combinations(range(len(features)), 2):
            first, au, one = features[i]
            second, bu, two = features[j]
            if min(len(first), len(second)) < 4:
                continue
            fit = matcher({'image0': one, 'image1': two})
            x, y = fit['matches'][0].cpu().numpy().T
            uv_close = np.linalg.norm(au[x] - bu[y], axis=1) < .06
            if uv_close.sum() >= 4:
                matches.append((i, j, np.c_[first[x[uv_close]], np.ones(uv_close.sum())],
                                np.c_[second[y[uv_close]], np.ones(uv_close.sum())]))
    return features, matches


def epipolar_errors(left, right, first, second):
    # F = [e']_x P' P^+, with e' defined by the first camera's center.
    _, _, vh = np.linalg.svd(left)
    a, b, c = right @ vh[-1]
    cross = np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])
    fundamental = cross @ right @ np.linalg.pinv(left)
    in_right, in_left = first @ fundamental.T, second @ fundamental
    squared = (in_right[:, :2] ** 2 + in_left[:, :2] ** 2).sum(axis=1)
    return (in_right * second).sum(axis=1) / np.sqrt(np.maximum(squared, 1e-16))


def refine_texture_cameras(cameras, mesh, observations, frames, folder, uv_targets, method='sift'):
    """Optimize rigid poses from non-target UV anchors and pairwise texture agreement."""
    start = perf_counter()
    units = np.array([512 / min(frame.shape[:2]) for frame in frames])
    normalized_cameras = cameras.copy()
    normalized_cameras[:, :2] *= units[:, None, None]
    normalized_observations = observations * units[:, None, None]
    if method == 'lightglue':
        features, candidates = lightglue_pairs(folder, frames, uv_targets)
    else:
        features = facial_features(folder, frames, uv_targets)
        candidates = camera_pairs(features)
    pairs = []
    for i, j, first, second in candidates:
        errors = epipolar_errors(normalized_cameras[i], normalized_cameras[j], first, second)
        valid = np.abs(errors) < 5
        # Deterministic rounding gives an untouched match partition per pair.
        check = np.arange(len(first)) % 4 == 0
        if np.sum(valid & ~check) >= 4:
            pairs.append((i, j, first[valid & ~check], second[valid & ~check],
                          first[valid & check], second[valid & check]))
    valid_uv = np.isfinite(normalized_observations).all(axis=2)
    n_matches = sum(len(first) for _, _, first, _, _, _ in pairs)
    diagnostics = {'texture_matcher': method, 'texture_keypoints_by_view': [len(f[0]) for f in features], 'texture_matches_used': n_matches,
                   'texture_pairs_used': [[i, j, len(first)] for i, j, first, _, _, _ in pairs]}
    medians = lambda p: [float(np.median(np.linalg.norm(e[valid], axis=1))) for e, valid in
                         zip(project(p, mesh) - normalized_observations, valid_uv, strict=True)]
    if n_matches < 12:
        diagnostics.update(texture_fit_applied=False, texture_fit_seconds=perf_counter() - start)
        return cameras, medians(normalized_cameras), diagnostics
    intrinsics, poses = [], []
    for camera in normalized_cameras:
        k, r, center, *_ = cv2.decomposeProjectionMatrix(camera)
        intrinsics.append(k / k[2, 2])
        poses.append(np.r_[Rotation.from_matrix(r).as_rotvec(), -r @ (center[:3, 0] / center[3, 0])])
    poses = np.asarray(poses)
    intrinsics = np.asarray(intrinsics)
    step_scale = np.array([.03, .03, .03, .04, .04, .12])

    def projection(delta):
        rows = poses + delta.reshape(len(cameras), 6) * step_scale
        rotation = Rotation.from_rotvec(rows[:, :3]).as_matrix()
        return intrinsics @ np.concatenate((rotation, rows[:, 3:, None]), axis=2)

    def match_residual(p, validation=False):
        return np.concatenate([epipolar_errors(p[i], p[j], one, two) for i, j, a, b, c, d in pairs
                               for one, two in [(c, d) if validation else (a, b)]])

    def residual(delta):
        p = projection(delta)
        anchor = (project(p, mesh) - normalized_observations)[valid_uv]
        return np.r_[anchor.ravel() / 3., match_residual(p), delta]

    fit = least_squares(residual, np.zeros(poses.size), loss='soft_l1', f_scale=1.5,
                        bounds=(-3, 3), max_nfev=30)
    proposed = projection(fit.x)
    if not np.isfinite(proposed).all() or np.any(mesh @ proposed[:, 2, :3].T + proposed[:, 2, 3] <= 0):
        diagnostics.update(texture_fit_applied=False, texture_fit_seconds=perf_counter() - start)
        return cameras, medians(normalized_cameras), diagnostics
    before, after = (np.abs(match_residual(p, True)) for p in (normalized_cameras, proposed))
    diagnostics.update(texture_fit_applied=True, texture_fit_seconds=perf_counter() - start,
                       validation_matches=len(before),
                       validation_sampson_median_512_before_after=[float(np.median(before)), float(np.median(after))]
                       if len(before) else None)
    proposed_native = proposed.copy()
    proposed_native[:, :2] /= units[:, None, None]
    return proposed_native, medians(proposed), diagnostics
