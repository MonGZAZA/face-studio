"""Sparse reconstruction baselines for the frozen five-view AST-Face protocol."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


def renderer_cameras(views, distance):
    cameras = []
    for view in views:
        pitch, yaw = np.deg2rad([view['pitchDeg'], view['yawDeg']])
        # The renderer first rotates about y, then about x, and uses +Y up, +Z toward camera.
        rotation = Rotation.from_euler('x', pitch).as_matrix() @ Rotation.from_euler('y', yaw).as_matrix()
        cameras.append(np.column_stack((np.diag([1, -1, -1]) @ rotation, [0, 0, distance])))
    return np.asarray(cameras)


def estimate_cameras(intrinsics, anchor_model, anchor_pixels):
    cameras = []
    for pixels in anchor_pixels:
        success, rvec, tvec, _ = cv2.solvePnPRansac(
            np.ascontiguousarray(anchor_model), np.ascontiguousarray(pixels), intrinsics, None,
            iterationsCount=100, reprojectionError=8.0, flags=cv2.SOLVEPNP_EPNP,
        )
        if not success:
            success, rvec, tvec = cv2.solvePnP(anchor_model, pixels, intrinsics, None, flags=cv2.SOLVEPNP_EPNP)
        if not success:
            raise ValueError('Camera pose could not be estimated from non-target points')
        cameras.append(np.column_stack((cv2.Rodrigues(rvec)[0], tvec.ravel())))
    return np.asarray(cameras)


def dlt(cameras, points):
    """Hartley–Sturm's linear system, stacked across all available views."""
    design = points[:, :, None] * cameras[:, None, 2] - cameras[:, :2]
    _, _, vh = np.linalg.svd(design.reshape(-1, 4), full_matrices=False)
    return vh[-1, :3] / vh[-1, 3]


def project(cameras, points):
    homogeneous = np.column_stack((points, np.ones(len(points))))
    result = np.einsum('vij,pj->vpi', cameras, homogeneous)
    return result[..., :2] / result[..., 2:]


def triangulate(intrinsics, extrinsics, pixels):
    # Normalize by the camera intrinsics before DLT to avoid conditioning on pixel units.
    normalized = (pixels - intrinsics[:2, 2]) / np.diag(intrinsics)[:2]
    return np.array([dlt(extrinsics, points) for points in normalized.transpose(1, 0, 2)])


def refine_points(intrinsics, cameras, pixels, initial, weights=None):
    projection = intrinsics @ cameras
    scale = 1 if weights is None else np.sqrt(weights)[..., None]
    return least_squares(lambda x: ((project(projection, x.reshape(-1, 3)) - pixels) * scale).ravel(),
                         initial.ravel(), loss='huber', f_scale=3, max_nfev=35).x.reshape(-1, 3)


def bundle_adjust(intrinsics, cameras, pixels, initial):
    """Robust sparse bundle adjustment with camera 0 fixed and a translation gauge prior."""
    count = len(initial)
    poses = np.column_stack((Rotation.from_matrix(cameras[1:, :, :3]).as_rotvec(), cameras[1:, :, 3]))
    packed = np.r_[initial.ravel(), poses.ravel()]
    num_views = len(cameras)
    jacobian = lil_matrix((2 * num_views * count + 3 * (num_views - 1), len(packed)), dtype=int)
    point_params = 3 * count
    for view in range(num_views):
        for point in range(count):
            start = 2 * (view * count + point)
            jacobian[start:start + 2, 3 * point:3 * point + 3] = 1
            if view:
                slot = point_params + 6 * (view - 1)
                jacobian[start:start + 2, slot:slot + 6] = 1
    for view in range(num_views - 1):
        start = 2 * num_views * count + 3 * view
        slot = point_params + 6 * view + 3
        jacobian[start:start + 3, slot:slot + 3] = 1

    def residual(params):
        points = params[:point_params].reshape(-1, 3)
        new_poses = params[point_params:].reshape(-1, 6)
        moving = np.concatenate((Rotation.from_rotvec(new_poses[:, :3]).as_matrix(), new_poses[:, 3:, None]), axis=2)
        projections = intrinsics @ np.concatenate((cameras[:1], moving))
        gauge = (new_poses[:, 3:] - poses[:, 3:]) * 0.5
        return np.r_[(project(projections, points) - pixels).ravel(), gauge.ravel()]

    fit = least_squares(residual, packed, jac_sparsity=jacobian.tocsr(), loss='huber', f_scale=3,
                        max_nfev=150, ftol=1e-4)
    return fit.x[:point_params].reshape(-1, 3), fit.success


def ratio(points):
    return np.linalg.norm(points[0] - points[1]) / np.linalg.norm(points[2] - points[3])
