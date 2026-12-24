"""Weight local face fitting by each view's geometric information for the target."""
import numpy as np

from ratio_eye_width import visible_eyes


def camera_rays(cameras, points):
    centers = np.linalg.solve(cameras[:, :, :3], -cameras[:, :, 3:4])[:, :, 0]
    offsets = centers[:, None] - points
    return offsets / np.linalg.norm(offsets, axis=2, keepdims=True)


def eye_width_reliability(cameras, eyes):
    """Expected projected component of a 3D change along the inner-eye axis."""
    axis = eyes[1] - eyes[0]
    axis /= np.linalg.norm(axis)
    rays = camera_rays(cameras, eyes.mean(axis=0, keepdims=True))[:, 0]
    return np.clip(1 - (rays @ axis) ** 2, .15, 1.)


def nose_view_terms(mesh, faces, cameras, anchors, initial):
    """Return mesh visibility and viewing incidence for the two fixed alar anchors."""
    normals = np.zeros_like(mesh, dtype=np.float64)
    triangles = mesh[faces]
    area_normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    for corner in faces.T:
        np.add.at(normals, corner, area_normal)
    surface = np.array([np.asarray(anchor['weights']) @ normals[anchor['face']] for anchor in anchors[:2]])
    lengths = np.linalg.norm(surface, axis=1, keepdims=True)
    surface /= np.maximum(lengths, 1e-12)
    cosine = np.abs(np.einsum('vij,ij->vi', camera_rays(cameras, initial[:2]), surface))
    visibility = visible_eyes(mesh, faces, cameras, initial[:2])
    return visibility, np.clip(cosine, .15, 1.)


def nose_view_reliability(mesh, faces, cameras, anchors, initial):
    """Visible, locally front-facing support for each fixed anatomical UV anchor."""
    visibility, incidence = nose_view_terms(mesh, faces, cameras, anchors, initial)
    quality = np.ones((len(cameras), 4))
    quality[:, :2] = visibility * incidence
    return quality
