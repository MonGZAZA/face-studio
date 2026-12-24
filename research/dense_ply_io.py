"""The XYZ triangle PLY subset used by the pinned dense model entry points."""
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np


def read_ply(path):
    # The upstream assets and uncolored model outputs use binary little-endian XYZ.
    header, data = Path(path).read_bytes().split(b'end_header\n', 1)
    lines = header.decode('ascii').splitlines()
    if lines[1] != 'format binary_little_endian 1.0':
        raise ValueError(f'Unexpected PLY byte order or format: {path}')
    vertex_count = int(next(line for line in lines if line.startswith('element vertex ')).split()[-1])
    face_count = int(next(line for line in lines if line.startswith('element face ')).split()[-1])
    properties = [line for line in lines if line.startswith('property ')]
    fields = properties[:3]
    kind = fields[0].split()[1]
    if kind not in {'float', 'double'} or fields != [f'property {kind} {axis}' for axis in 'xyz'] or len(properties) != 4:
        raise ValueError(f'Expected uncolored XYZ-only triangle topology: {path}')
    if properties[3] not in {'property list uchar int vertex_indices', 'property list uchar uint vertex_indices'}:
        raise ValueError(f'Unexpected PLY faces layout: {path}')
    vertices = np.frombuffer(data, '<f4' if kind == 'float' else '<f8', count=3 * vertex_count).reshape(-1, 3)
    records = np.frombuffer(data, dtype=[('size', 'u1'), ('indices', '<u4', (3,))],
                            offset=vertices.nbytes, count=face_count)
    if not np.all(records['size'] == 3):
        raise ValueError(f'Non-triangular PLY output: {path}')
    faces = records['indices'].astype(int)
    if not np.isfinite(vertices).all() or np.any(faces >= len(vertices)):
        raise ValueError(f'Invalid triangular mesh {path}')
    return vertices, faces


class TriangleMesh:
    def __init__(self, vertices=None, faces=None):
        self.vertices = vertices if vertices is not None else np.empty((0, 3))
        self.triangles = faces if faces is not None else np.empty((0, 3), dtype=int)

    def remove_vertices_by_index(self, indices):
        remain = np.ones(len(self.vertices), dtype=bool)
        remain[indices] = False
        keep_faces = remain[self.triangles].all(axis=1)
        index = np.cumsum(remain) - 1
        self.vertices = self.vertices[remain]
        self.triangles = index[self.triangles[keep_faces]]
        return self

    def remove_degenerate_triangles(self):
        self.triangles = self.triangles[(self.triangles != np.roll(self.triangles, 1, axis=1)).all(axis=1)]
        return self


def write_ply(path, mesh):
    vertices = np.asarray(mesh.vertices, dtype='<f8')
    faces = np.asarray(mesh.triangles, dtype='<u4')
    if not np.isfinite(vertices).all() or np.any(faces >= len(vertices)):
        raise ValueError(f'Invalid triangular mesh {path}')
    header = ('ply\nformat binary_little_endian 1.0\n'
              f'element vertex {len(vertices)}\nproperty double x\nproperty double y\nproperty double z\n'
              f'element face {len(faces)}\nproperty list uchar uint vertex_indices\nend_header\n')
    records = np.empty(len(faces), dtype=[('size', 'u1'), ('indices', '<u4', (3,))])
    records['size'] = 3
    records['indices'] = faces
    with Path(path).open('wb') as stream:
        stream.write(header.encode('ascii'))
        stream.write(vertices.tobytes())
        stream.write(records.tobytes())
    return True


def open3d_io_fallback():
    """Expose just the exact mesh operations these two official programs call."""
    module = ModuleType('open3d')
    module.io = SimpleNamespace(read_triangle_mesh=lambda path: TriangleMesh(*read_ply(path)), write_triangle_mesh=write_ply)
    module.geometry = SimpleNamespace(TriangleMesh=TriangleMesh)
    module.utility = SimpleNamespace(Vector3dVector=lambda points: np.asarray(points, dtype=np.float64),
                                     Vector3iVector=lambda triangles: np.asarray(triangles, dtype=np.int32))
    return module
