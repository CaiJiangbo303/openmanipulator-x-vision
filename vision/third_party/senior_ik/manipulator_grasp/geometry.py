"""Explicit transforms, cube model and conservative oriented-box geometry."""
from pathlib import Path
import struct

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def finite(value, shape=None):
    a = np.asarray(value, dtype=float)
    if (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError("Invalid shape or non-finite numeric input")
    return a


def transform(rotation=None, translation=None):
    t = np.eye(4)
    if rotation is not None:
        t[:3, :3] = finite(rotation, (3, 3))
        if not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6) or np.linalg.det(t[:3, :3]) < .999:
            raise ValueError('Invalid rotation')
    if translation is not None:
        t[:3, 3] = finite(translation, (3,))
    return t


def inverse(t):
    return transform(t[:3, :3].T, -t[:3, :3].T @ t[:3, 3])


def points(t, p):
    return np.asarray(p) @ t[:3, :3].T + t[:3, 3]


def pose_error(a, b):
    return (float(np.linalg.norm(a[:3, 3] - b[:3, 3])),
            float(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()))


def pose_dict(t):
    return {'position_m': t[:3, 3].tolist(),
            'quaternion_xyzw': Rotation.from_matrix(t[:3, :3]).as_quat().tolist()}


def from_pose(data):
    q = finite(data['quaternion_xyzw'], (4,))
    if abs(np.linalg.norm(q) - 1) > 1e-3:
        raise ValueError('Quaternion must be unit length')
    return transform(Rotation.from_quat(q).as_matrix(), data['position_m'])


def load_config(path):
    c = yaml.safe_load(Path(path).read_text())
    # Reject NaNs/Inf anywhere, including unused configuration fields.
    def check(value):
        if isinstance(value, dict):
            for v in value.values():
                check(v)
        elif isinstance(value, list):
            for v in value:
                check(v)
        elif isinstance(value, float) and not np.isfinite(value):
            raise ValueError('Configuration contains NaN or infinity')
    check(c)
    if abs(c['mount_roll'] - np.pi) > 1e-6:
        raise ValueError('This implementation requires the verified inverted mount')
    finite(c['planning']['tcp_offset_tool_m'], (3,))
    if any(type(c[section]['measurements_verified']) is not bool for section in ['planning', 'gripper']):
        raise ValueError('Measurement verification flags must be boolean')
    if type(c['perception']['stable_frames']) is not int or c['perception']['stable_frames'] < 2:
        raise ValueError('At least two stable frames are required')
    for key in ['max_age_s', 'min_edge_px', 'max_reprojection_px', 'max_camera_info_age_s']:
        if c['perception'][key] <= 0:
            raise ValueError(f'Invalid perception limit: {key}')
    for key, value in c['planning'].items():
        if key not in {'table', 'workspace', 'tcp_offset_tool_m', 'pitches_rad', 'measurements_verified'}:
            if not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f'Invalid planning limit: {key}')
    g = c['gripper']
    if not (-.010 <= g['min_joint_m'] < g['max_joint_m'] <= .019):
        raise ValueError('Gripper limits exceed verified model')
    if not g['min_joint_m'] <= g['close_joint_m'] < g['open_joint_m'] <= g['max_joint_m']:
        raise ValueError('Invalid gripper commands')
    if any(g[k] <= 0 for k in ['gap_per_joint', 'max_effort', 'opening_margin_m', 'timeout_s', 'contact_gap_tolerance_m']):
        raise ValueError('Invalid gripper calibration')
    Cube(c['cube'])
    return c


class Cube:
    def __init__(self, config):
        self.side = float(config['side_m'])
        self.marker = float(config['marker_m'])
        if not 0 < self.marker < self.side <= .10:
            raise ValueError('Invalid cube/marker sizes')
        self.faces = {}
        s = self.marker / 2
        marker_corners = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])
        for mid, face in config['faces'].items():
            x, y = finite(face['x'], (3,)), finite(face['y'], (3,))
            t = transform(np.column_stack([x, y, np.cross(x, y)]), face['center'])
            if not np.isclose(np.dot(t[:3, 3], t[:3, 2]), self.side / 2, atol=.002):
                raise ValueError('Marker center must be on the outward cube face')
            self.faces[int(mid)] = {'transform': t, 'corners': points(t, marker_corners)}
        if len(self.faces) != 6 or len({tuple(np.round(v['transform'][:3, 2], 6)) for v in self.faces.values()}) != 6:
            raise ValueError('Six distinct cube faces required')

    def box(self, pose):
        return Box('cube', pose, np.full(3, self.side / 2))


class Box:
    def __init__(self, name, pose, half, mesh_vertices_world=None, triangles_local=None):
        self.name, self.pose, self.half = name, pose, finite(half, (3,))
        self.mesh_vertices_world = mesh_vertices_world
        self.triangles_local = triangles_local

    def vertices(self):
        if self.mesh_vertices_world is not None:
            return self.mesh_vertices_world
        return points(self.pose, np.array([[x, y, z] for x in [-1, 1] for y in [-1, 1] for z in [-1, 1]]) * self.half)

    def intersects(self, other, margin=0.):
        # Separating-axis theorem: both box axes and all nine cross products.
        a, b = self.pose[:3, :3], other.pose[:3, :3]
        delta = other.pose[:3, 3] - self.pose[:3, 3]
        axes = list(a.T) + list(b.T) + [np.cross(x, y) for x in a.T for y in b.T]
        for axis in axes:
            n = np.linalg.norm(axis)
            if n < 1e-9:
                continue
            axis = axis / n
            ra = np.abs(axis @ a) @ self.half
            rb = np.abs(axis @ b) @ other.half
            if abs(delta @ axis) > ra + rb + margin:
                return False
        return True

    def blocks(self, camera, target, margin=0.):
        # Segment/box slabs. Ignore intersections beyond the target.
        inv = inverse(self.pose)
        start, end = points(inv, [camera, target])
        direction = end - start
        lo, hi = 0., 1. - 1e-5
        for i in range(3):
            h = self.half[i] + margin
            if abs(direction[i]) < 1e-12:
                if abs(start[i]) > h:
                    return False
            else:
                near, far = sorted([(-h-start[i])/direction[i], (h-start[i])/direction[i]])
                lo, hi = max(lo, near), min(hi, far)
                if lo > hi:
                    return False
        if lo > hi:
            return False
        if self.triangles_local is None:
            return True
        # Broad-phase boxes over-occlude the empty space between fingers. Test
        # actual triangles before rejecting a view. Also sample a ray bundle
        # around the nominal ray to screen small visibility margins.
        offsets = [np.zeros(3)]
        if margin:
            offsets += [v*margin for v in list(np.eye(3))+list(-np.eye(3))]
        triangle = self.triangles_local
        edge1, edge2 = triangle[:, 1]-triangle[:, 0], triangle[:, 2]-triangle[:, 0]
        h = np.cross(direction, edge2)
        det = np.einsum('ij,ij->i', edge1, h)
        good = np.abs(det) > 1e-12
        invdet = np.zeros_like(det)
        invdet[good] = 1./det[good]
        for offset in offsets:
            s = start+offset-triangle[:, 0]
            u = invdet*np.einsum('ij,ij->i', s, h)
            q = np.cross(s, edge1)
            v = invdet*(q @ direction)
            t = invdet*np.einsum('ij,ij->i', edge2, q)
            if np.any(good & (u >= 0) & (v >= 0) & (u+v <= 1) & (t >= 0) & (t < 1-1e-5)):
                return True
        return False


def mesh_triangles(path):
    """Read local binary STL in meters; do not approximate table clearance."""
    data = Path(path).read_bytes()
    count = struct.unpack_from('<I', data, 80)[0]
    if len(data) != 84 + count * 50:
        raise ValueError(f'Expected binary STL: {path}')
    dtype = np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
    return np.frombuffer(data, dtype=dtype, offset=84)['vertices'].astype(float) * .001
