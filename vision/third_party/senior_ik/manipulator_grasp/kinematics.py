"""Analytic IK for the checked Z-Y-Y-Y chain; no fictitious wrist yaw."""
from pathlib import Path
import math
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import Box, finite, mesh_triangles, points, transform

NAMES = ['joint1', 'joint2', 'joint3', 'joint4']
LOW = np.array([-np.pi, -1.5, -1.5, -1.7])
HIGH = np.array([np.pi, 1.5, 1.4, 1.97])


def rot(axis, angle):
    return Rotation.from_euler(axis, angle).as_matrix()


class Arm:
    def __init__(self, tcp_offset=(0., 0., 0.), mesh_dir=None):
        self.tcp_offset = finite(tcp_offset, (3,))
        self.mount = transform(rot('x', np.pi))
        self.meshes = {}
        if mesh_dir is not None:
            for name in ['link1', 'link2', 'link3', 'link4', 'link5', 'gripper_left_palm', 'gripper_right_palm']:
                triangles = mesh_triangles(Path(mesh_dir) / (name + '.stl'))
                vertices = np.unique(triangles.reshape(-1, 3), axis=0)
                lo, hi = vertices.min(axis=0), vertices.max(axis=0)
                self.meshes[name] = ((lo+hi)/2, (hi-lo)/2, vertices, triangles)

    def frames(self, q, gripper=.019):
        q = finite(q, (4,))
        frames = {'link1': self.mount.copy()}
        t = self.mount.copy()
        for i, (xyz, axis) in enumerate([([.012, 0, .017], 'z'), ([0, 0, .0595], 'y'), ([.024, 0, .128], 'y'), ([.124, 0, 0], 'y')]):
            t = t @ transform(rot(axis, q[i]), xyz)
            frames[f'link{i+2}'] = t
        for side, sign in [('left', 1), ('right', -1)]:
            frames[f'gripper_{side}_palm'] = t @ transform(translation=[.0817, sign*(.021+gripper), 0])
        frames['end_effector_link'] = t @ transform(translation=[.126, 0, 0])
        frames['tcp'] = frames['end_effector_link'] @ transform(translation=self.tcp_offset)
        return frames

    def fk(self, q):
        return self.frames(q)['tcp']

    def boxes(self, q, gripper):
        if not self.meshes:
            raise ValueError('Real robot mesh bounds are required')
        frames = self.frames(q, gripper)
        boxes = []
        for name, (center, half, vertices, triangles) in self.meshes.items():
            # link2 visual/collision has an additional +19 mm local Z offset.
            offset = [0, 0, .019] if name == 'link2' else [0, 0, 0]
            mesh_frame = frames[name] @ transform(translation=offset)
            boxes.append(Box(name, mesh_frame @ transform(translation=center), half, points(mesh_frame, vertices), triangles-center))
        return boxes

    def ik(self, position, pitch, margin=.03):
        """Return all in-limit branches, including negative radial reach branches."""
        p = self.mount[:3, :3].T @ finite(position, (3,)) - np.array([.012, 0, .017])
        bearing = math.atan2(p[1], p[0])
        radius = np.linalg.norm(p[:2])
        if radius < abs(self.tcp_offset[1]) or radius < 1e-9:
            return []
        lateral = math.asin(self.tcp_offset[1]/radius)
        result = []
        for q1 in [bearing-lateral, bearing + np.pi+lateral, bearing - np.pi+lateral]:
            if not LOW[0] + margin <= q1 <= HIGH[0] - margin:
                continue
            # Remove contact TCP offset, then fixed end_effector length.
            r = rot('z', q1) @ rot('y', pitch)
            wrist = rot('z', -q1) @ (p - r @ (np.array([.126, 0, 0]) + self.tcp_offset)) - np.array([0, 0, .0595])
            if abs(wrist[1]) > 1e-6:
                continue
            x, z = wrist[0], wrist[2]
            l1, l2 = math.hypot(.024, .128), .124
            cosine = (x*x + z*z - l1*l1 - l2*l2) / (2*l1*l2)
            if abs(cosine) > 1 + 1e-9:
                continue
            alpha = math.atan2(.128, .024)
            for delta in [math.acos(np.clip(cosine, -1, 1)), -math.acos(np.clip(cosine, -1, 1))]:
                theta = math.atan2(z, x) - math.atan2(l2*math.sin(delta), l1+l2*math.cos(delta))
                q2 = alpha - theta
                q3 = -alpha - delta
                for q2v in [q2-2*np.pi, q2, q2+2*np.pi]:
                    for q3v in [q3-2*np.pi, q3, q3+2*np.pi]:
                        q = np.array([q1, q2v, q3v, pitch-q2v-q3v])
                        if np.all(q >= LOW+margin) and np.all(q <= HIGH-margin):
                            if np.linalg.norm(self.fk(q)[:3, 3]-position) < 1e-7 and not any(np.linalg.norm(q-v) < 1e-6 for v in result):
                                result.append(q)
        return result


def interpolate(a, b, max_step):
    # Bounded revolute joints: intentionally never wrap across +/-pi.
    a, b = finite(a, (4,)), finite(b, (4,))
    count = max(1, int(np.ceil(np.max(np.abs(b-a))/max_step)))
    return [a+(b-a)*i/count for i in range(count+1)]


def verify_description(text):
    """Reject changed axes, mounting, offsets, limits or prefixed model names."""
    root = ET.fromstring(text)
    joints = {v.get('name'): v for v in root.findall('joint')}
    specifications = [
        ('world_fixed', [0, 0, 0], None, [np.pi, 0, 0]),
        ('joint1', [.012, 0, .017], [0, 0, 1], [0, 0, 0]),
        ('joint2', [0, 0, .0595], [0, 1, 0], [0, 0, 0]),
        ('joint3', [.024, 0, .128], [0, 1, 0], [0, 0, 0]),
        ('joint4', [.124, 0, 0], [0, 1, 0], [0, 0, 0]),
        ('end_effector_joint', [.126, 0, 0], None, [0, 0, 0]),
        ('gripper_left_joint', [.0817, .021, 0], [0, 1, 0], [0, 0, 0]),
        ('gripper_right_joint', [.0817, -.021, 0], [0, -1, 0], [0, 0, 0]),
    ]
    parents = ['world', 'link1', 'link2', 'link3', 'link4', 'link5', 'link5', 'link5']
    children = ['link1', 'link2', 'link3', 'link4', 'link5', 'end_effector_link', 'gripper_left_link', 'gripper_right_link']
    for (name, xyz, axis, rpy), parent, child in zip(specifications, parents, children):
        j = joints[name]
        expected_type = 'revolute' if name in NAMES else ('prismatic' if name.startswith('gripper_') else 'fixed')
        if j.get('type') != expected_type:
            raise ValueError('Unexpected robot joint type: '+name)
        if j.find('parent').get('link') != parent or j.find('child').get('link') != child:
            raise ValueError('Unexpected robot chain: '+name)
        origin = j.find('origin')
        if not np.allclose(np.fromstring(origin.get('xyz', '0 0 0'), sep=' '), xyz, atol=1e-8) or not np.allclose(np.fromstring(origin.get('rpy', '0 0 0'), sep=' '), rpy, atol=1e-8):
            raise ValueError('Unexpected robot origin: '+name)
        if axis is not None and not np.allclose(np.fromstring(j.find('axis').get('xyz'), sep=' '), axis, atol=1e-8):
            raise ValueError('Unexpected robot joint axis: '+name)
    for i, name in enumerate(NAMES):
        limit = joints[name].find('limit')
        if not np.allclose([float(limit.get('lower')), float(limit.get('upper'))], [LOW[i], HIGH[i]], atol=1e-8):
            raise ValueError('Unexpected robot limits: '+name)
    if joints['gripper_right_joint'].find('mimic').get('joint') != 'gripper_left_joint':
        raise ValueError('Unexpected gripper mimic')
    for link in ['link1', 'link2', 'link3', 'link4', 'link5', 'gripper_left_link', 'gripper_right_link']:
        collisions = root.find(f"link[@name='{link}']").findall('collision')
        if len(collisions) != 1:
            raise ValueError('Unexpected collision geometry count: '+link)
        origin = collisions[0].find('origin')
        xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')
        expected_offset = [0, 0, .019] if link == 'link2' else [0, 0, 0]
        mesh = collisions[0].find('geometry/mesh')
        filename = link.replace('_link', '_palm')+'.stl' if link.startswith('gripper_') else link+'.stl'
        if mesh is None or not mesh.get('filename').endswith('/'+filename) or not np.allclose(np.fromstring(mesh.get('scale', '1 1 1'), sep=' '), [.001]*3):
            raise ValueError('Unexpected robot mesh: '+link)
        if not np.allclose(xyz, expected_offset) or not np.allclose(rpy, [0, 0, 0]):
            raise ValueError('Unexpected collision origin: '+link)
