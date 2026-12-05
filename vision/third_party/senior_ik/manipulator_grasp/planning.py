"""Candidate generation, conservative full-path visibility and collision checks."""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .geometry import Cube, finite, from_pose, inverse, points, pose_error
from .kinematics import HIGH, LOW, interpolate


@dataclass
class Path:
    name: str
    joints: list
    grip: float
    attached: bool = False


def require_geometry(config):
    p = config['planning']
    if p['table'] is None or p['workspace'] is None:
        raise ValueError('Measure/configure table and workspace before planning')
    table = p['table']
    finite(table['center_xy'], (2,))
    if np.any(finite(table['size_xy'], (2,)) <= 0) or not math.isfinite(table['top_z']):
        raise ValueError('Invalid table geometry')
    low, high = finite(p['workspace']['min'], (3,)), finite(p['workspace']['max'], (3,))
    if np.any(low >= high):
        raise ValueError('Invalid workspace bounds')


class PathChecker:
    def __init__(self, config, arm, observation):
        require_geometry(config)
        self.c, self.arm, self.cube = config, arm, Cube(config['cube'])
        self.cube_pose = from_pose(observation['pose'])
        self.camera = from_pose(observation['camera_pose'])
        self.k = finite(observation['camera_matrix'], (3, 3))
        self.distortion = finite(observation['distortion'])
        self.image_size = finite(observation['image_size'], (2,))
        self.worst_visible = 6

    def visible_faces(self, cube_pose, boxes):
        visible = []
        camera_cube = inverse(self.camera) @ cube_pose
        for mid, face in self.cube.faces.items():
            world_face = cube_pose @ face['transform']
            toward_camera = self.camera[:3, 3] - world_face[:3, 3]
            if world_face[:3, 2] @ toward_camera / np.linalg.norm(toward_camera) < self.c['perception']['min_face_cosine']:
                continue
            optical_corners = points(camera_cube, face['corners'])
            if optical_corners[:, 2].min() <= .01:
                continue
            projected, _ = cv2.projectPoints(optical_corners, np.zeros(3), np.zeros(3), self.k, self.distortion)
            uv = projected.reshape(4, 2)
            if np.any(uv < 3) or np.any(uv >= self.image_size-3):
                continue
            if np.linalg.norm(uv-np.roll(uv, -1, axis=0), axis=1).min() < self.c['perception']['min_edge_px']:
                continue
            corners = points(cube_pose, face['corners'])
            # Corners, edge midpoints, center: conservative line-of-sight gate.
            rays = np.concatenate([corners, (corners+np.roll(corners, -1, axis=0))/2, [corners.mean(axis=0)]])
            if any(box.blocks(self.camera[:3, 3], target, self.c['planning']['visibility_margin_m']) for target in rays for box in boxes):
                continue
            visible.append(mid)
        return visible

    def check(self, q, grip, cube_pose=None, contact=False):
        q = finite(q, (4,))
        p, g = self.c['planning'], self.c['gripper']
        if np.any(q < LOW+p['min_limit_margin_rad']) or np.any(q > HIGH-p['min_limit_margin_rad']):
            raise ValueError('Joint limit margin violated')
        if not g['min_joint_m'] <= grip <= g['max_joint_m']:
            raise ValueError('Gripper outside model limits')
        cube_pose = self.cube_pose if cube_pose is None else cube_pose
        target = self.cube.box(cube_pose)
        boxes = self.arm.boxes(q, grip)
        table = p['table']
        table_low = np.array(table['center_xy']) - np.array(table['size_xy'])/2
        table_high = np.array(table['center_xy']) + np.array(table['size_xy'])/2
        for box in boxes + [target]:
            vertices = box.vertices()
            overlap = np.all(vertices[:, :2].max(axis=0) >= table_low) and np.all(vertices[:, :2].min(axis=0) <= table_high)
            clearance = -.001 if box is target else p['table_clearance_m']
            if overlap and vertices[:, 2].min() < table['top_z']+clearance:
                raise ValueError(f'Table clearance violated: {box.name}')
        for box in boxes:
            if contact and box.name.startswith('gripper_'):
                continue  # intended finger contacts only; all other links checked
            if box.intersects(target, p['collision_margin_m']):
                raise ValueError(f'Robot/target clearance violated: {box.name}')
        visible = self.visible_faces(cube_pose, boxes)
        if not visible:
            raise ValueError('No complete target face remains visible along path')
        self.worst_visible = min(self.worst_visible, len(visible))
        return visible

    def check_path(self, path, grasp_q, remote_check=None):
        tool_cube = inverse(self.arm.fk(grasp_q)) @ self.cube_pose
        samples = []
        for a, b in zip(path.joints, path.joints[1:]):
            samples.extend(interpolate(a, b, self.c['planning']['max_joint_step_rad'])[:-1])
        samples.append(path.joints[-1])
        for q in samples:
            cube_pose = self.arm.fk(q) @ tool_cube if path.attached else self.cube_pose
            self.check(q, path.grip, cube_pose, path.attached)
            if remote_check is not None:
                remote_check(q, path.grip, tool_cube if path.attached else None)
        return len(samples)


def cartesian_path(arm, start, end, pitch, seed, config):
    count = max(1, int(np.ceil(np.linalg.norm(end-start)/config['planning']['cartesian_step_m'])))
    qs = [finite(seed, (4,))]
    for i in range(1, count+1):
        position = start+(end-start)*i/count
        choices = arm.ik(position, pitch, config['planning']['min_limit_margin_rad'])
        if not choices:
            raise ValueError('Cartesian segment has unreachable intermediate position')
        q = min(choices, key=lambda v: np.linalg.norm(v-qs[-1]))
        if np.max(np.abs(q-qs[-1])) > .15:
            raise ValueError('Cartesian IK branch discontinuity')
        # Verify interpolated TCP chord rather than trusting endpoint IK alone.
        for j, v in enumerate(interpolate(qs[-1], q, config['planning']['max_joint_step_rad'])):
            actual = arm.fk(v)[:3, 3]
            a = start+(end-start)*(i-1)/count
            b = position
            alpha = np.clip((actual-a) @ (b-a) / max(float((b-a) @ (b-a)), 1e-16), 0, 1)
            if np.linalg.norm(actual-(a+alpha*(b-a))) > config['planning']['max_cartesian_error_m']:
                raise ValueError('Joint interpolation deviates from Cartesian corridor')
        qs.append(q)
    return qs


def candidates(config, arm, cube_pose, seed):
    require_geometry(config)
    p, g = config['planning'], config['gripper']
    center = cube_pose[:3, 3]
    if np.any(center < p['workspace']['min']) or np.any(center > p['workspace']['max']):
        raise ValueError('Target center outside configured workspace')
    # First version is for a face-flat, stationary tabletop cube.
    normal_alignment = np.max(np.abs(cube_pose[2, :3]))
    if math.acos(np.clip(normal_alignment, -1, 1)) > np.deg2rad(p['max_cube_tilt_deg']):
        raise ValueError('Cube is not resting flat within tilt tolerance')
    side = config['cube']['side_m']
    bottom = Cube(config['cube']).box(cube_pose).vertices()[:, 2].min()
    if abs(bottom-p['table']['top_z']) > .004:
        raise ValueError('Cube is not on the measured table')
    footprint = Cube(config['cube']).box(cube_pose).vertices()[:, :2]
    table_low = np.array(p['table']['center_xy'])-np.array(p['table']['size_xy'])/2
    table_high = np.array(p['table']['center_xy'])+np.array(p['table']['size_xy'])/2
    if np.any(footprint.min(axis=0) < table_low) or np.any(footprint.max(axis=0) > table_high):
        raise ValueError('Cube is not fully supported by the configured table')
    results = []
    for pitch in p['pitches_rad']:
        for q in arm.ik(center, pitch, p['min_limit_margin_rad']):
            tool = arm.fk(q)
            alignment = np.max(np.abs(tool[:3, 1] @ cube_pose[:3, :3]))
            if math.acos(np.clip(alignment, -1, 1)) > np.deg2rad(p['max_face_alignment_deg']):
                continue
            width = side * np.sum(np.abs(tool[:3, 1] @ cube_pose[:3, :3]))
            open_gap = g['gap_at_zero_m']+g['gap_per_joint']*g['open_joint_m']
            if width+g['opening_margin_m'] > open_gap:
                continue
            approach = tool[:3, 0]
            if approach[2] > -.5:
                continue
            pre = center-approach*p['approach_m']
            lifted = center+np.array([0, 0, p['lift_m']])
            try:
                # Build descend backwards to keep the intended grasp branch.
                reverse = cartesian_path(arm, center, pre, pitch, q, config)
                descend = list(reversed(reverse))
                lift = cartesian_path(arm, center, lifted, pitch, q, config)
            except ValueError:
                continue
            results.append({'grasp_q': q, 'pre_q': descend[0], 'descend': descend, 'lift': lift,
                            'pitch': pitch, 'width_m': width,
                            'cost': float(np.linalg.norm(descend[0]-seed))})
    return sorted(results, key=lambda v: v['cost'])


def retime(joints, config):
    """Stop-to-stop quintics with analytical velocity/acceleration bounds.

    Conservative for commissioning; no shortest-angle wrapping of bounded joints.
    Each emitted interval is on the same quintic the ROS controller interpolates.
    """
    p = config['planning']
    if not joints:
        raise ValueError('Empty trajectory')
    out, elapsed = [], 0.
    for a, b in zip(joints, joints[1:]):
        a, b = finite(a, (4,)), finite(b, (4,))
        delta = b-a
        if np.max(np.abs(delta)) < 1e-10:
            continue
        duration = max(p['min_segment_s'], 1.875*np.max(np.abs(delta))/p['max_joint_velocity_rad_s'],
                       math.sqrt(5.774*np.max(np.abs(delta))/p['max_joint_acceleration_rad_s2']))
        count = max(2, int(math.ceil(duration/.05)), int(math.ceil(np.max(np.abs(delta))/p['max_joint_step_rad']*2)))
        for i in range(0 if not out else 1, count+1):
            u = i/count
            h = 10*u**3-15*u**4+6*u**5
            dh = (30*u**2-60*u**3+30*u**4)/duration
            ddh = (60*u-180*u**2+120*u**3)/duration**2
            out.append({'q': a+delta*h, 'v': delta*dh, 'a': delta*ddh, 't': elapsed+duration*u})
        elapsed += duration
    if not out:
        # Already at the stage goal: keep a bounded hold, never invent movement.
        q = finite(joints[0], (4,))
        out = [{'q': q.copy(), 'v': np.zeros(4), 'a': np.zeros(4), 't': t}
               for t in [0., p['min_segment_s']]]
        elapsed = p['min_segment_s']
    if elapsed > p['max_trajectory_s']:
        raise ValueError('Excessively long trajectory')
    return out
