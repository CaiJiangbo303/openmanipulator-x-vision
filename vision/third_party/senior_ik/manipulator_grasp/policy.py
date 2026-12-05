"""Fail-closed observations and action orchestration, independent of ROS."""
import copy
import threading
import time

import numpy as np

from .geometry import finite, from_pose, pose_error
from .perception import model_digest


class TargetGate:
    def __init__(self, config):
        self.c, self.data, self.received, self.last_stamp = config, None, 0., 0
        self.reason = 'no_observation'
        self.lock = threading.Lock()

    def update(self, data, now_ns, monotonic=None):
        with self.lock:
            if isinstance(data, dict):
                stamp = data.get('stamp_ns', 0)
                if type(stamp) is int and 0 < stamp <= self.last_stamp:
                    # Delayed/replayed older frames cannot revoke a newer valid
                    # frame or extend its lifetime. New invalid frames do revoke.
                    return False
            self.data = None  # invalid messages immediately revoke old validity
            self.reason = 'new_observation_invalid'
            self.received = time.monotonic() if monotonic is None else monotonic
            if not isinstance(data, dict):
                raise ValueError('Target must be an object')
            if data.get('schema_version') != 1 or data.get('frame_id') != self.c['world_frame'] or data.get('optical_frame') != self.c['optical_frame']:
                raise ValueError('Target schema/frame mismatch')
            if data.get('model_digest') != model_digest(self.c):
                raise ValueError('Tracker/task cube models differ')
            stamp = data.get('stamp_ns', 0)
            if type(stamp) is not int or stamp <= 0:
                raise ValueError('Invalid target timestamp')
            age = (now_ns-stamp)*1e-9
            if not 0 <= age <= self.c['perception']['max_age_s']:
                raise ValueError('Target timestamp stale or in future')
            self.last_stamp = stamp
            if data.get('valid') is not True:
                raise ValueError(data.get('reason', 'Invalid observation'))
            from_pose(data['pose'])
            from_pose(data['camera_pose'])
            finite(data['camera_matrix'], (3, 3))
            finite(data['image_size'], (2,))
            quality = data['quality']
            error = float(quality['reprojection_px'])
            if not np.isfinite(error) or not 0 <= error <= self.c['perception']['max_reprojection_px'] or not quality['visible_ids']:
                raise ValueError('Invalid target quality')
            self.data = copy.deepcopy(data)
            self.reason = 'ok'
            return True

    def snapshot(self, now_ns, monotonic=None):
        with self.lock:
            mono = time.monotonic() if monotonic is None else monotonic
            if self.data is None or mono-self.received > self.c['perception']['max_age_s']:
                raise ValueError('No fresh valid target: '+self.reason)
            age = (now_ns-self.data['stamp_ns'])*1e-9
            if not 0 <= age <= self.c['perception']['max_age_s']:
                raise ValueError('Target expired or clock changed')
            return copy.deepcopy(self.data)


def check_drift(reference, observed, translation, degrees):
    p, angle = pose_error(reference, observed)
    if p > translation or angle > np.deg2rad(degrees):
        raise ValueError(f'Target drift exceeds tolerance: {p:.4f} m, {np.rad2deg(angle):.2f} deg')


def only_support_contacts(contacts, support_id, near_support, constraints=()):
    """Permit <=1 mm target/support overlap, matching the local table policy.

    Contacts are (body1, body2, depth); robot contacts and unknown/empty results
    always fail. Used only for an attached preview at the support surface.
    """
    if not isinstance(support_id, str) or not support_id or not near_support or not contacts or not all(constraints):
        return False
    expected = {support_id, 'grasp_cube_preview'}
    return all({a, b} == expected and np.isfinite(depth) and 0 <= depth <= .001 for a, b, depth in contacts)


class Runner:
    """No automatic release or unvalidated recovery motion on any failure.

    Backend is responsible for collision rechecks and cancellable action waits.
    Separating this policy permits deterministic fault-injection tests.
    """
    def __init__(self, backend):
        self.backend, self.state = backend, 'IDLE'

    def transition(self, state):
        self.state = state
        self.backend.status(state)

    def run(self, plan, align_only=False):
        closed = False
        try:
            self.backend.preflight(plan)
            self.transition('OPENING')
            self.backend.open(plan)
            self.transition('TRANSIT')
            self.backend.move(plan, 'transit')
            if align_only:
                self.transition('ALIGNMENT_READY')
                return
            self.transition('DESCEND')
            self.backend.move(plan, 'descend')
            self.transition('CLOSING')
            # Closing may make contact even when the action later reports failure.
            closed = True
            self.backend.close(plan)
            self.transition('LIFTING')
            self.backend.move(plan, 'lift')
            self.transition('VERIFYING')
            self.backend.verify(plan)
            self.transition('HELD_VERIFIED')
        except Exception:
            self.transition('STOPPING_HOLD' if closed else 'STOPPING')
            try:
                self.backend.stop()
            except Exception:
                self.transition('STOP_UNCONFIRMED_HOLD' if closed else 'STOP_UNCONFIRMED')
                raise
            self.transition('FAILED_HOLD' if closed else 'FAILED')
            raise
