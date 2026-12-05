#!/usr/bin/env python3

import os
import sys
import time
import fcntl
import yaml
import numpy as np

from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import Future

import rclpy
from rclpy.signals import SignalHandlerOptions
from moveit_msgs.srv import GetStateValidity
from action_msgs.msg import GoalStatus

ROOT = Path(__file__).resolve().parents[1]

assert ROOT.name == "openmanipulator-x-dynamic-grasp-v1"
assert os.environ.get("ROS_DOMAIN_ID") == "201"

os.environ["TRACK_CLASS"] = "blue block"

sys.path.insert(0, str(ROOT / "vision/run_nodes"))

import v1_xyz_core_v21 as v1

PROFILE = yaml.safe_load(
    (ROOT / "peer/config/motion_profile.yaml").read_text()
)

NAMES = ["joint1", "joint2", "joint3", "joint4"]

PERIOD = 1.0 / v1.CONTROL_HZ
STEP_LIMIT = v1.MAX_JOINT_STEP

class Capture:

    def __init__(self):
        self.goal = None

    def server_is_ready(self):
        return True

    def send_goal_async(self, goal):
        self.goal = goal
        f = Future()
        f.set_result(SimpleNamespace(accepted=True))
        return f


class DynamicTracker(v1.FastTracker):

    def __init__(self):
        super().__init__()

        self.timer.cancel()

        self.real_action = self.action
        self.capture = Capture()
        self.action = self.capture

        self.validity = self.create_client(
            GetStateValidity,
            "/check_state_validity"
        )

        self.joint_msg = None
        self.joint_seen = 0.0
        self.target_stamp = 0
        self.confirmed = 0

    def stamp(self, msg):
        s = msg.header.stamp
        return s.sec * 1000000000 + s.nanosec

    def stamp_ok(self, stamp, limit):
        age = (
            self.get_clock().now().nanoseconds - stamp
        ) / 1e9
        return stamp > 0 and -0.05 <= age <= limit

    def joint_cb(self, msg):
        if not self.stamp_ok(self.stamp(msg), 0.15):
            return

        p = dict(zip(msg.name, msg.position))

        if not all(n in p for n in NAMES):
            return

        if not np.all(np.isfinite(list(p.values()))):
            return

        super().joint_cb(msg)

        self.joint_msg = msg
        self.joint_seen = time.monotonic()

    def clear_target(self):
        self.target_world = None
        self.target_seen = None
        self.target_id = None
        self.confirmed = 0

    def detection_cb(self, msg):
        stamp = self.stamp(msg)

        if stamp <= self.target_stamp:
            return

        if not self.stamp_ok(stamp, v1.TARGET_STALE_SEC):
            return

        self.target_stamp = stamp

        if self.target_seen is not None:
            if time.monotonic()-self.target_seen > v1.TARGET_STALE_SEC:
                self.clear_target()

        previous = self.target_seen
        previous_id = self.target_id

        super().detection_cb(msg)

        if self.target_seen == previous:
            self.clear_target()
            return

        if self.target_id == previous_id:
            self.confirmed += 1
        else:
            self.confirmed = 1

    def fresh(self):
        now = time.monotonic()

        return (
            self.q is not None
            and self.joint_msg is not None
            and now-self.joint_seen < 0.15
            and self.stamp_ok(self.stamp(self.joint_msg), 0.15)
            and self.target_seen is not None
            and now-self.target_seen < v1.TARGET_STALE_SEC
            and self.stamp_ok(self.target_stamp, v1.TARGET_STALE_SEC)
            and self.confirmed >= 2
        )


def wait(node, future, timeout):
    rclpy.spin_until_future_complete(
        node, future, timeout_sec=timeout
    )

    if not future.done():
        raise RuntimeError("REQUEST TIMEOUT")

    return future.result()


def check_path(node, q0, q1, previous, deadline):

    p = dict(zip(
        node.joint_msg.name,
        node.joint_msg.position
    ))

    paths = [(q0, q1)]

    if previous is not None:
        paths.append((previous, q1))

    futures = []

    for start, end in paths:

        count = max(
            5,
            int(np.ceil(
                np.max(np.abs(end-start))/0.02
            ))+1
        )

        for u in np.linspace(0, 1, count):

            q = start + u*(end-start)
            p.update(zip(NAMES, q.tolist()))

            req = GetStateValidity.Request()
            req.robot_state.is_diff = True
            req.robot_state.joint_state.name = list(p)
            req.robot_state.joint_state.position = list(p.values())

            futures.append(
                node.validity.call_async(req)
            )

    while not all(f.done() for f in futures):

        if time.monotonic() >= deadline or not node.fresh():

            for f in futures:
                if not f.done():
                    f.cancel()

            return False

        rclpy.spin_once(node, timeout_sec=0.002)

    for f in futures:
        if not f.result().valid:
            raise RuntimeError(
                "COLLISION OR INVALID STATE"
            )

    return True


def main():

    lock = open(ROOT / "peer/.auto_task.lock", "a")

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX | fcntl.LOCK_NB
    )

    rclpy.init(
        signal_handler_options=SignalHandlerOptions.NO
    )

    node = DynamicTracker()

    active = None
    result = None
    pending = None
    previous = None
    outstanding = []
    count = 0

    def stop_motion():
        nonlocal active, result, previous

        if active is not None:

            if not result.done():
                wait(node, active.cancel_goal_async(), 1.0)

            final = wait(node, result, 2.0)

            if final.status not in (
                GoalStatus.STATUS_CANCELED,
                GoalStatus.STATUS_SUCCEEDED
            ):
                raise RuntimeError("STOP RESULT ABNORMAL")

            print("ACTIVE TRAJECTORY STOPPED")

        active = None
        result = None
        previous = None

    try:

        assert node.real_action.wait_for_server(
            timeout_sec=5.0
        ), "ARM ACTION NOT READY"

        assert node.validity.wait_for_service(
            timeout_sec=5.0
        ), "MOVEIT NOT READY"

        print("===== DYNAMIC TRACKING V2 =====")
        print("XYZ TRACKING | OFFSET Z = +50mm")
        print("CONTROL HZ =", v1.CONTROL_HZ)
        print("HORIZON =", v1.HORIZON_SEC)
        print("JOINT COMMAND STEP LIMIT =", STEP_LIMIT)
        print("GRASP = OFF")

        if input("Type TRACK to start: ").strip() != "TRACK":
            return

        next_tick = time.monotonic()

        while rclpy.ok():

            rclpy.spin_once(node, timeout_sec=0.005)

            remaining = []

            for f in outstanding:

                if f.done():
                    status = f.result().status

                    if status not in (
                        GoalStatus.STATUS_CANCELED,
                        GoalStatus.STATUS_SUCCEEDED
                    ):
                        raise RuntimeError("TRAJECTORY ABORTED")
                else:
                    remaining.append(f)

            outstanding = remaining

            if not node.fresh():
                stop_motion()
                node.status("HOLD: WAITING FOR FRESH TARGET")
                continue

            now = time.monotonic()

            if now < next_tick:
                continue

            next_tick = now + PERIOD

            node.capture.goal = None

            # Original V1 tracking algorithm.
            node.control_cb()

            goal = node.capture.goal

            if goal is None:
                stop_motion()
                continue

            q0 = node.q.copy()

            desired = np.array(
                goal.trajectory.points[0].positions
            )

            delta = desired-q0

            scale = min(
                1.0,
                STEP_LIMIT/max(
                    np.max(np.abs(delta)), 1e-9
                )
            )

            q1 = q0 + delta*scale

            if not np.all(np.isfinite(q1)):
                raise RuntimeError("INVALID JOINT COMMAND")

            if not check_path(
                node, q0, q1, previous, now+0.08
            ):
                if not node.fresh():
                    stop_motion()
                else:
                    node.status("HOLD: COLLISION CHECK DEADLINE")
                continue

            if not node.fresh():
                stop_motion()
                continue

            actual = node.q.copy()

            # The arm may still be executing the last goal.
            # Accept normal progress along its checked path.
            reference = q0

            if previous is not None:
                v = previous-q0
                u = np.clip(
                    np.dot(actual-q0, v) /
                    max(np.dot(v, v), 1e-12),
                    0.0, 1.0
                )
                reference = q0 + u*v

            if np.max(np.abs(actual-reference)) > 0.01:
                node.status("HOLD: START STATE CHANGED")
                continue

            if np.max(np.abs(q1-actual)) > STEP_LIMIT:
                node.status("HOLD: JOINT STEP LIMIT")
                continue

            goal.trajectory.points[0].positions = q1.tolist()

            pending = node.real_action.send_goal_async(goal)

            new_handle = wait(node, pending, 0.08)

            if not new_handle.accepted:
                pending = None
                raise RuntimeError("GOAL REJECTED")

            active = new_handle
            result = active.get_result_async()

            pending = None
            outstanding.append(result)
            previous = q1.copy()

            count += 1

            if count % 10 == 0:
                print("REAL GOALS SENT =", count)

    except KeyboardInterrupt:
        print("TRACKING STOP REQUESTED")

    finally:
        try:
            if pending is not None:
                h = wait(node, pending, 1.0)

                if h.accepted:
                    active = h
                    result = h.get_result_async()

            stop_motion()

        except Exception as e:
            print("STOP NOT VERIFIED:", e)
            print("USE PHYSICAL SAFETY STOP")

        node.destroy_node()
        rclpy.try_shutdown()
        lock.close()

if __name__ == "__main__":
    main()
