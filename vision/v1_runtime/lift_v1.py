import math
import signal
import time

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.signals import SignalHandlerOptions
from rclpy.action.graph import get_action_client_names_and_types_by_node

from sensor_msgs.msg import JointState
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from action_msgs.msg import GoalStatus

from raise_v1 import NAMES, TARGET, LOW, HIGH, MARGIN

ACTION = "/arm_controller/follow_joint_trajectory"


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node("v1_initial_lift")

    sample = None
    interrupted = False
    pending = None
    handle = None
    result_future = None

    def interrupt(*args):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)

    def callback(msg):
        nonlocal sample
        sample = (msg, time.monotonic())

    sub = node.create_subscription(
        JointState, "/joint_states", callback, 10
    )

    client = ActionClient(
        node, FollowJointTrajectory, ACTION
    )

    def check():
        if interrupted:
            raise RuntimeError("Interrupted")

        if sample is None:
            raise RuntimeError("No joint feedback")

        msg, received = sample

        stamp = (
            msg.header.stamp.sec * 1000000000
            + msg.header.stamp.nanosec
        )

        age = (
            node.get_clock().now().nanoseconds - stamp
        ) / 1e9

        if (
            time.monotonic() - received > 0.2
            or not 0 <= age <= 0.25
        ):
            raise RuntimeError("Stale joint feedback")

        idx = [msg.name.index(n) for n in NAMES]
        q = [msg.position[i] for i in idx]
        v = [msg.velocity[i] for i in idx]

        grip = msg.position[
            msg.name.index("gripper_left_joint")
        ]

        if not all(map(math.isfinite, q + v + [grip])):
            raise RuntimeError("Invalid joint feedback")

        if any(
            not lo + MARGIN <= x <= hi - MARGIN
            for x, lo, hi in zip(q, LOW, HIGH)
        ):
            raise RuntimeError("Joint margin violated")

        if not -0.010 <= grip <= 0.019:
            raise RuntimeError(
                "Gripper feedback outside model limits"
            )

        return q, v

    def stationary():
        deadline = time.monotonic() + 5.0
        since = None

        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)

            if interrupted:
                raise RuntimeError("Interrupted")

            if sample is None:
                continue

            q, v = check()

            if max(map(abs, v)) <= 0.01:
                if since is None:
                    since = time.monotonic()

                if time.monotonic() - since >= 0.5:
                    return q
            else:
                since = None

        raise RuntimeError("Arm is not stationary")

    def wait(future, seconds, guard=True):
        deadline = time.monotonic() + seconds

        while not future.done():
            if time.monotonic() >= deadline:
                raise TimeoutError("Action timeout")

            rclpy.spin_once(node, timeout_sec=0.05)

            if guard:
                check()

        return future.result()

    try:
        if not client.wait_for_server(timeout_sec=5):
            raise RuntimeError("Arm action unavailable")

        start = stationary()

        print("CURRENT:", start)
        print("RAISED TARGET:", TARGET)

        if max(abs(a-b) for a,b in zip(start,TARGET)) <= 0.02:
            print("ALREADY RAISED")
            return

        print("DURATION: 15 seconds")
        print("Check full lift path and physical clearance.")
        print("Keep emergency stop ready.")

        if input("Type RAISE to lift: ").strip() != "RAISE":
            raise RuntimeError("Lift not authorized")

        # Refresh feedback after operator confirmation.
        sample = None
        current = stationary()

        if max(abs(a-b) for a,b in zip(start,current)) > 0.02:
            raise RuntimeError("Initial pose changed")

        for name, namespace in node.get_node_names_and_namespaces():
            if name == node.get_name() and namespace == node.get_namespace():
                continue

            actions = get_action_client_names_and_types_by_node(
                node, name, namespace
            )

            if any(action == ACTION for action, _ in actions):
                raise RuntimeError(
                    "Competing arm action client: " + name
                )

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = NAMES

        point = JointTrajectoryPoint()
        point.positions = TARGET
        point.velocities = [0.0] * 4
        point.time_from_start.sec = 15

        goal.trajectory.points = [point]

        print("STARTING HISTORICAL LIFT")

        pending = client.send_goal_async(goal)
        handle = wait(pending, 5.0)

        if not handle.accepted:
            raise RuntimeError("Lift rejected")

        result_future = handle.get_result_async()
        response = wait(result_future, 22.0)

        if (
            response.status != GoalStatus.STATUS_SUCCEEDED
            or response.result.error_code != 0
        ):
            raise RuntimeError("Lift execution failed")

        print("LIFT ACTION = PASS")

    except BaseException:
        try:
            if handle is None and pending is not None:
                handle = wait(pending, 3.0, guard=False)

            if handle is not None and handle.accepted:
                if result_future is None:
                    result_future = handle.get_result_async()

                if not result_future.done():
                    wait(
                        handle.cancel_goal_async(),
                        3.0,
                        guard=False
                    )

                terminal = wait(
                    result_future, 5.0, guard=False
                )

                if terminal.status not in (
                    GoalStatus.STATUS_CANCELED,
                    GoalStatus.STATUS_ABORTED,
                    GoalStatus.STATUS_SUCCEEDED
                ):
                    raise RuntimeError("Nonterminal goal")

                print("GOAL TERMINAL STATUS:", terminal.status)

        except BaseException as exc:
            print("STOP UNCONFIRMED:", exc)
            print("Use physical emergency stop if unsafe.")

        print("FINAL TRACKING BLOCKED")
        raise

    finally:
        client.destroy()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
