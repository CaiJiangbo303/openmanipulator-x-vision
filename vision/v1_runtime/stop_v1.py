import os
import sys
import time
import math
import signal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "v1_runtime/managed_run.pids"
HW = ROOT / "v1_runtime/hardware.pid"


def proc(pid):
    try:
        s = Path(f"/proc/{pid}/stat").read_text()
        f = s[s.rfind(")") + 2:].split()
        return f[0], int(f[2]), int(f[19])
    except (OSError, ValueError, IndexError):
        return None


def members(pgid):
    result = []
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            state = proc(int(p.name))
            if state and state[1] == pgid and state[0] != "Z":
                result.append(int(p.name))
    return result


def stop_group(pid, stamp):
    if not members(pid):
        return

    state = proc(pid)

    if state is None or state[1:] != (pid, stamp):
        raise RuntimeError(f"Process identity mismatch: {pid}")

    if pid == os.getpgrp():
        raise RuntimeError("Refusing to stop own terminal group")

    os.killpg(pid, signal.SIGINT)


def wait_group(pid, seconds=15):
    deadline = time.monotonic() + seconds

    while time.monotonic() < deadline:
        if not members(pid):
            return
        time.sleep(0.2)

    raise RuntimeError(f"Process group still running: {pid}")


def records():
    if not RUN.exists():
        return []

    result = []

    for line in RUN.read_text().splitlines():
        kind, pid, stamp = line.split()
        result.append((kind, int(pid), int(stamp)))

    return result


def check_stopped():
    import rclpy

    from rclpy.node import Node
    from rclpy.qos import (
        QoSProfile, DurabilityPolicy,
        ReliabilityPolicy, qos_profile_sensor_data
    )
    from rclpy.action.graph import (
        get_action_client_names_and_types_by_node
    )
    from sensor_msgs.msg import JointState
    from action_msgs.msg import GoalStatusArray

    arm = "/arm_controller/follow_joint_trajectory"
    grip = "/gripper_controller/gripper_cmd"

    rclpy.init()
    node = Node("v1_shutdown_check")

    sample = None
    statuses = {}
    names = [
        "joint1", "joint2", "joint3", "joint4",
        "gripper_left_joint"
    ]

    def joints(msg):
        nonlocal sample
        sample = (msg, time.monotonic())

    node.create_subscription(
        JointState, "/joint_states",
        joints, qos_profile_sensor_data
    )

    qos = QoSProfile(
        depth=10,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL
    )

    for action in (arm, grip):
        node.create_subscription(
            GoalStatusArray,
            action + "/_action/status",
            lambda msg, a=action: statuses.update({
                a: [s.status for s in msg.status_list]
            }),
            qos
        )

    deadline = time.monotonic() + 8
    since = None
    reference = None

    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)

            busy = False

            for name, namespace in node.get_node_names_and_namespaces():
                actions = get_action_client_names_and_types_by_node(
                    node, name, namespace
                )
                if any(a in (arm, grip) for a, _ in actions):
                    busy = True

            active = any(
                s in (1, 2, 3)
                for values in statuses.values()
                for s in values
            )

            if busy or active or arm not in statuses or sample is None:
                since = None
                continue

            msg, received = sample

            stamp = (
                msg.header.stamp.sec * 1000000000
                + msg.header.stamp.nanosec
            )

            age = (
                node.get_clock().now().nanoseconds - stamp
            ) / 1e9

            try:
                idx = [msg.name.index(n) for n in names]
                q = [msg.position[i] for i in idx]
                v = [msg.velocity[i] for i in idx]
            except (IndexError, ValueError):
                since = None
                continue

            valid = (
                time.monotonic() - received <= 0.2
                and 0 <= age <= 0.25
                and all(map(math.isfinite, q + v))
                and max(map(abs, v)) <= 0.01
            )

            if not valid:
                since = None
                continue

            if since is None:
                since = time.monotonic()
                reference = q
                continue

            if max(abs(a-b) for a,b in zip(q, reference)) > 0.003:
                since = None
                continue

            if time.monotonic() - since >= 1.0:
                print("STANDSTILL CHECK = PASS")
                return

        raise RuntimeError("Cannot confirm motion has stopped")

    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    print("===== V1 MANAGED SHUTDOWN =====")

    if not RUN.exists() and not HW.exists():
        print("NO MANAGED V1 SESSION")
        return

    for kind, pid, stamp in records():
        if kind == "launcher":
            print("Stopping V1 launcher and tracking...")
            stop_group(pid, stamp)
            wait_group(pid)

    for kind, pid, stamp in records():
        if kind == "vision":
            stop_group(pid, stamp)
            wait_group(pid)

    print("MANAGED VISION SHUTDOWN = PASS")

    if HW.exists():
        pid, stamp = map(int, HW.read_text().split())

        if members(pid):
            state = proc(pid)

            if state is None or state[1:] != (pid, stamp):
                raise RuntimeError("Hardware identity mismatch")

            check_stopped()

            print("WARNING: SUPPORT THE ARM FIRST.")
            print("Motor torque may be released.")

            if input("Type STOP: ").strip() != "STOP":
                raise RuntimeError("Hardware shutdown canceled")

            # Verify again after the operator confirmation.
            check_stopped()

            stop_group(pid, stamp)
            wait_group(pid, 20)

            print("HARDWARE PROCESS SHUTDOWN = PASS")
            print("Physically confirm motor power and torque.")
        else:
            print("Recorded hardware process is not running")
            print("Physically confirm motor power and torque.")

        HW.unlink()

    RUN.unlink(missing_ok=True)

    print("===== V1 MANAGED SHUTDOWN = PASS =====")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("SHUTDOWN BLOCKED:", exc)
        print("Inspect the arm; hardware may remain enabled.")
        sys.exit(1)
