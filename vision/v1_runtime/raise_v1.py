import math
import time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

NAMES = ["joint1", "joint2", "joint3", "joint4"]

TARGET = [-0.16567, 0.48353, -0.15680, 0.03682]

LOW = [-math.pi, -1.5, -1.5, -1.7]
HIGH = [math.pi, 1.5, 1.4, 1.97]

MARGIN = 0.04
TOLERANCE = 0.02


def main():
    rclpy.init()
    node = Node("v1_raise_check")

    sample = None

    def callback(msg):
        nonlocal sample
        sample = (msg, time.monotonic())

    sub = node.create_subscription(
        JointState, "/joint_states", callback, 10
    )

    try:
        deadline = time.monotonic() + 5
        settled_since = None

        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)

            if sample is None:
                continue

            msg, receipt = sample

            if time.monotonic() - receipt > 0.2:
                settled_since = None
                continue

            stamp = (
                msg.header.stamp.sec * 1000000000
                + msg.header.stamp.nanosec
            )

            age = (
                node.get_clock().now().nanoseconds - stamp
            ) / 1e9

            if not 0 <= age <= 0.25:
                settled_since = None
                continue

            try:
                indices = [msg.name.index(n) for n in NAMES]
                q = [msg.position[i] for i in indices]
                v = [msg.velocity[i] for i in indices]

                grip = msg.position[
                    msg.name.index("gripper_left_joint")
                ]
            except (ValueError, IndexError):
                continue

            if not all(map(math.isfinite, q + v + [grip])):
                raise RuntimeError("Invalid joint feedback")

            print("CURRENT:", [round(x, 5) for x in q])
            print("TARGET :", TARGET)

            if any(
                not lo + MARGIN <= x <= hi - MARGIN
                for x, lo, hi in zip(q, LOW, HIGH)
            ):
                raise RuntimeError("Joint margin violated")

            if not -0.010 <= grip <= 0.019:
                raise RuntimeError(
                    "Gripper feedback outside model limits"
                )

            error = max(
                abs(a - b) for a, b in zip(q, TARGET)
            )

            if error <= TOLERANCE and max(map(abs, v)) <= 0.01:
                if settled_since is None:
                    settled_since = time.monotonic()

                if time.monotonic() - settled_since >= 0.5:
                    print("RAISED POSE = PASS")
                    return
            else:
                settled_since = None

        raise RuntimeError(
            "Raised pose not confirmed. Final blocked."
        )

    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
