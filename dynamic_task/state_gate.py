import time
import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import JointState
from vision_msgs.msg import Detection3DArray
from tf2_ros import Buffer, TransformListener

from integration.v1_xyz_core import quat_to_rot


class DynamicTask(Node):

    def __init__(self):

        super().__init__("dynamic_task_gate")

        self.state = "SEARCH"
        self.target = None
        self.target_id = None

        self.hits = 0
        self.last_stamp = 0
        self.last_target = 0.
        self.last_joint = 0.
        self.last_print = 0.

        self.tf = Buffer()
        self.listener = TransformListener(
            self.tf, self
        )

        self.create_subscription(
            JointState,
            "/joint_states",
            self.joint_cb,
            qos_profile_sensor_data
        )

        self.create_subscription(
            Detection3DArray,
            "/object_localizer/detections_3d_mask",
            self.target_cb,
            qos_profile_sensor_data
        )

        self.create_timer(.1, self.tick)

        print("DYNAMIC TASK GATE READY")
        print("MODE = OBSERVE ONLY")
        print("MOTION AUTHORIZED = NO")

    def fresh(self, stamp, limit):

        ns = stamp.sec*1000000000 + stamp.nanosec

        age = (
            self.get_clock().now().nanoseconds-ns
        )/1e9

        return ns > 0 and -.05 <= age <= limit

    def joint_cb(self, msg):

        if not self.fresh(msg.header.stamp,.15):
            return

        p = dict(zip(msg.name,msg.position))

        names = [
            "joint1","joint2","joint3","joint4"
        ]

        if not all(n in p for n in names):
            return

        q = np.array([p[n] for n in names])

        if np.all(np.isfinite(q)):
            self.last_joint = time.monotonic()

    def target_cb(self,msg):

        if not self.fresh(msg.header.stamp,.35):
            return

        stamp = (
            msg.header.stamp.sec*1000000000
            + msg.header.stamp.nanosec
        )

        if stamp <= self.last_stamp:
            return

        self.last_stamp = stamp

        try:
            tf = self.tf.lookup_transform(
                "world",
                msg.header.frame_id,
                Time.from_msg(msg.header.stamp)
            )

            tr = tf.transform.translation
            qr = tf.transform.rotation

            R = quat_to_rot([
                qr.x,qr.y,qr.z,qr.w
            ])

            t = np.array([tr.x,tr.y,tr.z])

        except Exception:
            self.hits = 0
            return

        candidates = []

        for det in msg.detections:

            if not det.results:
                continue

            r = det.results[0]

            if r.hypothesis.class_id.strip().lower().replace("_", " ") != "blue block":
                continue

            if r.hypothesis.score < .28:
                continue

            p = r.pose.pose.position
            pc = np.array([p.x,p.y,p.z])

            if not np.all(np.isfinite(pc)):
                continue

            if not .12 <= pc[2] <= .48:
                continue

            pw = R @ pc + t

            if not np.all(np.isfinite(pw)):
                continue

            if self.target is not None:

                if det.id != self.target_id:
                    continue

                if np.linalg.norm(
                    pw-self.target
                ) > .08:
                    continue

            candidates.append((det.id,pw))

        if len(candidates) != 1:
            self.hits = 0
            self.last_target = 0.
            return

        ident,pw = candidates[0]

        now = time.monotonic()

        if now-self.last_target > .35:
            self.hits = 0

        self.target_id = ident
        self.target = pw
        self.last_target = now
        self.hits += 1

    def tick(self):

        now = time.monotonic()

        joint_ok = now-self.last_joint <= .15
        target_ok = now-self.last_target <= .35

        if not target_ok:
            self.hits = 0

        if not joint_ok:
            next_state = "HOLD"
            reason = "JOINT_FEEDBACK"

        elif not target_ok or self.hits < 2:

            next_state = (
                "SEARCH"
                if self.target is None
                else "HOLD"
            )

            reason = "WAITING_FRESH_TARGET"

        else:
            next_state = "TRACK_READY"
            reason = "FRESH_TARGET_CONFIRMED"

        if (
            next_state != self.state
            or now-self.last_print >= 1.
        ):

            print(
                next_state,
                "REASON =", reason,
                "HITS =", self.hits,
                "ID =", self.target_id,
                "XYZ MM =",
                None if self.target is None
                else np.round(self.target*1000,2),
                flush=True
            )

            self.last_print = now

        self.state = next_state


def main():

    rclpy.init()
    node = DynamicTask()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

        print("MOTION GOALS SENT = 0")


if __name__ == "__main__":
    main()
