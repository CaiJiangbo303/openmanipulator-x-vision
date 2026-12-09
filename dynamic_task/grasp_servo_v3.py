import os
import json
import time
import copy
import fcntl
import numpy as np
import cv2
import rclpy

from std_msgs.msg import String
from vision_msgs.msg import Detection3DArray
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions

from geometry_msgs.msg import Pose
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.msg import PlanningScene, CollisionObject
from moveit_msgs.srv import ApplyPlanningScene
from action_msgs.msg import GoalStatus

from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from builtin_interfaces.msg import Duration

from dynamic_task.controller_v3 import (
    TaskTracker, check_path, check_start,
    wait, ROOT, v1
)

from dynamic_task.grasp_reference import GraspReference


class GraspServo(TaskTracker):

    def __init__(self):

        super().__init__()

        topic = "/object_localizer/detections_3d_mask"

        for sub in list(self.subscriptions):
            if sub.topic_name in (topic,"/dynamic_grasp/surface_track_test"):
                self.destroy_subscription(sub)

        self.track_sub = self.create_subscription(
            Detection3DArray,
            topic,
            self.detection_cb,
            qos_profile_sensor_data
        )

        self.last_gate_debug = 0.
        self.geometry_count = 0
        self.geometry_reason = "NO MESSAGE"

        print("TRACK SENSOR QOS = ENABLED")

        self.geometry = None
        self.geometry_stamp = 0
        self.reference = GraspReference()

        self.stage = "PREGRASP"

        self.scene_stamp = None
        self.scene_center = None

        self.create_subscription(
            String,
            "/dynamic_grasp/geometry",
            self.geometry_cb,
            qos_profile_sensor_data
        )

        self.scene_client = self.create_client(
            ApplyPlanningScene,
            "/apply_planning_scene"
        )

    def geometry_cb(self,msg):

        try:
            g = json.loads(msg.data)

            self.geometry_count += 1

            self.geometry_reason = (
                "VALID"
                if g.get("valid",False)
                else g.get("reason","INVALID")
            )

            if not g.get("valid",False):
                self.geometry = None
                return

            stamp = int(g["source_stamp_ns"])

            if stamp <= self.geometry_stamp:
                return

            self.geometry = g
            self.geometry_stamp = stamp

        except Exception:
            self.geometry = None

    def fresh(self):

        reasons = []
        now = time.monotonic()

        if self.q is None or self.joint_msg is None:
            reasons.append("NO JOINT FEEDBACK")
        elif (
            now-self.joint_seen >= .15
            or not self.stamp_ok(
                self.stamp(self.joint_msg),.15
            )
        ):
            reasons.append("STALE JOINT FEEDBACK")

        if self.loss_pending:
            reasons.append("TARGET LOSS PENDING")

        if self.target_seen is None:
            reasons.append("NO TRACK TARGET")
        elif (
            now-self.target_seen >= .35
            or not self.stamp_ok(self.target_stamp,.35)
        ):
            reasons.append("STALE TRACK")

        if self.confirmed < 2:
            reasons.append("TRACK NOT CONFIRMED")

        g = self.geometry

        if g is None:
            reasons.append("NO VALID GEOMETRY")
        else:

            if not self.stamp_ok(
                self.geometry_stamp,.35
            ):
                reasons.append("STALE GEOMETRY")

            if g["track_id"] != self.target_id:
                reasons.append("TRACK ID MISMATCH")

            if self.target_stamp < g["track_stamp_ns"]:
                reasons.append("TRACK BEHIND GEOMETRY")

        if now-self.last_gate_debug >= 1.:

            self.last_gate_debug = now

            clock = self.get_clock().now().nanoseconds

            print(
                "GATE =", reasons or ["READY"],
                "GEOMETRY RX =",self.geometry_count,
                "GEOMETRY STATUS =",self.geometry_reason,
                "TRACK ID =",self.target_id,
                "GEOMETRY ID =",None if g is None
                    else g["track_id"],
                "TRACK AGE MS =",round(
                    (clock-self.target_stamp)/1e6,1
                ) if self.target_stamp else None,
                "GEOMETRY AGE MS =",round(
                    (clock-self.geometry_stamp)/1e6,1
                ) if self.geometry_stamp else None,
                flush=True
            )

        return not reasons and super().fresh()

    def live_target(self):

        if not self.fresh():
            return None

        g = copy.deepcopy(self.geometry)

        delta = (
            self.target_world
            - np.asarray(g["track_reference_m"])
        )

        # Do not extrapolate large or uncertain changes.
        if np.linalg.norm(delta) > .008:
            return None

        for key in (
            "object_center_m",
            "pregrasp_xyz_m",
            "grasp_xyz_m"
        ):
            g[key] = (
                np.asarray(g[key])+delta
            ).tolist()

        return g

    def pose(self,center,rotation):

        p = Pose()

        p.position.x = float(center[0])
        p.position.y = float(center[1])
        p.position.z = float(center[2])

        v = cv2.Rodrigues(
            np.asarray(rotation,dtype=float)
        )[0].ravel()

        angle = np.linalg.norm(v)

        if angle < 1e-9:
            q = [0.,0.,0.,1.]
        else:
            q = [
                *(v/angle*np.sin(angle/2)),
                np.cos(angle/2)
            ]

        (
            p.orientation.x,
            p.orientation.y,
            p.orientation.z,
            p.orientation.w
        ) = map(float,q)

        return p

    def box(self,name,size,center,rotation):

        obj = CollisionObject()
        obj.id = name
        obj.header.frame_id = "world"
        obj.operation = CollisionObject.ADD

        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.BOX
        primitive.dimensions = list(map(float,size))

        obj.primitives = [primitive]
        obj.primitive_poses = [
            self.pose(center,rotation)
        ]

        return obj

    def update_scene(self,g):

        center = np.asarray(
            g["object_center_m"]
        )

        if (
            self.scene_stamp == self.geometry_stamp
            and self.scene_center is not None
            and np.linalg.norm(
                center-self.scene_center
            ) < .001
        ):
            return True

        normal = np.asarray(g["support_normal"])
        top = np.asarray(g["top_center_m"])
        height = float(g["object_height_m"])

        support_center = (
            top-normal*(height+.02)
        )

        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True

        scene.world.collision_objects = [
            self.box(
                "fixed_support",
                [.30,.30,.04],
                support_center,
                g["support_rotation"]
            ),
            self.box(
                "fixed_blue_block",
                [.04,.04,height],
                center,
                g["object_rotation"]
            )
        ]

        req = ApplyPlanningScene.Request()
        req.scene = scene

        stamp = self.geometry_stamp

        res = wait(
            self,
            self.scene_client.call_async(req),
            .15
        )

        if not res.success:
            raise RuntimeError(
                "SCENE UPDATE FAILED"
            )

        self.scene_stamp = stamp
        self.scene_center = center.copy()

        return self.fresh()

    def joint_goal(self,g):

        result = self.reference.solve(g,self.q)

        if result is None:

            self.status(
                "HOLD: GRASP IK UNREACHABLE"
            )
            return None

        tcp = self.reference.arm.fk(
            self.q
        )[:3,3]

        pre_error = np.linalg.norm(
            tcp-np.asarray(g["pregrasp_xyz_m"])
        )

        grasp_error = np.linalg.norm(
            tcp-np.asarray(g["grasp_xyz_m"])
        )

        if self.stage == "PREGRASP":

            if (
                pre_error < .003
                and np.max(np.abs(
                    self.q-result["pregrasp_q"]
                )) < .02
            ):
                self.stage = "APPROACH"
                print("STATE: PREGRASP -> APPROACH")

        if self.stage == "APPROACH":

            if (
                grasp_error < .003
                and np.max(np.abs(
                    self.q-result["grasp_q"]
                )) < .02
            ):
                self.stage = "GRASP_READY"

        self.status(
            f"{self.stage} "
            f"PRE ERROR={pre_error*1000:.1f}mm "
            f"GRASP ERROR={grasp_error*1000:.1f}mm "
            f"AGE={self.get_clock().now().nanoseconds/1e6-self.geometry_stamp/1e6:.0f}ms"
        )

        if self.stage == "GRASP_READY":
            return None

        desired = result[
            "pregrasp_q"
            if self.stage == "PREGRASP"
            else "grasp_q"
        ]

        q0 = self.q.copy()

        delta = desired-q0

        # Keep original fast step for pregrasp;
        # use finer steps near the object.
        limit = (
            .100
            if self.stage == "PREGRASP"
            else .025
        )

        q1 = q0+delta*min(
            1.,
            limit/max(
                np.max(np.abs(delta)),1e-9
            )
        )

        # Preserve the physical fingertip workspace.
        lower = self.reference.lower
        upper = self.reference.upper

        for u in np.linspace(0.,1.,7):

            q = q0+u*(q1-q0)

            p = self.reference.physical.fk(q)[:3,3]

            if (
                np.any(p<lower)
                or np.any(p>upper)
            ):
                self.status(
                    "HOLD: WORKSPACE"
                )
                return None

        return q0,q1


def main():

    execute = os.environ.get(
        "GRASP_EXECUTE"
    ) == "1"

    lock = open(
        ROOT/"peer/.auto_task.lock","a"
    )

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX|fcntl.LOCK_NB
    )

    rclpy.init(
        signal_handler_options=
            SignalHandlerOptions.NO
    )

    node = GraspServo()

    active = None
    future = None
    pending = None
    count = 0

    def stop():

        nonlocal active,future

        if active is None:
            return

        if not future.done():
            wait(
                node,
                active.cancel_goal_async(),
                1.
            )

        result = wait(node,future,2.)

        if result.status not in (
            GoalStatus.STATUS_CANCELED,
            GoalStatus.STATUS_SUCCEEDED
        ):
            raise RuntimeError(
                "STOP RESULT ABNORMAL"
            )

        active = None
        future = None

        print("ACTIVE GOAL STOPPED")

    try:

        print("DYNAMIC GRASP SERVO")
        print("EXECUTE =",execute)
        print("AUTO CLOSE = OFF")

        check_start(node)

        if execute:

            assert node.real_action.wait_for_server(
                timeout_sec=5.
            )

            assert node.validity.wait_for_service(
                timeout_sec=5.
            )

            assert node.scene_client.wait_for_service(
                timeout_sec=5.
            )

            if input(
                "Clear workspace and supported base. "
                "Type TRACK: "
            ).strip() != "TRACK":
                return

        next_tick = time.monotonic()

        while rclpy.ok():

            rclpy.spin_once(
                node,timeout_sec=.005
            )

            if active is not None:

                if not node.fresh():
                    stop()
                    node.stage = "PREGRASP"
                    node.reference.pitch = None
                    continue

                if not future.done():
                    continue

                res = future.result()

                active = None
                future = None

                if (
                    res.status != GoalStatus.STATUS_SUCCEEDED
                    or res.result.error_code != 0
                ):
                    raise RuntimeError(
                        "MOTION EXECUTION FAILED"
                    )

            if not node.fresh():

                if node.loss_pending:
                    node.acknowledge_hold()
                node.stage = "PREGRASP"
                node.reference.pitch = None

                node.status(
                    "HOLD: WAITING LIVE GEOMETRY"
                )

                continue

            now = time.monotonic()

            if now < next_tick:
                continue

            next_tick = now+.1

            g = node.live_target()

            if g is None:
                node.status(
                    "HOLD: TARGET CHANGE TOO LARGE"
                )
                continue

            command = node.joint_goal(g)

            if node.stage == "GRASP_READY":

                print("GRASP_READY")
                print("ARM GOALS SENT =",count)
                print("GRIPPER COMMANDS = 0")
                break

            if command is None:
                continue

            q0,q1 = command

            if not execute:

                node.status(
                    "LIVE IK VALID; MOTION DISABLED"
                )
                continue

            if not node.update_scene(g):
                continue

            epoch = node.epoch

            if not check_path(
                node,q0,q1,None,
                time.monotonic()+.08
            ):
                continue

            latest = node.live_target()

            if (
                latest is None
                or node.epoch != epoch
            ):
                continue

            if np.linalg.norm(
                np.asarray(latest["grasp_xyz_m"])
                -np.asarray(g["grasp_xyz_m"])
            ) > .002:
                continue

            if np.max(
                np.abs(node.q-q0)
            ) > .003:
                continue

            goal = FollowJointTrajectory.Goal()

            goal.trajectory.joint_names = [
                "joint1","joint2",
                "joint3","joint4"
            ]

            p = JointTrajectoryPoint()
            p.positions = q1.tolist()

            p.time_from_start = Duration(
                sec=0,nanosec=140000000
            )

            goal.trajectory.points = [p]

            pending = node.real_action.send_goal_async(
                goal
            )

            active = wait(node,pending,.15)
            pending = None

            if not active.accepted:
                active = None
                raise RuntimeError("GOAL REJECTED")

            future = active.get_result_async()

            count += 1

            if count%10 == 0:
                print("REAL GOALS SENT =",count)

    except KeyboardInterrupt:
        print("STOP REQUESTED")

    finally:

        try:
            if pending is not None:
                active = wait(node,pending,1.)

                if active.accepted:
                    future = active.get_result_async()
                else:
                    active = None

            stop()

        except Exception as e:

            print("STOP NOT VERIFIED:",e)
            print("USE PHYSICAL SAFETY STOP")

        node.destroy_node()
        rclpy.try_shutdown()
        lock.close()


if __name__ == "__main__":
    main()
