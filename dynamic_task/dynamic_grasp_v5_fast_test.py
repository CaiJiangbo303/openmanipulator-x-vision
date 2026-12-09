import os
import time
import fcntl
import numpy as np
import rclpy

from collections import deque
from dynamic_task.grasp_reference_fast import GraspReferenceV2

from rclpy.action import ActionClient
from rclpy.signals import SignalHandlerOptions

from action_msgs.msg import GoalStatus
from control_msgs.action import GripperCommand
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from builtin_interfaces.msg import Duration

from dynamixel_interfaces.srv import GetDataFromDxl
from moveit_msgs.srv import GetStateValidity

from dynamic_task.grasp_servo_v3 import (
    GraspServo,
    ROOT,
    wait,
    check_start,
    check_path
)

from dynamic_task.controller_v3 import TaskTracker

from peer.gripper_peer import (
    OPEN_RAW,
    CLOSE_RAW,
    CLOSE_JOINT,
    OPEN_TOL,
    GOAL_CURRENT,
    PROFILE_V,
    PROFILE_A,
    joint_from_raw,
    width_mm
)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


class DynamicGrasp(GraspServo):

    def __init__(self):

        super().__init__()
        self.reference = GraspReferenceV2()

        self.history = deque(maxlen=32)
        self.ready_since = None

        self.dxl = self.create_client(
            GetDataFromDxl,
            "/dynamixel_hardware_interface/get_dxl_data"
        )

        self.gripper = ActionClient(
            self,
            GripperCommand,
            "/gripper_controller/gripper_cmd"
        )

    def geometry_cb(self,msg):

        previous = self.geometry_stamp

        super().geometry_cb(msg)

        g = self.geometry

        if (
            g is not None
            and self.geometry_stamp > previous
        ):
            self.history.append((
                self.geometry_stamp,
                g["track_id"],
                np.asarray(
                    g["grasp_xyz_m"],dtype=float
                )
            ))

    def reset_grasp(self):

        self.stage = "PREGRASP"
        self.reference.pitch = None
        self.ready_since = None
        self.history.clear()

    def joint_goal(self,g):

        tcp = self.reference.arm.fk(
            self.q
        )[:3,3]

        error = np.linalg.norm(
            tcp-np.asarray(g["grasp_xyz_m"])
        )

        if self.stage == "GRASP_READY":
            self.stage = "APPROACH"

        if (
            self.stage == "APPROACH"
            and error > .030
        ):
            self.stage = "PREGRASP"
            self.reference.pitch = None

        command = super().joint_goal(g)

        if not self.reference.last_ok:
            self.stage = "PREGRASP"
            self.reference.pitch = None
            self.ready_since = None
            return None

        if self.stage == "GRASP_READY":

            if self.ready_since is None:
                self.ready_since = time.monotonic()

        else:

            self.ready_since = None

            if (
                command is None
                and self.stage == "PREGRASP"
            ):
                self.reference.pitch = None

        return command

    def stable(self):

        if not self.fresh():
            return False

        if self.ready_since is None:
            return False

        if time.monotonic()-self.ready_since < .6:
            return False

        if len(self.history)<4:
            return False

        newest = self.history[-1][0]

        samples = [
            (stamp,ident,p)
            for stamp,ident,p in self.history
            if newest-stamp <= 650000000
        ]

        if len(samples)<4:
            return False

        if samples[-1][0]-samples[0][0]<450000000:
            return False

        if any(
            ident != self.target_id
            for _,ident,_ in samples
        ):
            return False

        points = np.array([
            p for _,_,p in samples
        ])

        if np.max(
            np.linalg.norm(
                points-points[-1],axis=1
            )
        )>.002:
            return False

        stamps = np.array([
            stamp for stamp,_,_ in samples
        ],dtype=np.int64)

        if np.max(np.diff(stamps))>250000000:
            return False

        return True

    def read(self,id,item):

        req = GetDataFromDxl.Request()

        req.id = id
        req.item_name = item
        req.timeout_sec = .2

        result = wait(
            self,
            self.dxl.call_async(req),
            1.
        )

        require(
            result.result,
            f"DYNAMIXEL READ FAILED: {id} {item}"
        )

        return result.item_data

    def preflight(self):

        require(
            self.dxl.wait_for_service(
                timeout_sec=5.
            ),
            "DYNAMIXEL SERVICE UNAVAILABLE"
        )

        require(
            self.gripper.wait_for_server(
                timeout_sec=5.
            ),
            "GRIPPER ACTION UNAVAILABLE"
        )

        for id in range(11,16):

            require(
                self.read(id,"Torque Enable")==1,
                "TORQUE OFF"
            )

            require(
                self.read(
                    id,"Hardware Error Status"
                )==0,
                "MOTOR ERROR"
            )

        require(
            self.read(15,"Operating Mode")==5,
            "GRIPPER MODE MISMATCH"
        )

        require(
            self.read(15,"Drive Mode") & 4 == 0,
            "GRIPPER DRIVE MODE MISMATCH"
        )

        require(
            self.read(15,"Current Limit")>=GOAL_CURRENT,
            "GRIPPER CURRENT LIMIT"
        )

        for item,value in (
            ("Goal Current",GOAL_CURRENT),
            ("Profile Velocity",PROFILE_V),
            ("Profile Acceleration",PROFILE_A)
        ):

            require(
                self.read(15,item)==value,
                "PEER PROFILE MISMATCH: "+item
            )

        print("PEER GRIPPER PREFLIGHT = PASS")

    def same_target(self,a,b,limit=.002):

        if a is None or b is None:
            return False

        if a["track_id"]!=b["track_id"]:
            return False

        if np.linalg.norm(
            np.asarray(a["grasp_xyz_m"])
            -np.asarray(b["grasp_xyz_m"])
        )>limit:
            return False

        if abs(
            a["object_height_m"]
            -b["object_height_m"]
        )>.002:
            return False

        if np.linalg.norm(
            np.asarray(a["support_normal"])
            -np.asarray(b["support_normal"])
        )>.03:
            return False

        if np.linalg.norm(
            np.asarray(a["support_plane"])
            -np.asarray(b["support_plane"])
        )>.003:
            return False

        A = np.asarray(a["object_rotation"])
        B = np.asarray(b["object_rotation"])

        # Accept equivalent axes of a square block,
        # but reject appreciable orientation changes.
        alignment = np.abs(A.T@B)

        return bool(
            np.min(
                np.max(alignment,axis=1)
            )>.998
        )

    def check_fingers(self,q,raw,g):

        joints = dict(zip(
            self.joint_msg.name,
            self.joint_msg.position
        ))

        joints.update(zip(
            ["joint1","joint2","joint3","joint4"],
            q.tolist()
        ))

        allowed = {
            frozenset(("gripper_left_link",
                       "fixed_blue_block")),
            frozenset(("gripper_right_link",
                       "fixed_blue_block"))
        }

        futures = []

        for value in np.linspace(
            raw,CLOSE_RAW,30
        ):

            p = float(joint_from_raw(value))

            joints["gripper_left_joint"] = p
            joints["gripper_right_joint"] = p

            req = GetStateValidity.Request()

            req.robot_state.is_diff = True
            req.robot_state.joint_state.name = list(joints)
            req.robot_state.joint_state.position = list(
                joints.values()
            )

            futures.append(
                self.validity.call_async(req)
            )

        try:

            deadline = time.monotonic()+1.

            while not all(f.done() for f in futures):

                if time.monotonic()>deadline:
                    return False

                rclpy.spin_once(
                    self,timeout_sec=.005
                )

                if self.loss_pending:
                    return False

            for f in futures:

                result = f.result()

                if result.valid:
                    continue

                require(
                    bool(result.contacts)
                    and all(
                        frozenset((
                            c.contact_body_1,
                            c.contact_body_2
                        )) in allowed
                        for c in result.contacts
                    ),
                    "UNEXPECTED FINGER COLLISION"
                )

            return (
                self.stable()
                and self.same_target(
                    g,self.live_target()
                )
                and np.max(
                    np.abs(self.q-q)
                )<=.005
            )

        finally:

            for f in futures:
                if not f.done():
                    f.cancel()

    def auto_close(self,g):

        monitor=getattr(self,"execution_monitor",None)
        if monitor is not None:
            monitor.check()
        if not self.stable():

            self.status(
                "CAPTURE WAIT: RELATIVE TARGET MOTION"
            )

            return False

        q = self.q.copy()

        raw = self.read(
            15,"Present Position"
        )

        require(
            abs(raw-OPEN_RAW)<=OPEN_TOL,
            "GRIPPER NOT OPEN"
        )

        if not self.update_scene(g):
            return False

        if not self.check_fingers(q,raw,g):
            return False

        latest = self.live_target()

        if not self.same_target(g,latest):
            return False

        tcp = self.reference.arm.fk(
            self.q
        )[:3,3]

        require(
            np.linalg.norm(
                tcp-np.asarray(
                    latest["grasp_xyz_m"]
                )
            )<=.003,
            "GRASP ALIGNMENT LOST"
        )

        if not self.stable():
            return False

        track_anchor = self.target_world.copy()

        goal = GripperCommand.Goal()

        goal.command.position = CLOSE_JOINT
        goal.command.max_effort = 0.

        print("STATE: GRASP_READY -> AUTO_CLOSE")

        pending = None
        handle = None
        result = None

        try:

            pending = self.gripper.send_goal_async(goal)

            handle = wait(self,pending,1.)

            require(
                handle.accepted,
                "GRIPPER GOAL REJECTED"
            )

            result = handle.get_result_async()

            deadline = time.monotonic()+45.

            while not result.done():

                rclpy.spin_once(
                    self,timeout_sec=.005
                )
                if monitor is not None:
                    monitor.check(open_gripper=False)

                require(
                    time.monotonic()<deadline,
                    "GRIPPER TIMEOUT"
                )

                require(
                    TaskTracker.fresh(self),
                    "TARGET OR JOINT FEEDBACK LOST"
                )

                require(
                    np.max(
                        np.abs(self.q-q)
                    )<=.01,
                    "ARM MOVED DURING CLOSE"
                )

                require(
                    np.linalg.norm(
                        self.target_world-track_anchor
                    )<=.003,
                    "TARGET MOVED DURING CLOSE"
                )

            response = result.result()

            require(
                response.status
                == GoalStatus.STATUS_SUCCEEDED,
                "GRIPPER ACTION FAILED"
            )

            after = self.read(
                15,"Present Position"
            )

            actual = np.array([
                self.read(id,"Present Position")
                for id in range(11,15)
            ])

            actual = (
                actual-2048
            )*2*np.pi/4096

            require(
                np.max(np.abs(actual-q))<=.01,
                "ARM POSITION CHANGED"
            )

            require(
                self.read(
                    15,"Hardware Error Status"
                )==0,
                "GRIPPER HARDWARE ERROR"
            )

            p = joint_from_raw(after)
            gap = width_mm(after)

            dims = np.asarray(
                g["observed_top_size_mm"]
            )

            require(
                joint_from_raw(raw)-p>=.005,
                "GRIPPER DID NOT CLOSE ENOUGH"
            )

            require(
                p>-.0098,
                "EMPTY GRASP"
            )

            require(
                float(min(dims))-8
                <=gap<=
                float(max(dims))+8,
                "GAP INCONSISTENT WITH OBJECT"
            )

            print("===== GRASP VERIFY =====")
            print("GRIPPER RAW =",after)
            print("GAP MM =",gap)
            print("GRIPPER GAP CHECK = PASS")
            print("PAYLOAD HELD POSITION")
            print("AUTO OPEN = OFF")
            print("AUTO LIFT = OFF")

            return True

        except BaseException:

            try:

                if handle is None and pending is not None:
                    handle = wait(self,pending,2.)

                if handle is not None and handle.accepted:

                    if result is None:
                        result = handle.get_result_async()

                    if not result.done():
                        wait(
                            self,
                            handle.cancel_goal_async(),
                            2.
                        )

                    final = wait(self,result,2.)

                    require(
                        final.status in (
                            GoalStatus.STATUS_CANCELED,
                            GoalStatus.STATUS_SUCCEEDED
                        ),
                        "GRIPPER STOP ABNORMAL"
                    )

            except Exception as e:

                print("GRIPPER STOP NOT VERIFIED:",e)
                print("USE PHYSICAL SAFETY STOP")

            raise


def main():

    execute = os.environ.get(
        "GRASP_EXECUTE","0"
    )=="1"

    assert not execute, "FAST TEST IS DRY RUN ONLY"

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

    node = DynamicGrasp()

    active = None
    result = None
    pending = None
    active_geometry = None

    goals = 0

    def stop():

        nonlocal active,result

        if active is None:
            return

        if not result.done():
            wait(
                node,
                active.cancel_goal_async(),
                1.
            )

        final = wait(node,result,2.)

        require(
            final.status in (
                GoalStatus.STATUS_CANCELED,
                GoalStatus.STATUS_SUCCEEDED
            ),
            "ARM STOP NOT VERIFIED"
        )

        active = None
        result = None

    try:

        print("===== DYNAMIC GRASP V5 =====")
        print("EXECUTE =",execute)
        print("AUTO CLOSE =",execute)
        print("CONTINUOUS TARGET UPDATE = ON")
        print("FROZEN TARGET = OFF")

        check_start(node)

        if execute:

            require(
                node.real_action.wait_for_server(
                    timeout_sec=5.
                ),
                "ARM CONTROLLER UNAVAILABLE"
            )

            require(
                node.validity.wait_for_service(
                    timeout_sec=5.
                ),
                "MOVEIT UNAVAILABLE"
            )

            require(
                node.scene_client.wait_for_service(
                    timeout_sec=5.
                ),
                "PLANNING SCENE UNAVAILABLE"
            )

            node.preflight()

            if input(
                "Clear workspace. Type TRACK: "
            ).strip()!="TRACK":
                return

        next_tick = time.monotonic()

        while rclpy.ok():

            rclpy.spin_once(
                node,timeout_sec=.005
            )

            if active is not None:

                if result.done():

                    final = result.result()

                    active = None
                    result = None

                    require(
                        final.status
                        ==GoalStatus.STATUS_SUCCEEDED
                        and final.result.error_code==0,
                        "ARM TRAJECTORY FAILED"
                    )

                else:

                    latest = node.live_target()

                    if (
                        latest is None
                        or not node.same_target(
                            active_geometry,
                            latest,
                            limit=.004
                        )
                    ):
                        stop()
                        node.ready_since = None

                    continue

            if not node.fresh():

                if node.loss_pending:
                    node.reset_grasp()
                    node.acknowledge_hold()

                node.ready_since = None

                continue

            now = time.monotonic()

            if now<next_tick:
                continue

            next_tick = now+.1

            g = node.live_target()

            if g is None:
                continue

            solve_start = time.monotonic()

            command = node.joint_goal(g)

            elapsed = (time.monotonic()-solve_start)*1000

            if time.monotonic()-getattr(
                node,"last_timing",0.
            ) >= 1.:
                node.last_timing = time.monotonic()
                print("IK LOOP MS =",round(elapsed,2))

            if not node.fresh():
                node.ready_since = None
                continue

            if node.stage=="GRASP_READY":

                if not execute:
                    print("GRASP ALIGNED: DRY RUN")
                    continue

                if node.auto_close(g):
                    break

                continue

            if command is None:
                continue

            q0,q1 = command

            if not execute:

                node.status(
                    "DYNAMIC GRASP IK = PASS"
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
                node.epoch!=epoch
                or not node.same_target(g,latest)
                or np.max(
                    np.abs(node.q-q0)
                )>.003
            ):
                continue

            goal = FollowJointTrajectory.Goal()

            goal.trajectory.joint_names = [
                "joint1","joint2",
                "joint3","joint4"
            ]

            point = JointTrajectoryPoint()

            point.positions = q1.tolist()

            point.time_from_start = Duration(
                sec=0,nanosec=140000000
            )

            goal.trajectory.points = [point]

            pending = node.real_action.send_goal_async(
                goal
            )

            active = wait(node,pending,.15)
            pending = None

            require(
                active.accepted,
                "ARM GOAL REJECTED"
            )

            result = active.get_result_async()
            active_geometry = g

            goals += 1

            if goals%10==0:

                print(
                    "DYNAMIC ARM GOALS =",goals,
                    "STAGE =",node.stage
                )

    except KeyboardInterrupt:
        print("STOP REQUESTED")

    finally:

        try:

            if pending is not None:

                active = wait(node,pending,1.)

                if active.accepted:
                    result = active.get_result_async()
                else:
                    active = None

            stop()

        except Exception as e:

            print("ARM STOP NOT VERIFIED:",e)
            print("USE PHYSICAL SAFETY STOP")

        node.destroy_node()
        rclpy.try_shutdown()
        lock.close()


if __name__=="__main__":
    main()
