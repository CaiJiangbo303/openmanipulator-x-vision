import ast
import os
import copy
import json
import math
import time
import fcntl
import numpy as np
import yaml
import rclpy

from rclpy.signals import SignalHandlerOptions
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTolerance, JointTrajectoryControllerState
from dynamixel_interfaces.msg import DynamixelState
from rclpy.qos import qos_profile_sensor_data
from peer.gripper_peer import OPEN_RAW, OPEN_TOL, HOLD_TOL, joint_from_raw
from trajectory_msgs.msg import JointTrajectoryPoint

from moveit_msgs.msg import PlanningSceneComponents
from moveit_msgs.srv import (
    GetPlanningScene,
    GetStateValidity
)

from dynamic_task import peer_planner_core as core

from dynamic_task.dynamic_grasp_v5_fast_test import (
    DynamicGrasp, ROOT, check_start, wait
)


def require(ok,message):
    if not ok:
        raise RuntimeError(message)


def load_retime():

    source = ROOT/"peer/auto_fixed_grasp.py"

    tree = ast.parse(source.read_text())

    functions = [
        item for item in tree.body
        if isinstance(item,ast.FunctionDef)
        and item.name=="retime"
    ]

    require(
        len(functions)==1,
        "PEER RETIME NOT FOUND"
    )

    exec(
        compile(
            ast.Module(
                body=functions,
                type_ignores=[]
            ),
            str(source),
            "exec"
        ),
        globals()
    )


class ExecutionMonitor:
    """Passive checks from Peer FINAL; never writes motor registers."""
    def __init__(self, node, raw):
        self.node = node
        require(abs(raw-OPEN_RAW)<=OPEN_TOL, "GRIPPER NOT OPEN")
        self.expected = joint_from_raw(raw)
        self.gripper_tol = abs(joint_from_raw(raw+HOLD_TOL)-self.expected)
        self.cache = {}
        for key, typ, topic in (
            ("arm", JointTrajectoryControllerState, "/arm_controller/controller_state"),
            ("dxl", DynamixelState, "/dynamixel_hardware_interface/dxl_state"),
        ):
            node.create_subscription(typ, topic,
                lambda msg,k=key: self.cache.update({k:(time.monotonic(),msg)}),
                qos_profile_sensor_data)

    def latest(self,key):
        require(key in self.cache, "MISSING TELEMETRY: "+key)
        received,msg = self.cache[key]
        require(time.monotonic()-received<=.35 and
                self.node.stamp_ok(self.node.stamp(msg),.35),
                "STALE TELEMETRY: "+key)
        return msg

    def check(self,open_gripper=True):
        dxl = self.latest("dxl")
        require(dxl.comm_state==0,"DYNAMIXEL COMMUNICATION ERROR")
        ids = list(dxl.id)
        require(set(range(11,16)).issubset(ids),"MOTOR STATUS MISSING")
        for motor in range(11,16):
            i=ids.index(motor)
            require(bool(dxl.torque_state[i]) and dxl.dxl_hw_state[i]==0,
                    "MOTOR FAULT OR TORQUE OFF: "+str(motor))
        arm=self.latest("arm")
        require(set(arm.joint_names)==set(core.ARM),"ARM TELEMETRY JOINT MISMATCH")
        desired=np.asarray(arm.desired.positions,dtype=float)
        actual=np.asarray(arm.actual.positions,dtype=float)
        require(desired.shape==(4,) and actual.shape==(4,) and
                np.all(np.isfinite(desired)) and np.all(np.isfinite(actual)),
                "INVALID ARM TELEMETRY")
        require(np.max(np.abs(desired-actual))<=.035,"ARM TRACKING ERROR")
        msg=self.node.joint_msg
        require(msg is not None and time.monotonic()-self.node.joint_seen<.15 and
                self.node.stamp_ok(self.node.stamp(msg),.15),"JOINT FEEDBACK STALE")
        if open_gripper:
            p=dict(zip(msg.name,msg.position)).get("gripper_left_joint")
            require(p is not None and np.isfinite(p) and
                    abs(p-self.expected)<=self.gripper_tol,
                    "OPEN GRIPPER POSITION CHANGED")

    def ready(self):
        deadline=time.monotonic()+3.
        while len(self.cache)<2 and time.monotonic()<deadline:
            rclpy.spin_once(self.node,timeout_sec=.02)
        self.check()
        print("PEER PASSIVE TELEMETRY = READY")


def wait_for_settled(node,timeout=2.):
    """Post-action measured-position check; not a certified safety stop."""
    deadline=time.monotonic()+timeout
    samples=[]
    last_stamp=0
    while time.monotonic()<deadline:
        rclpy.spin_once(node,timeout_sec=.01)
        msg=node.joint_msg
        if msg is None or node.q is None:
            continue
        stamp=node.stamp(msg)
        if stamp<=last_stamp or not node.stamp_ok(stamp,.15):
            continue
        last_stamp=stamp
        samples.append((stamp,node.q.copy()))
        samples=[(s,q) for s,q in samples if stamp-s<=350000000]
        if (len(samples)>=3 and samples[-1][0]-samples[0][0]>=200000000
                and np.max(np.ptp(np.array([q for _,q in samples]),axis=0))<=.003):
            return True
    return False


def acquire_target(node,timeout=10.,allow_reacquire=True):

    deadline = time.monotonic()+timeout

    while time.monotonic()<deadline:

        rclpy.spin_once(node,timeout_sec=.01)

        if node.loss_pending:
            require(allow_reacquire,"TARGET LOST: NEW PLAN REQUIRED")
            node.acknowledge_hold()

        if node.fresh():
            return copy.deepcopy(node.geometry)

    raise RuntimeError("NO FRESH TARGET")


def prepare_transit(candidate,profile):

    traj = candidate["transit"]["joint_trajectory"]

    points = traj["points"]
    names = traj["joint_names"]

    order = [names.index(n) for n in core.ARM]

    q = np.array([
        p["positions"] for p in points
    ])[:,order]

    t = np.array([
        p["time_from_start"]["sec"]
        +p["time_from_start"]["nanosec"]/1e9
        for p in points
    ])

    native = None

    if all(
        len(p.get("velocities",[]))==4
        for p in points
    ):
        native = np.array([
            p["velocities"] for p in points
        ])[:,order]

    vmax = float(profile["transit"])
    amax = float(profile["acceleration"])

    require(0<vmax<=.48,"INVALID SPEED")
    require(0<amax<=.8,"INVALID ACCELERATION")

    return retime(q,t,vmax,amax,native)


def main():

    require(ROOT.name=="openmanipulator-x-dynamic-grasp-v1" and
            os.environ.get("ROS_DOMAIN_ID")=="201", "WRONG PROJECT OR DOMAIN")
    require(
        os.environ.get("GRASP_EXECUTE","0")=="0",
        "USE DEDICATED TRANSIT AUTHORIZATION"
    )

    execute = (
        os.environ.get(
            "PEER_TRANSIT_EXECUTE","0"
        )=="1"
    )

    load_retime()

    profile = yaml.safe_load(
        (ROOT/"peer/config/motion_profile.yaml").read_text()
    )

    candidate = json.loads(
        (ROOT/"plans/dynamic_peer_candidate.json").read_text()
    )

    require(
        candidate["execution_authorized"] is False
        and candidate["dense_collision_check"],
        "INVALID CANDIDATE"
    )

    lock = open(ROOT/"peer/.auto_task.lock","a")

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX|fcntl.LOCK_NB
    )

    rclpy.init(
        signal_handler_options=SignalHandlerOptions.NO
    )

    node = DynamicGrasp()

    active = None
    pending = None
    result = None

    clients = {}

    def call(service,name,request):

        if name not in clients:
            clients[name] = node.create_client(
                service,name
            )

        client = clients[name]

        require(
            client.wait_for_service(timeout_sec=3.),
            name+" UNAVAILABLE"
        )

        return wait(
            node,
            client.call_async(request),
            3.
        )

    def validate(state,q):

        require(
            np.all(np.isfinite(q)),
            "INVALID JOINT VALUES"
        )

        require(
            np.all(q>core.LIMITS[:,0])
            and np.all(q<core.LIMITS[:,1]),
            "JOINT LIMIT"
        )

        req = GetStateValidity.Request()
        req.robot_state = core.with_arm(state,q)
        req.robot_state.joint_state.velocity = []
        req.robot_state.joint_state.effort = []

        res = call(
            GetStateValidity,
            "/check_state_validity",
            req
        )

        if not res.valid:

            for c in res.contacts:

                print(
                    "COLLISION:",
                    c.contact_body_1,
                    c.contact_body_2,
                    c.depth*1000
                )

            raise RuntimeError("INVALID TRANSIT PATH")

    def stop_motion():

        nonlocal active,result

        if active is None:
            return

        if not result.done():
            wait(node,active.cancel_goal_async(),1.)

        final = wait(node,result,3.)

        require(
            final.status in (
                GoalStatus.STATUS_CANCELED,
                GoalStatus.STATUS_SUCCEEDED
            ),
            "ARM STOP NOT VERIFIED"
        )

        active = None
        result = None
        require(wait_for_settled(node),"ARM STOP FEEDBACK NOT VERIFIED")

        print("ARM ACTION TERMINATED; JOINT FEEDBACK SETTLED")

    try:

        print("===== PEER REAL TRANSIT =====")
        print("EXECUTE =",execute)
        print("AUTO CLOSE = OFF")

        check_start(node)

        monitor = None
        if execute:

            require(
                node.real_action.wait_for_server(
                    timeout_sec=5.
                ),
                "ARM ACTION UNAVAILABLE"
            )

            node.preflight()

            print(
                "Verify physical workspace, support model,"
                " calibration and emergency stop."
            )

            require(
                input(
                    "Type TRANSIT to authorize: "
                ).strip()=="TRANSIT",
                "NOT AUTHORIZED"
            )

        if execute:
            require(node.stamp_ok(int(candidate["source_stamp_ns"]),60.),
                    "OLD CANDIDATE: GENERATE A NEW PLAN")
            monitor = ExecutionMonitor(node,node.read(15,"Present Position"))
            monitor.ready()

        g = acquire_target(node)
        epoch = node.epoch

        require(
            node.same_target(
                g,candidate["geometry"],limit=.008
            ),
            "TARGET CHANGED: REPLAN REQUIRED"
        )

        q0 = node.q.copy()

        require(
            np.max(
                np.abs(
                    q0-np.asarray(candidate["start_q"])
                )
            )<.003,
            "START Q CHANGED"
        )

        require(
            node.update_scene(g),
            "SCENE UPDATE FAILED"
        )

        req = GetPlanningScene.Request()

        req.components.components = (
            PlanningSceneComponents.ROBOT_STATE
        )

        state = call(
            GetPlanningScene,
            "/get_planning_scene",
            req
        ).scene.robot_state

        require(
            np.max(
                np.abs(core.arm_values(state)-q0)
            )<.003,
            "SCENE STATE MISMATCH"
        )

        samples = prepare_transit(
            candidate,profile
        )

        print("TRAJECTORY POINTS =",len(samples))
        print("TRANSIT SEC =",samples[-1][0])

        for i,(stamp,pos,vel) in enumerate(samples):

            require(node.epoch==epoch and not node.loss_pending,
                    "TARGET LOST DURING VALIDATION")
            if monitor is not None:
                monitor.check()
            validate(state,pos)

            if i:

                ts,p0,v0 = samples[i-1]

                mid = (
                    .5*(p0+pos)
                    +(stamp-ts)*(v0-vel)/8
                )

                validate(state,mid)

            if i%250==0:
                print("PATH CHECKED =",i)

        print("RETIMED TRANSIT PATH = PASS")

        latest = acquire_target(node,2.,allow_reacquire=False)
        require(node.epoch==epoch,"TARGET EPOCH CHANGED")

        require(
            node.same_target(g,latest,limit=.004),
            "TARGET CHANGED DURING VALIDATION"
        )

        require(
            np.max(
                np.abs(
                    node.q-samples[0][1]
                )
            )<.003,
            "ARM START DRIFT"
        )

        if not execute:

            print("REAL TRANSIT PREFLIGHT = PASS")
            print("MOTION REQUESTS = 0")
            return

        goal = FollowJointTrajectory.Goal()

        goal.trajectory.joint_names = core.ARM

        for stamp,pos,vel in samples:

            p = JointTrajectoryPoint()

            p.positions = pos.tolist()
            p.velocities = vel.tolist()

            ns = round((stamp+.5)*1e9)

            p.time_from_start.sec = ns//1000000000
            p.time_from_start.nanosec = ns%1000000000

            goal.trajectory.points.append(p)

        for name in core.ARM:

            tol = JointTolerance()
            tol.name = name
            tol.position = .035
            goal.path_tolerance.append(tol)

            tol = JointTolerance()
            tol.name = name
            tol.position = .015
            goal.goal_tolerance.append(tol)

        goal.goal_time_tolerance.sec = 5

        require(node.fresh() and node.epoch==epoch and
                node.same_target(g,node.geometry,limit=.004),"TARGET STALE OR CHANGED")
        require(node.stamp_ok(int(candidate["source_stamp_ns"]),60.),
                "OLD CANDIDATE: GENERATE A NEW PLAN")
        monitor.check()

        pending = node.real_action.send_goal_async(goal)

        handle = wait(node,pending,1.)
        pending = None

        require(handle.accepted,"ARM GOAL REJECTED")
        active = handle

        result = active.get_result_async()

        print("TRANSIT EXECUTION STARTED")

        deadline = (
            time.monotonic()+samples[-1][0]+7.
        )

        while not result.done():

            rclpy.spin_once(node,timeout_sec=.005)
            monitor.check()

            if (
                not node.fresh()
                or node.epoch!=epoch
                or not node.same_target(
                    g,node.geometry,limit=.004
                )
                or time.monotonic()>deadline
            ):

                print("TRANSIT INVALIDATED: STOP")

                stop_motion()

                raise RuntimeError("REPLAN REQUIRED")

        final = result.result()

        active = None
        result = None

        require(
            final.status==GoalStatus.STATUS_SUCCEEDED
            and final.result.error_code==0,
            "TRANSIT FAILED"
        )

        require(wait_for_settled(node),"TRANSIT NOT SETTLED")
        monitor.check()
        latest = acquire_target(node,2.,allow_reacquire=False)
        require(node.epoch==epoch and node.same_target(g,latest,limit=.004),
                "TARGET CHANGED AT TRANSIT END")

        require(
            np.max(
                np.abs(node.q-samples[-1][1])
            )<=.015,
            "TRANSIT END ERROR"
        )

        print("REAL TRANSIT = PASS")
        print("AUTO CLOSE = OFF")
        print("READY FOR LOCAL TRACKING")

    except KeyboardInterrupt:

        print("STOP REQUESTED")
        raise

    finally:

        try:

            if pending is not None:

                active = wait(node,pending,1.)

                if active.accepted:
                    result = active.get_result_async()
                else:
                    active = None

            stop_motion()

        except Exception as e:

            print("ARM STOP NOT VERIFIED:",e)
            print("USE PHYSICAL SAFETY STOP")
            raise

        finally:
            node.destroy_node()
            rclpy.try_shutdown()
            lock.close()


if __name__=="__main__":
    main()
