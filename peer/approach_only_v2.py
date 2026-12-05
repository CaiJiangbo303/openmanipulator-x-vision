#!/usr/bin/env python3

import os
import sys
import json
import time
import math
import copy
import signal
import shutil
import fcntl
import argparse
import subprocess
from pathlib import Path

import numpy as np
import yaml
from gripper_peer import *

ROOT = Path(__file__).resolve().parent
ARM = ["joint1", "joint2", "joint3", "joint4"]

PROFILE = yaml.safe_load(
    (ROOT/"config/motion_profile.yaml").read_text()
)

HOME = np.array(yaml.safe_load(
    (ROOT/"config/home_pose.yaml").read_text()
)["home_pose"]["joint_positions"])

LIMITS = np.array([
    [-math.pi, math.pi],
    [-1.5, 1.5],
    [-1.5, 1.4],
    [-1.7, 1.97]
])

def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def replace(code, old, new):
    require(code.count(old) == 1,
            "SOURCE MISMATCH: "+old[:100])
    return code.replace(old, new, 1)


def load(name):
    return json.loads((ROOT/name).read_text())


def save_copy(source, destination, transform):
    code = transform((ROOT/source).read_text())
    compile(code, destination, "exec")
    (ROOT/destination).write_text(code)


def install():
    for name in ("scripts/planning/auto_grasp_plan.py", "scripts/planning/auto_return_plan.py"):
        compile((ROOT/name).read_text(), name, "exec")
    print("PEER PLANNER INSTALL CHECK = PASS")


def run(name, extra=None):

    env = os.environ.copy()
    env.update(extra or {})

    print("\n===== RUN", name, "=====", flush=True)

    subprocess.run(
        [sys.executable, "-u", str(ROOT/name)],
        cwd=ROOT,
        env=env,
        check=True
    )


def archive():

    folder = ROOT/"runs"/str(time.time_ns())
    folder.mkdir(parents=True)

    for name in (
        "targets/target.json",
        "targets/grasp_target.json",
        "targets/rgbd_snapshot.npz",
        "targets/target_overlay.png",
        "plans/auto_grasp_plan.json",
        "plans/auto_return_plan.json"
    ):

        src = ROOT/name

        if src.exists():
            dst = folder/name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))

    print("PREVIOUS RESULTS ARCHIVED =", folder)


def capture():

    names = subprocess.check_output(
        ["ros2", "node", "list"],
        text=True, timeout=10
    )

    require(
        not any(n.startswith("/camera/")
                for n in names.splitlines()),
        "STOP EXISTING CAMERA FIRST"
    )

    cmd = [
        "ros2", "launch", "realsense2_camera",
        "rs_launch.py",
        "enable_color:=true",
        "enable_depth:=true",
        "enable_sync:=true",
        "align_depth.enable:=true",
        "rgb_camera.color_profile:=640x480x15",
        "depth_module.depth_profile:=640x480x15",
        "enable_infra1:=false",
        "enable_infra2:=false",
        "pointcloud.enable:=false"
    ]

    with open(ROOT/"logs/auto_camera.log", "w") as log:

        process = subprocess.Popen(
            cmd, stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True
        )

        try:
            time.sleep(5)

            require(
                process.poll() is None,
                "CAMERA START FAILED"
            )

            run("scripts/perception/locate_once.py")

        finally:

            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)

                try:
                    process.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=8)

    print("CAMERA STOPPED")
    print("TARGET FROZEN")


def retime(q, t, vmax, amax, native=None):

    require(len(q) >= 2, "EMPTY TRAJECTORY")
    require(np.all(np.isfinite(q)), "INVALID POSITION")
    require(np.all(np.isfinite(t)), "INVALID TIME")
    require(np.all(np.diff(t)>0), "INVALID TIMESTAMPS")

    keep = np.r_[
        True,
        np.max(np.abs(np.diff(q,axis=0)),axis=1)>1e-10
    ]

    q, t = q[keep], t[keep]

    if native is not None:
        native = native[keep]

    require(len(q)>=2, "NO TRAJECTORY MOVEMENT")

    h = np.diff(t)
    slopes = np.diff(q,axis=0)/h[:,None]

    v = np.zeros_like(q)

    for i in range(1,len(q)-1):

        good = slopes[i-1]*slopes[i]>0

        w1 = 2*h[i]+h[i-1]
        w2 = h[i]+2*h[i-1]

        v[i,good] = (w1+w2)/(
            w1/slopes[i-1,good]
            +w2/slopes[i,good]
        )

    if native is not None and np.all(np.isfinite(native)):
        v[1:-1] = native[1:-1]

    a = 2*(q[:-1]-q[1:])+h[:,None]*(v[:-1]+v[1:])
    b = 3*(q[1:]-q[:-1])-h[:,None]*(2*v[:-1]+v[1:])
    c = h[:,None]*v[:-1]

    vp = 0.
    ap = 0.

    for i in range(len(h)):
        for j in range(4):

            aa,bb,cc = a[i,j],b[i,j],c[i,j]

            u = [0.,1.]

            if abs(aa)>1e-15:
                x = -bb/(3*aa)
                if 0<x<1:
                    u.append(x)

            vp = max(vp,max(
                abs(3*aa*x*x+2*bb*x+cc)/h[i]
                for x in u
            ))

            ap = max(
                ap,
                abs(2*bb)/h[i]**2,
                abs(6*aa+2*bb)/h[i]**2
            )

    scale = max(
        vp/vmax,
        math.sqrt(ap/amax),
        0.001
    )*1.03

    durations = h*scale
    knots = np.r_[0.,np.cumsum(durations)]

    samples = [(0.,q[0],np.zeros(4))]

    for i,dt in enumerate(durations):

        n = max(
            1,
            math.ceil(dt/.05),
            math.ceil(dt*vmax/.0025)
        )

        require(
            len(samples)+n<30000,
            "EXCESSIVE TRAJECTORY SIZE"
        )

        for k in range(1,n+1):

            u = k/n

            pos = ((a[i]*u+b[i])*u+c[i])*u+q[i]
            vel = ((3*a[i]*u+2*b[i])*u+c[i])/dt

            samples.append(
                (knots[i]+dt*u,pos,vel)
            )

    print(
        "RETIME: duration =",round(knots[-1],2),
        "speed =",round(vp/scale,4),
        "acc =",round(ap/scale**2,4)
    )

    return samples


def task(args):

    import rclpy

    from rclpy.node import Node
    from rclpy.action import ActionClient
    from action_msgs.msg import GoalStatus

    from control_msgs.action import FollowJointTrajectory
    from control_msgs.msg import JointTolerance
    from trajectory_msgs.msg import JointTrajectoryPoint

    from dynamixel_interfaces.srv import (
        GetDataFromDxl, SetDataToDxl
    )

    from controller_manager_msgs.srv import ListControllers

    from moveit_msgs.msg import (
        PlanningSceneComponents,
        PlanningScene,
        CollisionObject,
        AttachedCollisionObject
    )

    from moveit_msgs.srv import (
        GetPlanningScene,
        ApplyPlanningScene,
        GetStateValidity,
        GetPositionFK,
        GetCartesianPath
    )

    from rosidl_runtime_py.convert import message_to_ordereddict

    for key in ("transit","approach","return"):
        require(
            0<float(PROFILE[key])<=.48,
            "INVALID SPEED PROFILE"
        )

    require(
        0<float(PROFILE["acceleration"])<=.8,
        "INVALID ACCELERATION"
    )


    rclpy.init()
    node = Node("fixed_grasp_auto_task")

    clients = {}
    handle = None

    def wait(future, timeout=5):

        rclpy.spin_until_future_complete(
            node,future,timeout_sec=timeout
        )

        require(future.done(),"ROS TIMEOUT")

        result = future.result()

        require(result is not None,"EMPTY RESPONSE")

        return result

    def call(srv,name,req,timeout=5):

        if name not in clients:
            clients[name] = node.create_client(srv,name)

        c = clients[name]

        require(
            c.wait_for_service(timeout_sec=3),
            "SERVICE MISSING: "+name
        )

        return wait(c.call_async(req),timeout)

    def read(id,item):

        req = GetDataFromDxl.Request()
        req.id = id
        req.item_name = item
        req.timeout_sec = .2

        result = call(
            GetDataFromDxl,
            "/dynamixel_hardware_interface/get_dxl_data",
            req,1
        )

        require(result.result,f"BUS FAIL {id} {item}")

        return result.item_data

    def write_profile(item,value):

        req = SetDataToDxl.Request()

        req.id = 15
        req.item_name = item
        req.item_data = int(value)

        result = call(
            SetDataToDxl,
            "/dynamixel_hardware_interface/set_dxl_data",
            req
        )

        require(result.result,"PROFILE WRITE FAILED")

        deadline = time.monotonic()+3

        while time.monotonic()<deadline:

            if read(15,item)==value:
                print(item,"=",value,"VERIFIED")
                return

            time.sleep(.1)

        raise RuntimeError("PROFILE READBACK FAILED")

    def hardware(full=True,grip=None,allow_gripper_off=False):

        raw = []

        for id in range(11,16):

            if full:
                torque = read(id,"Torque Enable")

                require(
                    torque == 1 or (
                        id == 15
                        and allow_gripper_off
                        and torque == 0
                    ),
                    f"TORQUE OFF: ID={id}"
                )

                require(read(id,"Hardware Error Status")==0,
                        "MOTOR ERROR")

            raw.append(read(id,"Present Position"))

        if full:


            require(0 <= read(15,"Bus Watchdog") <= 127,
                    "WATCHDOG ERROR")

        if grip is not None:
            require(abs(raw[4]-grip)<= (OPEN_TOL if grip==OPEN_RAW else HOLD_TOL),
                    "GRIPPER POSITION CHANGED")

        q = (np.array(raw[:4])-2048)*2*np.pi/4096

        return q,raw[4]

    def controllers():

        result = call(
            ListControllers,
            "/controller_manager/list_controllers",
            ListControllers.Request()
        )

        return {c.name:c.state for c in result.controller}

    def scene():

        req = GetPlanningScene.Request()

        req.components.components = (
            PlanningSceneComponents.ROBOT_STATE |
            PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS |
            PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        )

        return call(
            GetPlanningScene,
            "/get_planning_scene",req
        ).scene

    def apply(diff):

        req = ApplyPlanningScene.Request()
        req.scene = diff

        require(call(
            ApplyPlanningScene,
            "/apply_planning_scene",req
        ).success,"SCENE UPDATE FAILED")

    def clear_previous():

        s = scene()

        for attached in s.robot_state.attached_collision_objects:

            require(
                attached.object.id=="fixed_blue_block",
                "UNEXPECTED PAYLOAD"
            )

            diff = PlanningScene()
            diff.is_diff = True
            diff.robot_state.is_diff = True

            obj = AttachedCollisionObject()
            obj.link_name = attached.link_name
            obj.object.id = attached.object.id
            obj.object.operation = CollisionObject.REMOVE

            diff.robot_state.attached_collision_objects = [obj]

            apply(diff)

        s = scene()

        if any(o.id=="fixed_blue_block"
               for o in s.world.collision_objects):

            diff = PlanningScene()
            diff.is_diff = True
            diff.robot_state.is_diff = True

            obj = CollisionObject()
            obj.id = "fixed_blue_block"
            obj.header.frame_id = "world"
            obj.operation = CollisionObject.REMOVE

            diff.world.collision_objects = [obj]
            apply(diff)

        s = scene()

        require(
            not s.robot_state.attached_collision_objects,
            "OLD ATTACHMENT REMAINS"
        )

        require(
            not any(o.id=="fixed_blue_block"
                    for o in s.world.collision_objects),
            "OLD OBJECT REMAINS"
        )

        print("PREVIOUS BLOCK MODEL CLEARED")

    def state_at(base,q,raw):

        s = copy.deepcopy(base)

        joints = dict(zip(
            s.joint_state.name,
            s.joint_state.position
        ))

        joints.update(zip(ARM,map(float,q)))

        p = float(joint_from_raw(raw))

        joints["gripper_left_joint"] = p
        joints["gripper_right_joint"] = p

        s.joint_state.name = list(joints)
        s.joint_state.position = list(joints.values())
        s.joint_state.velocity = []
        s.joint_state.effort = []

        return s

    def valid(base,q,raw):

        require(
            np.all(q>=LIMITS[:,0]) and
            np.all(q<=LIMITS[:,1]),
            "JOINT LIMIT"
        )

        req = GetStateValidity.Request()
        req.group_name = ""
        req.robot_state = state_at(base,q,raw)

        res = call(
            GetStateValidity,
            "/check_state_validity",req
        )

        require(
            res.valid,
            str([(c.contact_body_1,c.contact_body_2)
                 for c in res.contacts])
        )

    def fk(base,q,raw):

        req = GetPositionFK.Request()

        req.header.frame_id = "world"
        req.fk_link_names = ["end_effector_link"]
        req.robot_state = state_at(base,q,raw)

        res = call(
            GetPositionFK,
            "/compute_fk",req
        )

        require(res.error_code.val==1,"FK FAILED")

        return res.pose_stamped[0].pose

    def xyz(p):
        return np.array([
            p.position.x,
            p.position.y,
            p.position.z
        ])

    def peer_grip(opening, at_object=False):
        from control_msgs.action import GripperCommand
        from sensor_msgs.msg import JointState
        from rclpy.qos import qos_profile_sensor_data

        q, raw = hardware()
        require(controllers().get("gripper_controller")=="active", "GRIPPER CONTROLLER INACTIVE")
        require(read(15,"Operating Mode")==5, "GRIPPER MUST BE IN MODE 5")
        require(read(15,"Drive Mode") & 4 == 0, "VELOCITY PROFILE REQUIRED")
        require(read(15,"Current Limit")>=GOAL_CURRENT, "CURRENT LIMIT TOO LOW")
        for item, value in (("Goal Current",GOAL_CURRENT),("Profile Velocity",PROFILE_V),("Profile Acceleration",PROFILE_A)):
            require(read(15,item)==value, f"PEER PARAMETER MISMATCH: {item}")
        target = OPEN_RAW if opening else CLOSE_RAW
        base = scene().robot_state
        allowed = {frozenset((n,"fixed_blue_block")) for n in ("gripper_left_link","gripper_right_link")} if at_object else set()
        for sample in np.linspace(raw,target,30):
            req=GetStateValidity.Request(); req.group_name=""
            req.robot_state=state_at(base,q,float(sample))
            res=call(GetStateValidity,"/check_state_validity",req)
            if not res.valid:
                require(bool(res.contacts) and all(frozenset((c.contact_body_1,c.contact_body_2)) in allowed for c in res.contacts), "UNEXPECTED FINGER PATH COLLISION")
        # Exactly one position action, as in senior execute_grasp.py.
        action=ActionClient(node,GripperCommand,"/gripper_controller/gripper_cmd")
        require(action.wait_for_server(timeout_sec=5),"GRIPPER ACTION UNAVAILABLE")
        goal=GripperCommand.Goal(); goal.command.position=OPEN_JOINT if opening else CLOSE_JOINT
        goal.command.max_effort=0.0
        gh=None
        latest={}
        sub=node.create_subscription(JointState,"/joint_states",lambda m: latest.update(zip(m.name,m.position)),qos_profile_sensor_data)
        try:
            gh=wait(action.send_goal_async(goal),5)
            require(gh.accepted,"GRIPPER ACTION REJECTED")
            result=wait(gh.get_result_async(),45)
            require(result.status==GoalStatus.STATUS_SUCCEEDED,"GRIPPER ACTION FAILED")
            print("GRIPPER RESULT reached=",result.result.reached_goal,"stalled=",result.result.stalled)
            latest.clear(); deadline=time.monotonic()+2
            while not {"gripper_left_joint","gripper_right_joint"}<=latest.keys():
                require(time.monotonic()<deadline,"FINGER FEEDBACK MISSING")
                rclpy.spin_once(node,timeout_sec=.05)
            actual, after=hardware()
            require(np.max(np.abs(actual-q))<=.01,"ARM MOVED DURING GRIP")
            p=joint_from_raw(after)
            require(all(abs(latest[n]-p)<=.0015 for n in ("gripper_left_joint","gripper_right_joint")),"FINGER MAPPING MISMATCH")
            print("GRIPPER RAW =",after,"GAP MM =",width_mm(after))
            if opening:
                require(abs(p-OPEN_JOINT)<=.001,"OPENING NOT REACHED")
                valid(scene().robot_state,actual,after)
            else:
                dims=np.array(load("targets/grasp_target.json")["observed_top_size_mm"])
                require(joint_from_raw(raw)-p>=.005,"GRIPPER DID NOT CLOSE ENOUGH")
                require(p>-.0098,"EMPTY GRASP")
                require(float(min(dims))-8<=width_mm(after)<=float(max(dims))+8,"GAP INCONSISTENT WITH OBJECT")
                # Do not require a predetermined raw or invent a minimum holding current.
                print("PEER CLOSE PASS; visually confirm secure hold before return")
            return after
        except BaseException:
            if gh is not None and gh.accepted:
                try: wait(gh.cancel_goal_async(),2)
                except Exception: print("GRIPPER CANCEL NOT VERIFIED; USE PHYSICAL STOP")
            raise
        finally:
            node.destroy_subscription(sub)
            action.destroy()

    def fast_open():
        q,raw=hardware()
        require(np.max(np.abs(q-HOME))<=.01,"ARM NOT AT HOME")
        if abs(raw-OPEN_RAW)<=OPEN_TOL:
            print("GRIPPER ALREADY OPEN")
            return raw
        return peer_grip(True)

    def move(label,traj,raw,base,target=None):

        nonlocal handle

        require(
            controllers().get("arm_controller")=="active",
            "ARM CONTROLLER INACTIVE"
        )

        require(
            controllers().get("gripper_controller")=="active",
            "GRIPPER CONTROLLER INACTIVE"
        )

        names = traj["joint_names"]

        require(set(names)==set(ARM),"WRONG JOINTS")

        order = [names.index(n) for n in ARM]
        points = traj["points"]

        q = np.array([
            p["positions"] for p in points
        ])[:,order]

        t = np.array([
            p["time_from_start"]["sec"]
            +p["time_from_start"]["nanosec"]/1e9
            for p in points
        ])

        native = None

        if label!="approach" and all(
            len(p.get("velocities",[]))==4 for p in points
        ):
            native = np.array([
                p["velocities"] for p in points
            ])[:,order]

        actual,_ = hardware(grip=raw)

        require(
            np.max(np.abs(actual-q[0]))<=.008,
            "START MISMATCH"
        )

        if np.max(np.abs(actual-q[0]))>1e-8:

            q = np.vstack([actual,q])
            t = np.r_[0.,t-t[0]+.5]

            if native is not None:
                native = np.vstack([
                    np.zeros((1,4)),native
                ])
                native[1] = 0.

        if args.home_only:

            print("NATIVE POSITION EXECUTOR V1.7")

            require(
                len(q)>=2
                and np.all(np.isfinite(q))
                and np.all(np.isfinite(t))
                and np.all(np.diff(t)>0),
                "INVALID NATIVE TRAJECTORY"
            )

            native_time = t-t[0]

            dt = np.diff(native_time)

            peak = np.max(
                np.abs(np.diff(q,axis=0))/dt[:,None]
            )

            speed_limit = min(
                float(PROFILE["return"]),0.12
            )

            scale = max(2.0,peak/speed_limit)

            native_time *= scale

            command_samples = [
                (float(ts),pos,np.zeros(4))
                for ts,pos in zip(native_time,q)
            ]

            # Dense samples are for collision checking only.
            samples = [
                (0.,q[0],np.zeros(4))
            ]

            for i in range(1,len(q)):

                delta = q[i]-q[i-1]

                duration = native_time[i]-native_time[i-1]

                count = max(
                    1,
                    int(np.ceil(np.max(np.abs(delta))/.002)),
                    int(np.ceil(duration/.05))
                )

                require(
                    len(samples)+count<30000,
                    "TRAJECTORY TOO LARGE"
                )

                for j in range(1,count+1):

                    u = j/count

                    samples.append((
                        native_time[i-1]+duration*u,
                        q[i-1]+delta*u,
                        np.zeros(4)
                    ))

            print("NATIVE COMMAND POINTS =",len(command_samples))
            print("COLLISION SAMPLES =",len(samples))
            print("MAX SEGMENT SPEED =",peak/scale)
            print("NATIVE DURATION =",native_time[-1])

        else:
            samples = retime(
                q,t,
                PROFILE[label],
                PROFILE["acceleration"],
                native
            )

            command_samples = samples

        for i,(stamp,pos,vel) in enumerate(samples):

            valid(base,pos,raw)

            if i:

                prev,p0,v0 = samples[i-1]

                mid = (
                    .5*(p0+pos)
                    +(stamp-prev)*(v0-vel)/8
                )

                valid(base,mid,raw)

            if i%250==0:
                print("COLLISION CHECK",i,len(samples))

        print(label,"COLLISION CHECK = PASS")

        actual,_ = hardware(grip=raw)

        drift = np.abs(actual-samples[0][1])

        print("START DRIFT RAD =", drift)
        print("START DRIFT COUNTS =",
              drift*4096/(2*np.pi))

        require(
            np.max(drift)<=.003,
            "START DRIFT DURING PLANNING"
        )

        valid(base,actual,raw)

        action = ActionClient(
            node,FollowJointTrajectory,
            "/arm_controller/follow_joint_trajectory"
        )

        require(
            action.wait_for_server(timeout_sec=5),
            "ARM ACTION MISSING"
        )

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM

        for stamp,pos,vel in command_samples:

            p = JointTrajectoryPoint()
            p.positions = pos.tolist()
            if not args.home_only:
                p.velocities = vel.tolist()

            ns = round((stamp+.5)*1e9)

            p.time_from_start.sec = ns//1000000000
            p.time_from_start.nanosec = ns%1000000000

            goal.trajectory.points.append(p)

        for name in ARM:

            tol = JointTolerance()
            tol.name = name
            tol.position = .035
            goal.path_tolerance.append(tol)

            tol = JointTolerance()
            tol.name = name
            tol.position = .015 if label == 'transit' else .008
            goal.goal_tolerance.append(tol)

        goal.goal_time_tolerance.sec = 5

        from control_msgs.msg import JointTrajectoryControllerState
        from sensor_msgs.msg import JointState
        from dynamixel_interfaces.msg import DynamixelState
        from rclpy.qos import qos_profile_sensor_data

        print("PASSIVE TELEMETRY V1.8")

        cache = {}
        subscriptions = []
        peak_error = np.zeros(4)

        def receive(key, msg):
            cache[key] = (time.monotonic(), msg)

        def latest(key):
            require(key in cache, "MISSING TELEMETRY: " + key)

            received, msg = cache[key]

            require(
                time.monotonic()-received <= .35,
                "STALE TELEMETRY: " + key
            )

            stamp = msg.header.stamp
            stamp_ns = stamp.sec*1000000000 + stamp.nanosec

            age = (
                node.get_clock().now().nanoseconds-stamp_ns
            )/1e9

            require(
                -.10 <= age <= .35,
                "INVALID TELEMETRY TIMESTAMP: " + key
            )

            return msg

        def arm_feedback():
            msg = latest("arm")

            names = list(msg.joint_names)

            require(
                set(names)==set(ARM),
                "ARM FEEDBACK JOINT MISMATCH"
            )

            indices = [names.index(n) for n in ARM]

            desired = np.array(msg.desired.positions)
            actual = np.array(msg.actual.positions)

            require(
                len(desired)==4 and len(actual)==4,
                "INVALID ARM FEEDBACK"
            )

            desired = desired[indices]
            actual = actual[indices]

            require(
                np.all(np.isfinite(desired))
                and np.all(np.isfinite(actual)),
                "NONFINITE ARM FEEDBACK"
            )

            return desired,actual

        def check_health():

            msg = latest("dxl")

            require(
                msg.comm_state==0,
                "DYNAMIXEL COMMUNICATION ERROR"
            )

            ids = list(msg.id)

            require(
                set(range(11,16)).issubset(ids),
                "MISSING MOTOR STATUS"
            )

            for motor in range(11,16):

                i = ids.index(motor)

                require(
                    bool(msg.torque_state[i]),
                    f"TORQUE OFF: ID={motor}"
                )

                require(
                    msg.dxl_hw_state[i]==0,
                    f"HARDWARE ERROR: ID={motor}"
                )

        def check_gripper():

            msg = latest("joints")

            values = dict(zip(msg.name,msg.position))

            require(
                gripper_name in values,
                "GRIPPER FEEDBACK MISSING"
            )

            value = float(values[gripper_name])

            require(
                np.isfinite(value),
                "INVALID GRIPPER FEEDBACK"
            )

            require(
                abs(value-gripper_expected)<=gripper_tolerance,
                "GRIPPER POSITION CHANGED"
            )

        try:

            for key,typ,topic in (
                ("arm",JointTrajectoryControllerState,
                 "/arm_controller/controller_state"),

                ("dxl",DynamixelState,
                 "/dynamixel_hardware_interface/dxl_state"),

                ("joints",JointState,
                 "/joint_states")
            ):

                subscriptions.append(
                    node.create_subscription(
                        typ,topic,
                        lambda msg,k=key:receive(k,msg),
                        qos_profile_sensor_data
                    )
                )

            deadline = time.monotonic()+3

            while len(cache)<3:

                require(
                    time.monotonic()<deadline,
                    "TELEMETRY STARTUP TIMEOUT"
                )

                rclpy.spin_once(node,timeout_sec=.03)

            check_health()

            desired,actual = arm_feedback()

            require(
                np.max(np.abs(actual-samples[0][1]))<=.003,
                "START DRIFT BEFORE EXECUTION"
            )

            # Senior driver exports the mechanical mimic as well; monitor the primary joint.
            gripper_expected = joint_from_raw(raw)
            gripper_tolerance = HOLD_TOL*.03/(RAW_MAX-RAW_MIN)
            gripper_name = "gripper_left_joint"
            check_gripper()

            print("PASSIVE HARDWARE MONITOR = READY")
            print("GRIPPER FEEDBACK JOINT =",gripper_name)
            print("ACTIVE REGISTER READS DURING MOTION = 0")

            started = time.monotonic()

            handle = wait(action.send_goal_async(goal))

            require(handle.accepted,"GOAL REJECTED")

            future = handle.get_result_async()

            next_print = 0.

            while not future.done():

                rclpy.spin_once(node,timeout_sec=.02)

                elapsed = time.monotonic()-started

                require(
                    elapsed < samples[-1][0]+.5+12,
                    "TRAJECTORY TIMEOUT"
                )

                check_health()
                check_gripper()

                desired,actual = arm_feedback()

                errors = np.abs(desired-actual)

                peak_error = np.maximum(
                    peak_error,errors
                )

                require(
                    np.max(errors)<=.035,
                    "TRACKING ERROR TOO LARGE"
                )

                if elapsed>=next_print:

                    print(
                        label,
                        round(elapsed,2),
                        "ERROR =",np.round(errors,5).tolist(),
                        flush=True
                    )

                    next_print = elapsed+.25

            result = future.result()

            print(
                "PEAK OBSERVED ERROR PER JOINT =",
                np.round(peak_error,6).tolist()
            )

        finally:

            for sub in subscriptions:
                node.destroy_subscription(sub)

        print("ACTION STATUS =",result.status)
        print("ACTION ERROR CODE =",result.result.error_code)
        print("ACTION ERROR STRING =",result.result.error_string)
        require(
            result.status==GoalStatus.STATUS_SUCCEEDED
            and result.result.error_code==0,
            "CONTROLLER EXECUTION FAILED"
        )

        handle = None

        deadline = time.monotonic()+6
        stable = 0

        while time.monotonic()<deadline:

            actual,_ = hardware(grip=raw)

            error = np.max(
                np.abs(actual-samples[-1][1])
            )

            stable = stable+1 if error<=(.015 if label == 'transit' else .008) else 0

            if stable>=3:
                break

            time.sleep(.2)

        require(stable>=3,"END POSITION UNSTABLE")

        if target is not None:

            require(
                np.linalg.norm(
                    xyz(fk(base,actual,raw))-target
                )<=.005,
                "TCP POSITION ERROR"
            )

        print(label,"REAL EXECUTION = PASS")

    def open_empty_at_grasp():
        require(input("Verify opening space clear. Type RELEASE: ").strip()=="RELEASE","RECOVERY CANCELLED")
        peer_grip(True,at_object=True)
        require(input("Verify jaws clear of block. Type RETURN: ").strip()=="RETURN","RETURN CANCELLED")

    def finish_return(mode):
        # V1_PEER_LIFT_ONLY_V1
        if mode == "EMPTY":
            print("EMPTY GRIPPER: NO LIFT OR RETURN; ARM HELD")
            return
        require(mode == "CARRY", "INVALID PAYLOAD MODE")

        from moveit_msgs.msg import AllowedCollisionEntry
        from moveit_msgs.srv import GetCartesianPath

        q, raw = hardware()
        s = scene()
        ids = {a.object.id for a in s.robot_state.attached_collision_objects}
        world = {o.id for o in s.world.collision_objects}
        require("fixed_support" in world, "SUPPORT MODEL MISSING")
        require(ids in (set(), {"fixed_blue_block"}), "UNEXPECTED PAYLOAD")
        if not ids:
            require("fixed_blue_block" in world, "BLOCK MODEL MISSING")
            payload = AttachedCollisionObject()
            payload.link_name = "end_effector_link"
            payload.object.id = "fixed_blue_block"
            payload.object.header.frame_id = "world"
            payload.object.operation = CollisionObject.ADD
            payload.touch_links = ["gripper_left_link", "gripper_right_link"]
            diff = PlanningScene()
            diff.is_diff = True
            diff.robot_state.is_diff = True
            diff.robot_state.attached_collision_objects = [payload]
            apply(diff)
        s = scene()
        require({a.object.id for a in s.robot_state.attached_collision_objects}
                == {"fixed_blue_block"}, "ATTACH FAILED")
        require(not any(o.id == "fixed_blue_block" for o in s.world.collision_objects),
                "DUPLICATE BLOCK MODEL")

        def strict_result(base, pos):
            req = GetStateValidity.Request()
            req.group_name = ""
            req.robot_state = state_at(base, pos, raw)
            return call(GetStateValidity, "/check_state_validity", req)

        def get_acm():
            req = GetPlanningScene.Request()
            req.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
            return call(GetPlanningScene, "/get_planning_scene", req).scene.allowed_collision_matrix

        def set_acm(matrix):
            diff = PlanningScene()
            diff.is_diff = True
            diff.robot_state.is_diff = True
            diff.allowed_collision_matrix = matrix
            apply(diff)

        def plan_up(base, start, goal):
            # V1_PEER_FIXED_PITCH_LIFT
            start = np.asarray(start, dtype=float)
            origin = xyz(fk(base, start, raw))
            end = xyz(goal)

            pitch = float(np.sum(start[1:]))
            alpha = np.arctan2(.128, .024)
            l1 = np.hypot(.024, .128)
            l2 = .124

            limits = np.array([
                [-np.pi, np.pi],
                [-1.5, 1.5],
                [-1.5, 1.4],
                [-1.7, 1.97]
            ])

            def model(q):
                r = (
                    l1*np.cos(alpha-q[1])
                    + l2*np.cos(q[1]+q[2])
                    + .126*np.cos(np.sum(q[1:]))
                )
                z = (
                    -.0765
                    - l1*np.sin(alpha-q[1])
                    + l2*np.sin(q[1]+q[2])
                    + .126*np.sin(np.sum(q[1:]))
                )
                return np.array([
                    .012+r*np.cos(q[0]),
                    -r*np.sin(q[0]),
                    z
                ])

            bias = origin-model(start)
            count = max(1, int(np.ceil(
                np.linalg.norm(end-origin)/.002
            )))

            pts = [start.copy()]

            for f in np.linspace(0.,1.,count+1)[1:]:
                target = origin+(end-origin)*f
                x,y,z = target-bias

                radial = np.hypot(x-.012,y)
                q1 = -np.arctan2(y,x-.012)

                wx = radial-.126*np.cos(pitch)
                wz = -z-.0765+.126*np.sin(pitch)

                d = (wx*wx+wz*wz-l1*l1-l2*l2)/(2*l1*l2)

                require(abs(d)<=1., "LIFT IK UNREACHABLE")

                candidates = []

                for delta in (np.arccos(d),-np.arccos(d)):
                    first = np.arctan2(wz,wx)-np.arctan2(
                        l2*np.sin(delta),
                        l1+l2*np.cos(delta)
                    )

                    q2 = alpha-first
                    q3 = -alpha-delta
                    q4 = pitch-q2-q3

                    candidate = np.array([q1,q2,q3,q4])

                    if np.all(candidate>=limits[:,0]) and np.all(
                        candidate<=limits[:,1]
                    ):
                        candidates.append(candidate)

                require(bool(candidates), "LIFT IK LIMIT")

                q_next = min(
                    candidates,
                    key=lambda v: np.linalg.norm(v-pts[-1])
                )

                require(
                    np.max(np.abs(q_next-pts[-1]))<=.15,
                    "LIFT IK JUMP"
                )

                require(
                    np.linalg.norm(xyz(fk(base,q_next,raw))-target)<=.002,
                    "LIFT FK POSITION ERROR"
                )

                require(
                    strict_result(base,q_next).valid,
                    "LIFT COLLISION"
                )

                pts.append(q_next)

            pts = np.asarray(pts)

            print("FIXED PITCH DEG =", np.degrees(pitch))
            print("LIFT WAYPOINTS =", len(pts))
            # Check Cartesian direction and constant orientation of the generated knots.
            first = fk(base, start, raw)
            origin = xyz(first)
            end = xyz(goal)
            previous = origin[2]
            ori = first.orientation
            quat = np.array([ori.x, ori.y, ori.z, ori.w])
            for pos in pts:
                p = fk(base, pos, raw)
                v = xyz(p)
                a = p.orientation
                other = np.array([a.x, a.y, a.z, a.w])
                require(np.linalg.norm(v[:2]-origin[:2]) <= .004,
                        "LIFT LATERAL DRIFT")
                require(v[2] >= previous-.0008 and v[2] <= end[2]+.003,
                        "LIFT NOT UPWARD")
                require(abs(float(quat @ other)) >= np.cos(np.deg2rad(2)/2),
                        "LIFT ORIENTATION CHANGED")
                previous = max(previous, v[2])
            require(np.linalg.norm(xyz(fk(base, pts[-1], raw))-end) <= .003,
                    "LIFT END ERROR")
            # Use existing approach executor/profile and its retiming. Supply increasing times.
            trajectory = {"joint_names": list(ARM), "points": []}
            stamp = 0.
            for i, pos in enumerate(pts):
                if i:
                    stamp += max(.05, float(np.max(np.abs(pos-pts[i-1]))) / float(PROFILE["approach"]))
                ns = round(stamp*1e9)
                trajectory["points"].append({"positions": pos.tolist(),
                    "time_from_start": {"sec": ns//1000000000, "nanosec": ns%1000000000}})
            return trajectory, pts[-1]

        print("\n===== 07. LIFT ONLY (50 MM) =====")
        start_pose = fk(s.robot_state, q, raw)
        origin = xyz(start_pose)
        frozen = load("targets/grasp_target.json")
        planned = load("plans/auto_grasp_plan.json")

        require(
            planned["target_timestamp"] == frozen["source_timestamp"],
            "GRASP PLAN TIMESTAMP MISMATCH"
        )

        expected = np.asarray(planned["grasp_xyz_m"])
        error = np.linalg.norm(origin-expected)

        print("ACTUAL TCP =", origin.tolist())
        print("PLANNED TCP =", expected.tolist())
        print("HEIGHT OFFSET MM =", planned["height_offset_mm"])
        print("TCP ERROR MM =", error*1000)

        require(error <= .008,
                "NOT AT PLANNED GRASP POSITION")
        initial = strict_result(s.robot_state, q)
        acm = None
        relaxed = None
        if not initial.valid:
            pair = {"fixed_support", "fixed_blue_block"}
            require(bool(initial.contacts) and all(
                {c.contact_body_1,c.contact_body_2} == pair and 0 <= c.depth <= .005
                for c in initial.contacts), "UNEXPECTED OR EXCESSIVE START COLLISION")
            acm = get_acm()
            relaxed = copy.deepcopy(acm)
            names = relaxed.entry_names
            require(bool(names) and len(names) == len(relaxed.entry_values)
                    and all(len(e.enabled) == len(names) for e in relaxed.entry_values),
                    "INVALID ACM")
            for name in ("fixed_support", "fixed_blue_block"):
                if name not in names:
                    for row in relaxed.entry_values:
                        row.enabled.append(False)
                    names.append(name)
                    row = AllowedCollisionEntry()
                    row.enabled = [False]*len(names)
                    relaxed.entry_values.append(row)
            i,j = names.index("fixed_support"), names.index("fixed_blue_block")
            relaxed.entry_values[i].enabled[j] = True
            relaxed.entry_values[j].enabled[i] = True

        # First 12 mm: separate from support; no other collision exemptions.
        # Then the remaining 38 mm with the original ACM restored.
        goal1 = copy.deepcopy(start_pose)
        goal1.position.z += .012
        goal2 = copy.deepcopy(start_pose)
        goal2.position.z += .050
        if relaxed is not None:
            try:
                set_acm(relaxed)
                t1, end1 = plan_up(s.robot_state, q, goal1)
            finally:
                set_acm(acm)
        else:
            t1, end1 = plan_up(s.robot_state, q, goal1)
        require(strict_result(s.robot_state, end1).valid,
                "PAYLOAD STILL COLLIDES AFTER INITIAL LIFT")
        t2, _ = plan_up(s.robot_state, end1, goal2)
        print("LIFT START XYZ =", origin.tolist())
        print("LIFT GOAL XYZ =", xyz(goal2).tolist())
        require(input("Secure grip, clear overhead and lift path. Type LIFT: ").strip() == "LIFT",
                "LIFT CANCELLED")

        actual,_ = hardware(grip=raw)
        require(np.max(np.abs(actual-q)) <= .003, "LIFT START CHANGED")
        if relaxed is not None:
            try:
                set_acm(relaxed)
                move("approach", t1, raw, s.robot_state, xyz(goal1))
            finally:
                # On failure, request cancellation before restoring strict collision rules.
                try:
                    if handle is not None:
                        wait(handle.cancel_goal_async(), 2)
                finally:
                    set_acm(acm)
                    print("ORIGINAL COLLISION MATRIX RESTORED")
        else:
            move("approach", t1, raw, s.robot_state, xyz(goal1))

        actual,_ = hardware(grip=raw)
        s = scene()
        require(strict_result(s.robot_state, actual).valid, "LIFT SEPARATION NOT VERIFIED")
        # Replan from real feedback, rather than using the nominal first endpoint.
        t2,_ = plan_up(s.robot_state, actual, goal2)
        move("approach", t2, raw, s.robot_state, xyz(goal2))
        actual,_ = hardware(grip=raw)
        s = scene()
        require(strict_result(s.robot_state, actual).valid, "FINAL STATE INVALID")
        print("LIFT HEIGHT MM =", (xyz(fk(s.robot_state, actual, raw))[2]-origin[2])*1000)
        print("LIFT ONLY = PASS; PAYLOAD HELD; NO HOME RETURN")



    try:
        if args.approach_only:

            geo = ROOT.parent/"dynamic_geometry"

            require(
                not scene().robot_state.attached_collision_objects,
                "UNEXPECTED PAYLOAD"
            )

            q, raw = hardware(grip=OPEN_RAW)

            def geometry_run(directory, name):
                subprocess.run(
                    [sys.executable, "-u", str(directory/name)],
                    cwd=directory,
                    check=True
                )

            def capture_geometry(directory):
                geometry_run(
                    directory,
                    "scripts/perception/locate_once.py"
                )
                geometry_run(
                    directory,
                    "scripts/planning/build_grasp_target.py"
                )

                return json.loads(
                    (directory/"targets/grasp_target.json")
                    .read_text()
                )

            frozen = json.loads(
                (geo/"targets/grasp_target.json").read_text()
            )

            plan = json.loads(
                (geo/"plans/auto_grasp_plan.json").read_text()
            )

            require(
                plan["target_timestamp"] ==
                frozen["source_timestamp"],
                "PLAN TARGET MISMATCH"
            )

            def verify_fresh():

                check = geo/"recheck"

                for name in (
                    "scripts/perception/locate_once.py",
                    "scripts/planning/build_grasp_target.py"
                ):
                    dest = check/name
                    dest.parent.mkdir(
                        parents=True, exist_ok=True
                    )
                    shutil.copy2(geo/name, dest)

                (check/"targets").mkdir(
                    parents=True, exist_ok=True
                )

                latest = capture_geometry(check)

                drift = np.linalg.norm(
                    np.array(latest["grasp_xyz_m"]) -
                    np.array(frozen["grasp_xyz_m"])
                )

                print("TARGET DRIFT MM =", drift*1000)

                require(
                    drift <= .003,
                    "TARGET MOVED; REPLAN REQUIRED"
                )

                require(
                    abs(latest["object_height_m"] -
                        frozen["object_height_m"]) <= .004,
                    "OBJECT GEOMETRY CHANGED"
                )

                require(
                    np.linalg.norm(
                        np.array(latest["support_normal"]) -
                        np.array(frozen["support_normal"])
                    ) <= .03,
                    "SUPPORT ORIENTATION CHANGED"
                )

                print("FRESH TARGET CHECK = PASS")

            st = scene()

            require(
                {"fixed_support", "fixed_blue_block"} <=
                {o.id for o in st.world.collision_objects},
                "MISSING COLLISION OBJECT"
            )

            require(
                input(
                    "Verify stationary base, unchanged target, "
                    "empty jaws and clear approach. "
                    "Type APPROACH: "
                ).strip() == "APPROACH",
                "EXECUTION CANCELLED"
            )

            verify_fresh()

            actual, raw = hardware(grip=OPEN_RAW)

            print("LATEST START Q =", actual)
            print("REPLAN FROM ACTUAL STATE")

            old = plan["approach"]["joint_trajectory"]

            ix = [
                old["joint_names"].index(n)
                for n in ARM
            ]

            old_start = np.array(
                old["points"][0]["positions"]
            )[ix]

            old_end = np.array(
                old["points"][-1]["positions"]
            )[ix]

            require(
                np.max(np.abs(actual-old_start)) <= .05,
                "PREGRASP MISMATCH"
            )

            target_xyz = np.array(plan["grasp_xyz_m"])

            distance = np.linalg.norm(
                xyz(fk(st.robot_state,actual,raw))
                - target_xyz
            )

            print("APPROACH DISTANCE MM =", distance*1000)

            require(
                distance <= .035,
                "APPROACH TOO FAR"
            )

            req = GetCartesianPath.Request()

            req.header.frame_id = "world"

            req.start_state = state_at(
                st.robot_state,actual,raw
            )

            req.group_name = "arm"
            req.link_name = "end_effector_link"

            req.waypoints = [
                fk(st.robot_state,old_end,raw)
            ]

            req.max_step = .002
            req.jump_threshold = 1.5
            req.avoid_collisions = True

            res = call(
                GetCartesianPath,
                "/compute_cartesian_path",
                req,15
            )

            print("CARTESIAN FRACTION =", res.fraction)

            require(
                res.error_code.val == 1
                and res.fraction >= .999,
                "APPROACH PLANNING FAILED"
            )

            approach = message_to_ordereddict(
                res.solution.joint_trajectory
            )

            ix = [
                approach["joint_names"].index(n)
                for n in ARM
            ]

            end = np.array(
                approach["points"][-1]["positions"]
            )[ix]

            require(
                np.max(np.abs(end-old_end)) <= .1,
                "UNEXPECTED IK BRANCH"
            )

            require(
                np.linalg.norm(
                    xyz(fk(st.robot_state,end,raw))
                    - target_xyz
                ) <= .003,
                "APPROACH TARGET MISMATCH"
            )

            move(
                "approach",
                approach,
                raw,
                st.robot_state,
                target_xyz
            )

            print("FINAL APPROACH = PASS")
            print("GRIPPER CLOSE COMMANDS = 0")
            print("ARM HOLDING GRASP POSITION")
            return

        if args.lift_only:
            require(not any(v for k,v in vars(args).items() if k != "lift_only"),
                    "INCOMPATIBLE TASK MODES")
            finish_return("CARRY")
            return

        if args.gripper_test:
            require(not any((args.home_only,args.release,args.resume,args.resume_transit,args.resume_return)),"INCOMPATIBLE TASK MODES")
            require(input("Arm supported, empty jaws, clear space. Type OPEN: ").strip()=="OPEN","CANCELLED")
            peer_grip(True)
            print("PEER OPEN TEST PASS; ARM MOTION REQUESTS = 0")
            return
        if args.home_only:

            require(
                not any((
                    args.resume,
                    args.resume_transit,
                    args.resume_return,
                    args.release
                )),
                "INCOMPATIBLE TASK MODES"
            )

            print("===== DIRECT HOME RECOVERY =====")

            q,raw = hardware(grip=OPEN_RAW)

            states = controllers()

            require(
                states.get("arm_controller")=="active"
                and states.get("gripper_controller")=="active",
                "CONTROLLER NOT ACTIVE"
            )

            s = scene()

            require(
                not s.robot_state.attached_collision_objects,
                "UNEXPECTED PAYLOAD"
            )

            valid(s.robot_state,q,raw)

            actual,r = hardware(grip=OPEN_RAW)

            require(
                np.max(np.abs(actual-q))<=.003,
                "ARM NOT STATIONARY"
            )

            print("CURRENT Q =",actual)
            print("HOME Q =",HOME)
            print("GRIPPER RAW =",r)
            print("GOAL CURRENT =",read(15,"Goal Current"))
            print("START STATE VALID = PASS")

            if np.max(np.abs(actual-HOME))<=.005:
                print("ALREADY AT HOME")
                return

            print("Verify empty jaws and clear workspace.")
            print("Verify target has not moved.")

            require(
                input("Type HOME: ").strip()=="HOME",
                "RECOVERY CANCELLED"
            )

            old = ROOT/"plans/auto_return_plan.json"

            if old.exists():

                saved = ROOT/"runs"/(
                    "old_return_"+str(time.time_ns())+".json"
                )

                shutil.move(str(old),str(saved))

            PROFILE["return"] = min(
                PROFILE["return"],.15
            )

            PROFILE["acceleration"] = min(
                PROFILE["acceleration"],.15
            )

            # V1_PEER_DIRECT_HOME
            actual,r = hardware(grip=OPEN_RAW)

            require(
                np.max(np.abs(actual-q))<=.003,
                "ARM POSITION CHANGED"
            )

            duration = max(
                1.0,
                float(np.max(np.abs(HOME-actual)))
                / float(PROFILE["return"])
            )

            ns = round(duration*1e9)

            ret = {
                "payload_mode": "EMPTY",
                "gripper_raw": int(r),
                "trajectory": {
                    "joint_trajectory": {
                        "joint_names": list(ARM),
                        "points": [
                            {
                                "positions": actual.tolist(),
                                "time_from_start": {
                                    "sec": 0,
                                    "nanosec": 0
                                }
                            },
                            {
                                "positions": HOME.tolist(),
                                "time_from_start": {
                                    "sec": ns//1000000000,
                                    "nanosec": ns%1000000000
                                }
                            }
                        ]
                    }
                }
            }

            print("DIRECT JOINT HOME = READY")
            print("VISION REQUIRED = NO")
            print("SUPPORT MODEL REQUIRED = NO")

            require(
                ret["payload_mode"]=="EMPTY",
                "PAYLOAD MODE MISMATCH"
            )

            require(
                abs(ret["gripper_raw"]-OPEN_RAW)<=OPEN_TOL,
                "GRIPPER PLAN MISMATCH"
            )

            s = scene()

            require(
                not s.robot_state.attached_collision_objects,
                "UNEXPECTED PAYLOAD"
            )

            move(
                "return",
                ret["trajectory"]["joint_trajectory"],
                ret["gripper_raw"],
                s.robot_state
            )

            q,raw = hardware(grip=OPEN_RAW)

            require(
                np.max(np.abs(q-HOME))<=.01,
                "HOME VERIFICATION FAILED"
            )

            print("==============================")
            print("DIRECT HOME RECOVERY = PASS")
            print("HOME POSITION = PASS")
            print("NEW CAMERA FRAMES USED = 0")
            print("==============================")

            return

        if args.resume_return:

            require(
                not any((
                    args.resume,
                    args.resume_transit,
                    args.release
                )),
                "INCOMPATIBLE TASK MODES"
            )

            frozen = load("targets/grasp_target.json")
            plan = load("plans/auto_grasp_plan.json")

            require(
                frozen["source_timestamp"]
                == plan["target_timestamp"],
                "STALE TARGET"
            )

            require(
                not (ROOT/"plans/auto_return_plan.json").exists(),
                "RETURN PLAN ALREADY EXISTS"
            )

            q,raw = hardware()

            require(
                RAW_MIN<=raw<=RAW_MAX,
                "GRIPPER OUTSIDE CALIBRATED RANGE"
            )

            states = controllers()

            require(
                states.get("arm_controller")=="active"
                and states.get("gripper_controller")=="active",
                "CONTROLLER NOT ACTIVE"
            )

            s = scene()

            require(
                not s.robot_state.attached_collision_objects,
                "UNEXPECTED ATTACHED OBJECT"
            )

            require(
                {"fixed_support","fixed_blue_block"} <= {
                    obj.id
                    for obj in s.world.collision_objects
                },
                "COLLISION MODELS MISSING"
            )

            error = np.linalg.norm(
                xyz(fk(s.robot_state,q,raw))
                -np.array(plan["grasp_xyz_m"])
            )

            print("TCP ERROR MM =",error*1000)

            require(
                error<=.005,
                "ARM NOT AT GRASP POSITION"
            )

            for i in range(3):

                actual,r = hardware()

                require(
                    np.max(np.abs(actual-q))<=.003,
                    "ARM NOT STATIONARY"
                )

                require(
                    abs(r-raw)<=3,
                    "GRIPPER NOT STATIONARY"
                )

                time.sleep(.3)

            current = read(15,"Present Current")
            current = current & 0xffff

            if current>=32768:
                current -= 65536

            print("GRIPPER RAW =",raw)
            print("GRIPPER CURRENT =",current)
            print("GRASP POSITION VERIFIED")
            print("NEW CAMERA FRAMES USED = 0")

            print("Verify previous motion has stopped.")
            print("Verify physical grip and clear return path.")

            mode = input(
                "CARRY if securely held, EMPTY if empty, otherwise STOP: "
            ).strip().upper()

            require(
                mode in ("CARRY","EMPTY"),
                "RETURN CANCELLED"
            )

            finish_return(mode)

            return


        require(
            not (args.resume and args.release),
            "INCOMPATIBLE TASK MODES"
        )

        q,raw = hardware(
            allow_gripper_off=args.resume
        )

        require(
            sum((
                args.resume,
                args.release,
                args.resume_transit
            )) <= 1,
            "INCOMPATIBLE TASK MODES"
        )

        if not args.resume_transit:

            require(
                np.max(np.abs(q-HOME))<=.01,
                "NOT AT HOME"
            )

        if args.resume_transit:
            print("RECOVERY FROM ACTUAL Q =", q)
        else:
            print("HOME VERIFIED")

        if args.release:

            require(
                input(
                    "Support payload safely, clear jaws. Type RELEASE: "
                ).strip()=="RELEASE",
                "CANCELLED"
            )

            fast_open()

            print("RELEASE COMPLETE")
            print("Verify object has been released")

            return

        if args.resume_transit:

            q,raw = hardware(grip=OPEN_RAW)

            require(
                read(15,"Profile Velocity")==PROFILE_V
                and read(15,"Profile Acceleration")==PROFILE_A,
                "CLOSING PROFILE NOT RESTORED"
            )

            states = controllers()

            require(
                states.get("arm_controller")=="active"
                and states.get("gripper_controller")=="active",
                "CONTROLLER NOT ACTIVE"
            )

            previous = load("plans/auto_grasp_plan.json")

            frozen = load("targets/grasp_target.json")

            require(
                previous["target_timestamp"]
                == frozen["source_timestamp"],
                "STALE TARGET"
            )

            require(
                not (ROOT/"plans/auto_return_plan.json").exists(),
                "UNEXPECTED RETURN PLAN"
            )

            print("TRANSIT RECOVERY V1.6")

            old_traj = previous["transit"]["joint_trajectory"]

            indices = [
                old_traj["joint_names"].index(name)
                for name in ARM
            ]

            old_path = np.array([
                point["positions"]
                for point in old_traj["points"]
            ])[:,indices]

            require(
                len(old_path)>=2
                and np.all(np.isfinite(old_path)),
                "INVALID PREVIOUS TRAJECTORY"
            )

            distances = np.max(
                np.abs(old_path-q),
                axis=1
            )

            nearest = int(np.argmin(distances))

            print("NEAREST PATH POINT =",nearest)
            print("TOTAL PATH POINTS =",len(old_path))
            print("PATH DEVIATION RAD =",distances[nearest])

            require(
                distances[nearest]<=.05,
                "CURRENT STATE TOO FAR FROM PREVIOUS PATH"
            )

            # Temporary recovery profile.
            PROFILE["transit"] = min(
                PROFILE["transit"],.15
            )

            PROFILE["acceleration"] = min(
                PROFILE["acceleration"],.15
            )

            print("RECOVERY SPEED =",PROFILE["transit"])
            print("RECOVERY ACCELERATION =",PROFILE["acceleration"])

            s = scene()

            require(
                not s.robot_state.attached_collision_objects,
                "UNEXPECTED PAYLOAD"
            )

            require(
                {"fixed_support","fixed_blue_block"} <= {
                    obj.id
                    for obj in s.world.collision_objects
                },
                "COLLISION MODELS MISSING"
            )

            valid(s.robot_state,q,raw)

            for i in range(3):

                check_q,_ = hardware(grip=OPEN_RAW)

                require(
                    np.max(np.abs(check_q-q))<=.003,
                    "ARM NOT STATIONARY"
                )

                time.sleep(.3)

            print("ACTUAL START STATE = PASS")
            print("GRIPPER OPEN = PASS")
            print("FROZEN TARGET MM =",
                  np.array(frozen["grasp_xyz_m"])*1000)

            print("Verify arm stationary and target unchanged.")
            print("Confirm clear workspace and empty jaws.")

            require(
                input("Type RECOVER: ").strip()=="RECOVER",
                "CANCELLED"
            )

            old_plan = ROOT/"plans/auto_grasp_plan.json"

            saved = ROOT/"runs"/(
                "aborted_transit_"+str(time.time_ns())+".json"
            )

            shutil.move(str(old_plan),str(saved))

            print("ABORTED PLAN ARCHIVED =",saved)
            print("VISION CAPTURE SKIPPED")
            print("NEW CAMERA FRAMES USED = 0")

        elif args.resume:

            for name in (
                "targets/target.json",
                "targets/grasp_target.json",
                "targets/rgbd_snapshot.npz"
            ):

                require(
                    (ROOT/name).is_file(),
                    "MISSING FROZEN TARGET: "+name
                )

            for name in (
                "plans/auto_grasp_plan.json",
                "plans/auto_return_plan.json"
            ):

                require(
                    not (ROOT/name).exists(),
                    "RESUME REQUIRES PREOPEN STAGE"
                )

            s = scene()

            require(
                not s.robot_state.attached_collision_objects,
                "UNEXPECTED PAYLOAD"
            )

            require(
                not any(
                    o.id=="fixed_blue_block"
                    for o in s.world.collision_objects
                ),
                "UNEXPECTED OLD TARGET MODEL"
            )

            frozen = load("targets/grasp_target.json")

            print("===== RESUME FROZEN TARGET =====")
            print("GRASP MM =",
                  np.array(frozen["grasp_xyz_m"])*1000)

            print("Verify object and camera calibration unchanged.")
            print("Jaws must be empty and clear.")
            print("Arm must be securely supported.")

            require(
                input("Type RESUME: ").strip()=="RESUME",
                "CANCELLED"
            )

            print("VISION CAPTURE SKIPPED")
            print("NEW CAMERA FRAMES USED = 0")

        else:

            print("Verify jaws empty, new block placed, workspace clear.")
            print("Keep physical emergency stop available.")

            require(
                input("Type START: ").strip()=="START",
                "CANCELLED"
            )

            archive()
            clear_previous()

            print("===== 01. ONE SHOT VISION =====")

            capture()

            hardware()

            run("scripts/planning/build_grasp_target.py")

        target = load("targets/grasp_target.json")

        dims = np.array(target["observed_top_size_mm"])

        require(
            np.all(np.isfinite(dims)) and
            np.all((dims>=30)&(dims<=50)),
            "UNEXPECTED TARGET GEOMETRY"
        )

        print("\n===== 02. FAST OPEN =====")

        if args.resume_transit:
            _,open_raw=hardware(grip=OPEN_RAW)
            print("GRIPPER ALREADY OPEN; SKIP PREOPEN")
        else:
            open_raw=fast_open()

        print("\n===== 03. MOVEIT PLANNING =====")

        run("scripts/planning/auto_grasp_plan.py")

        plan = load("plans/auto_grasp_plan.json")

        require(
            plan["target_timestamp"]==target["source_timestamp"],
            "STALE TARGET"
        )

        s = scene()

        require(
            not s.robot_state.attached_collision_objects,
            "UNEXPECTED ATTACHED OBJECT"
        )

        require(
            {"fixed_blue_block","fixed_support"} <=
            {o.id for o in s.world.collision_objects},
            "MISSING COLLISION OBJECT"
        )

        print("\n===== 04. TRANSIT =====")

        move(
            "transit",
            plan["transit"]["joint_trajectory"],
            open_raw,s.robot_state
        )

        print("\n===== 05. APPROACH =====")

        s = scene()

        actual,_ = hardware(grip=open_raw)

        old = plan["approach"]["joint_trajectory"]

        ix = [old["joint_names"].index(n) for n in ARM]

        old_start = np.array(
            old["points"][0]["positions"]
        )[ix]

        old_end = np.array(
            old["points"][-1]["positions"]
        )[ix]

        require(
            np.max(np.abs(actual-old_start))<=.05,
            "PREGRASP MISMATCH"
        )

        target_xyz = np.array(plan["grasp_xyz_m"])

        require(
            np.linalg.norm(
                xyz(fk(s.robot_state,actual,open_raw))-target_xyz
            )<=.035,
            "APPROACH TOO FAR"
        )

        req = GetCartesianPath.Request()

        req.header.frame_id = "world"
        req.start_state = state_at(
            s.robot_state,actual,open_raw
        )

        req.group_name = "arm"
        req.link_name = "end_effector_link"

        req.waypoints = [
            fk(s.robot_state,old_end,open_raw)
        ]

        req.max_step = .002
        req.jump_threshold = 1.5
        req.avoid_collisions = True

        res = call(
            GetCartesianPath,
            "/compute_cartesian_path",req,15
        )

        require(
            res.error_code.val==1 and res.fraction>=.999,
            "APPROACH PLANNING FAILED"
        )

        approach = message_to_ordereddict(
            res.solution.joint_trajectory
        )

        ix = [approach["joint_names"].index(n) for n in ARM]

        end = np.array(
            approach["points"][-1]["positions"]
        )[ix]

        require(
            np.max(np.abs(end-old_end))<=.1,
            "UNEXPECTED IK BRANCH"
        )

        require(
            np.linalg.norm(
                xyz(fk(s.robot_state,end,open_raw))-target_xyz
            )<=.003,
            "APPROACH TARGET MISMATCH"
        )

        move(
            "approach",
            approach,open_raw,s.robot_state,target_xyz
        )

        print("\n===== 06. CLOSE GRIPPER =====")

        peer_grip(False,at_object=True)

        q,raw = hardware()

        require(
            RAW_MIN<=raw<=RAW_MAX,
            "CHECK GRIPPER CONTACT"
        )

        print("GRIPPER RAW =",raw)

        mode = input(
            "CARRY if securely held, EMPTY if empty, otherwise STOP: "
        ).strip().upper()

        require(mode in ("CARRY","EMPTY"),
                "STOPPED AT GRASP POSITION")

        finish_return(mode)

    finally:

        if handle is not None:

            try:
                wait(handle.cancel_goal_async(),2)
                print("CANCEL REQUEST SENT")

            except Exception:
                print("CANCEL NOT VERIFIED")
                print("USE PHYSICAL SAFETY STOP")

        node.destroy_node()
        rclpy.try_shutdown()


if __name__=="__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--check",action="store_true")
    parser.add_argument("--gripper-test",action="store_true")
    parser.add_argument("--release",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--resume-transit",action="store_true")
    parser.add_argument("--resume-return",action="store_true")
    parser.add_argument("--home-only",action="store_true")
    parser.add_argument("--lift-only",action="store_true")

    parser.add_argument(
        "--approach-only", action="store_true"
    )

    args = parser.parse_args()

    assert args.approach_only
    assert not any(
        v for k,v in vars(args).items()
        if k != "approach_only"
    )

    try:

        require(
            ROOT==(Path.home()/"openmanipulator-x-dynamic-grasp-v1/peer").resolve(),
            "WRONG PROJECT"
        )

        require(
            os.environ.get("ROS_DOMAIN_ID")=="201",
            "WRONG ROS DOMAIN"
        )

        with open(ROOT/".auto_task.lock","a") as lock:

            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX|fcntl.LOCK_NB
            )

            install()

            if args.check:
                print("AUTO TASK INSTALL CHECK = PASS")
                print("MOTION REQUESTS = 0")
            else:
                task(args)

    except (Exception,KeyboardInterrupt) as e:

        print(
            "AUTO TASK STOPPED:",
            type(e).__name__,str(e)
        )

        print("NO AUTOMATIC RETRY")

        sys.exit(1)
