import json
import copy

from moveit_msgs.msg import (
    AttachedCollisionObject,
    CollisionObject,
    PlanningScene
)
from moveit_msgs.srv import ApplyPlanningScene
from pathlib import Path

import numpy as np
import yaml
import rclpy

from rclpy.node import Node
from dynamixel_interfaces.srv import GetDataFromDxl

from moveit_msgs.msg import (
    PlanningSceneComponents,
    Constraints,
    JointConstraint
)

from moveit_msgs.srv import (
    GetPlanningScene,
    GetMotionPlan,
    GetStateValidity
)

from rosidl_runtime_py.convert import message_to_ordereddict

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(ROOT))
from gripper_peer import *

output = ROOT/"plans/auto_return_plan.json"
output.unlink(missing_ok=True)

config = yaml.safe_load(
    (ROOT/"config/home_pose.yaml").read_text()
)["home_pose"]

ARM = config["joint_names"]
home = np.array(config["joint_positions"])

rclpy.init()
node = Node("fixed_grasp_home_planner")

clients = {}

def call(srv, name, req, timeout=10):

    if name not in clients:
        clients[name] = node.create_client(srv, name)

    client = clients[name]

    assert client.wait_for_service(timeout_sec=3), name

    future = client.call_async(req)

    rclpy.spin_until_future_complete(
        node, future, timeout_sec=timeout
    )

    assert future.done(), f"TIMEOUT: {name}"

    return future.result()


def read(id, item):

    req = GetDataFromDxl.Request()

    req.id = id
    req.item_name = item
    req.timeout_sec = 0.2

    result = call(
        GetDataFromDxl,
        "/dynamixel_hardware_interface/get_dxl_data",
        req, 2
    )

    assert result is not None and result.result

    return result.item_data


try:

    print("===== REAL HARDWARE CHECK =====")

    raw = []

    for id in range(11, 16):

        pos = read(id, "Present Position")
        torque = read(id, "Torque Enable")
        error = read(id, "Hardware Error Status")

        print(
            f"ID={id} RAW={pos} "
            f"TORQUE={torque} ERROR={error}"
        )

        assert torque == 1
        assert error == 0

        raw.append(pos)

    print("GRIPPER GOAL CURRENT =", read(15, "Goal Current"))
    print("GRIPPER WATCHDOG =", read(15, "Bus Watchdog"))

    real_q = (
        (np.array(raw[:4])-2048)
        *2*np.pi/4096
    )

    req = GetPlanningScene.Request()

    req.components.components = (
        PlanningSceneComponents.ROBOT_STATE
    )

    assert RAW_MIN <= raw[4] <= RAW_MAX, "GRIPPER OUTSIDE RETURN RANGE"

    req.components.components = (
        PlanningSceneComponents.ROBOT_STATE |
        PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS |
        PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
    )

    scene = call(
        GetPlanningScene,
        "/get_planning_scene",
        req
    ).scene

    print("CARRY = block securely held")
    print("EMPTY = gripper physically empty")
    print("Type CARRY or EMPTY:")

    import os
    mode = os.environ["AUTO_PAYLOAD_MODE"]

    assert mode in ("CARRY", "EMPTY")

    attached = {
        x.object.id
        for x in scene.robot_state.attached_collision_objects
    }

    if mode == "CARRY":

        if "fixed_blue_block" not in attached:

            obj = next(
                x for x in scene.world.collision_objects
                if x.id == "fixed_blue_block"
            )

            payload = AttachedCollisionObject()
            payload.link_name = "end_effector_link"
            payload.object.id = obj.id
            payload.object.header.frame_id = "world"
            payload.object.operation = CollisionObject.ADD

            payload.touch_links = [
                "gripper_left_link",
                "gripper_right_link"
            ]

            remove = CollisionObject()
            remove.id = obj.id
            remove.header.frame_id = "world"
            remove.operation = CollisionObject.REMOVE

            diff = PlanningScene()
            diff.is_diff = True
            diff.robot_state.is_diff = True

            diff.world.collision_objects = []

            diff.robot_state.attached_collision_objects = [
                payload
            ]

            apply = ApplyPlanningScene.Request()
            apply.scene = diff

            assert call(
                ApplyPlanningScene,
                "/apply_planning_scene",
                apply
            ).success

        print("PAYLOAD COLLISION MODEL = ATTACHED")

    else:
        assert not attached, "UNEXPECTED ATTACHED OBJECT"

    state = call(
        GetPlanningScene,
        "/get_planning_scene",
        req
    ).scene.robot_state

    verified = call(
        GetPlanningScene,
        "/get_planning_scene",
        req
    ).scene

    attached_ids = [
        a.object.id
        for a in verified.robot_state.attached_collision_objects
    ]

    world_ids = [
        obj.id
        for obj in verified.world.collision_objects
    ]

    print("ATTACHED OBJECTS =", attached_ids)
    print("WORLD OBJECTS =", world_ids)

    assert "fixed_support" in world_ids

    if mode == "CARRY":

        assert "fixed_blue_block" in attached_ids
        assert "fixed_blue_block" not in world_ids

        print("PAYLOAD ATTACHMENT VERIFIED = PASS")

    # Nominal geometric opening: 38 mm.
    joints = dict(zip(
        state.joint_state.name,
        state.joint_state.position
    ))

    p = joint_from_raw(raw[4])
    joints["gripper_left_joint"] = p
    joints["gripper_right_joint"] = p

    state.joint_state.name = list(joints)
    state.joint_state.position = list(joints.values())

    values = dict(zip(
        state.joint_state.name,
        state.joint_state.position
    ))

    q = np.array([values[n] for n in ARM])

    assert np.max(np.abs(real_q-q)) < 0.015, (
        "MOVEIT AND REAL BUS MISMATCH"
    )

    print("\n===== HOME POSITION =====")
    print("CURRENT Q =", q)
    print("HOME Q =", home)
    print("ERROR DEG =", np.degrees(home-q))

    error = np.max(np.abs(home-q))

    if error <= 0.005:

        print("ALREADY AT HOME = PASS")
        print("RETURN MOTION REQUIRED = NO")

    else:

        check = GetStateValidity.Request()
        check.group_name = ""
        check.robot_state = state

        validity = call(
            GetStateValidity,
            "/check_state_validity",
            check
        )

        for contact in validity.contacts:
            print(
                "COLLISION:",
                contact.contact_body_1,
                contact.contact_body_2
            )

        assert validity.valid, "START STATE INVALID"

        req = GetMotionPlan.Request()

        motion = req.motion_plan_request

        motion.group_name = "arm"
        motion.pipeline_id = "ompl"
        motion.planner_id = "RRTConnectkConfigDefault"

        motion.start_state = state
        motion.allowed_planning_time = 5.0
        motion.num_planning_attempts = 3

        motion.max_velocity_scaling_factor = 0.05
        motion.max_acceleration_scaling_factor = 0.03

        goal = Constraints()

        for name, position in zip(ARM, home):

            jc = JointConstraint()

            jc.joint_name = name
            jc.position = float(position)
            jc.tolerance_above = 0.001
            jc.tolerance_below = 0.001
            jc.weight = 1.0

            goal.joint_constraints.append(jc)

        motion.goal_constraints = [goal]

        response = call(
            GetMotionPlan,
            "/plan_kinematic_path",
            req, 25
        ).motion_plan_response

        print("MOVEIT ERROR CODE =", response.error_code.val)

        assert response.error_code.val == 1

        traj = response.trajectory.joint_trajectory

        assert len(traj.points) >= 2

        t = np.array([
            p.time_from_start.sec
            + p.time_from_start.nanosec/1e9
            for p in traj.points
        ])

        positions = np.array([
            p.positions for p in traj.points
        ])

        assert np.all(np.diff(t) > 0)

        speed = np.abs(
            np.diff(positions, axis=0)
            / np.diff(t)[:,None]
        )

        result = {
            "start_q": q.tolist(),
            "home_q": home.tolist(),
            "trajectory": message_to_ordereddict(
                response.trajectory
            ),
            "payload_mode": mode,
            "gripper_raw": raw[4],
            "execution_authorized": False
        }

        output.write_text(
            json.dumps(result, indent=2)
        )

        print("\n===== HOME PLAN =====")
        print("POINTS =", len(traj.points))
        print("DURATION SEC =", t[-1])
        print("MAX SPEED RAD/S =", speed.max())
        print("JOINT MIN =", positions.min(axis=0))
        print("JOINT MAX =", positions.max(axis=0))
        print("HOME PLAN SAVED =", output)
        print("HOME PLANNING = PASS")

finally:

    node.destroy_node()
    rclpy.try_shutdown()

    print("NEW CAMERA FRAMES USED = 0")
    print("MOTION REQUESTS = 0")
