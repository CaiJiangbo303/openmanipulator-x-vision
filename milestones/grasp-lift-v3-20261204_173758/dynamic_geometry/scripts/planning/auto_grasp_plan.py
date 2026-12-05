import copy
import json
import math
from pathlib import Path

import cv2
import numpy as np
import rclpy

from rclpy.node import Node
from geometry_msgs.msg import Pose
from trajectory_msgs.msg import JointTrajectoryPoint
from moveit_msgs.msg import OrientationConstraint
from dynamixel_interfaces.srv import GetDataFromDxl

from shape_msgs.msg import SolidPrimitive

from moveit_msgs.msg import (
    RobotState,
    Constraints,
    JointConstraint,
    PlanningScene,
    PlanningSceneComponents,
    CollisionObject
)

from moveit_msgs.srv import (
    GetPlanningScene,
    ApplyPlanningScene,
    GetPositionIK,
    GetPositionFK,
    GetStateValidity,
    GetMotionPlan,
    GetCartesianPath
)

from rosidl_runtime_py.convert import message_to_ordereddict

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(ROOT))
from gripper_peer import *

target = json.loads(
    (ROOT/"targets/grasp_target.json").read_text()
)

output = ROOT/"plans/auto_grasp_plan.json"
output.unlink(missing_ok=True)

ARM = ["joint1", "joint2", "joint3", "joint4"]
TIP = "end_effector_link"

LIMITS = np.array([
    [-math.pi, math.pi],
    [-1.5, 1.5],
    [-1.5, 1.4],
    [-1.7, 1.97]
])

rclpy.init()
node = Node("fixed_moveit_grasp_planner")

clients = {}

def call(service, name, request):

    if name not in clients:
        clients[name] = node.create_client(service, name)

    client = clients[name]

    assert client.wait_for_service(timeout_sec=5.0), name

    future = client.call_async(request)

    rclpy.spin_until_future_complete(
        node, future, timeout_sec=15.0
    )

    assert future.done(), f"TIMEOUT: {name}"

    return future.result()


def make_pose(xyz, rotation):

    pose = Pose()

    pose.position.x = float(xyz[0])
    pose.position.y = float(xyz[1])
    pose.position.z = float(xyz[2])

    vector = cv2.Rodrigues(
        np.asarray(rotation, dtype=np.float64)
    )[0].ravel()

    angle = np.linalg.norm(vector)

    if angle < 1e-9:
        q = [0., 0., 0., 1.]
    else:
        q = [
            *(vector/angle*np.sin(angle/2)),
            np.cos(angle/2)
        ]

    pose.orientation.x = float(q[0])
    pose.orientation.y = float(q[1])
    pose.orientation.z = float(q[2])
    pose.orientation.w = float(q[3])

    return pose


def add_box(scene, name, size, center, rotation):

    obj = CollisionObject()

    obj.header.frame_id = "world"
    obj.id = name
    obj.operation = CollisionObject.ADD

    primitive = SolidPrimitive()
    primitive.type = SolidPrimitive.BOX
    primitive.dimensions = list(map(float, size))

    obj.primitives = [primitive]

    obj.primitive_poses = [
        make_pose(center, rotation)
    ]

    scene.world.collision_objects.append(obj)


def configure_scene():

    top = np.asarray(target["top_center_m"])
    center = np.asarray(target["object_center_m"])

    normal = np.asarray(target["support_normal"])
    normal /= np.linalg.norm(normal)

    height = float(target["object_height_m"])

    # Local coordinate system of the support plane.
    ex = np.array([1., 0., 0.])
    ex -= normal*np.dot(ex, normal)
    ex /= np.linalg.norm(ex)

    ey = np.cross(normal, ex)

    basis = np.column_stack([ex, ey, normal])

    support_top = top-normal*height

    scene = PlanningScene()
    scene.is_diff = True
    scene.robot_state.is_diff = True

    add_box(
        scene,
        "fixed_support",
        [0.30, 0.30, 0.04],
        support_top-normal*0.02,
        basis
    )

    # Recover the object orientation from the frozen image.
    data = np.load(ROOT/"targets/rgbd_snapshot.npz")

    depth = data["depth"]
    mask = data["mask"]

    valid = (
        (mask > 0) &
        np.isfinite(depth) &
        (depth > 0.10) &
        (depth < 1.5)
    )

    v, u = np.where(valid)

    pixels = np.column_stack([u, v]).astype(np.float64)

    rays = cv2.undistortPoints(
        pixels.reshape(-1,1,2),
        data["K"],
        data["D"] if data["D"].size else None
    ).reshape(-1,2)

    z = depth[v,u]

    camera = np.column_stack([
        rays[:,0]*z,
        rays[:,1]*z,
        z
    ])

    world = camera @ data["R"].T + data["T"]

    local = (world-top) @ basis

    local = local[
        (np.abs(local[:,2]) < 0.008) &
        (np.linalg.norm(local[:,:2], axis=1) < 0.05)
    ]

    assert len(local) >= 100

    rect = cv2.minAreaRect(
        local[:,:2].astype(np.float32)
    )

    angle = math.radians(rect[2])

    ox = np.cos(angle)*ex + np.sin(angle)*ey
    oy = np.cross(normal, ox)

    rotation = np.column_stack([ox, oy, normal])

    add_box(
        scene,
        "fixed_blue_block",
        [0.04, 0.04, height],
        center,
        rotation
    )

    req = ApplyPlanningScene.Request()
    req.scene = scene

    result = call(
        ApplyPlanningScene,
        "/apply_planning_scene",
        req
    )

    assert result.success

    print("SUPPORT COLLISION MODEL = ADDED")
    print("OBJECT COLLISION MODEL = ADDED")


def current_state():

    req = GetPlanningScene.Request()

    req.components.components = (
        PlanningSceneComponents.ROBOT_STATE
    )

    response = call(
        GetPlanningScene,
        "/get_planning_scene",
        req
    )

    state = response.scene.robot_state

    values = dict(zip(
        state.joint_state.name,
        state.joint_state.position
    ))

    print("CURRENT ARM =", [values[n] for n in ARM])

    raw = []

    for id in range(11,16):

        def read(item):
            req = GetDataFromDxl.Request()
            req.id = id
            req.item_name = item
            req.timeout_sec = 0.2

            res = call(
                GetDataFromDxl,
                "/dynamixel_hardware_interface/get_dxl_data",
                req
            )

            assert res.result, (id, item)
            return res.item_data

        assert read("Torque Enable") == 1
        assert read("Hardware Error Status") == 0

        raw.append(read("Present Position"))

        if id == 15:
            assert read("Goal Current") == 50
            assert 0 <= read("Bus Watchdog") <= 127

    real_q = (np.array(raw[:4])-2048)*2*np.pi/4096
    scene_q = np.array([values[n] for n in ARM])

    assert np.max(np.abs(real_q-scene_q)) <= 0.008
    assert abs(raw[4]-OPEN_RAW) <= OPEN_TOL, "GRIPPER NOT OPEN"

    print("REAL HARDWARE = PASS")
    print("GRIPPER RAW =", raw[4])

    # Planning assumption: nominal 50 mm physical opening.
    # This is NOT a gripper motion command.
    values["gripper_left_joint"] = joint_from_raw(raw[4])
    values["gripper_right_joint"] = joint_from_raw(raw[4])

    state.joint_state.name = list(values)
    state.joint_state.position = list(values.values())

    return state


def with_arm(state, q):

    result = copy.deepcopy(state)

    values = dict(zip(
        result.joint_state.name,
        result.joint_state.position
    ))

    values.update(zip(ARM, map(float, q)))

    result.joint_state.name = list(values)
    result.joint_state.position = list(values.values())

    return result


def arm_values(state):

    values = dict(zip(
        state.joint_state.name,
        state.joint_state.position
    ))

    return np.array([values[n] for n in ARM])


def valid(state):

    req = GetStateValidity.Request()
    req.group_name = ""
    req.robot_state = state

    result = call(
        GetStateValidity,
        "/check_state_validity",
        req
    )

    return result.valid


def fk(state):

    req = GetPositionFK.Request()

    req.header.frame_id = "world"
    req.fk_link_names = [TIP]
    req.robot_state = state

    result = call(
        GetPositionFK,
        "/compute_fk",
        req
    )

    assert result.error_code.val == 1

    return result.pose_stamped[0].pose


def xyz_of(pose):

    p = pose.position

    return np.array([p.x, p.y, p.z])


def ik_seeds(xyz):

    # Analytical seeds matching the inverted 4-DOF model.
    # MoveIt performs the final IK and collision validation.

    x, y, z = xyz

    radial = np.hypot(x-0.012, y)

    q1 = -np.arctan2(y, x-0.012)

    l1 = np.hypot(0.024, 0.128)
    l2 = 0.124

    alpha = np.arctan2(0.128, 0.024)

    for degrees in (0, 5, -5, 10, -10, 15, -15, 20, -20):

        pitch = math.radians(degrees)

        wx = radial-0.126*np.cos(pitch)

        wz = (
            -z-0.0765+0.126*np.sin(pitch)
        )

        d = (
            wx*wx+wz*wz-l1*l1-l2*l2
        )/(2*l1*l2)

        if abs(d) > 1:
            continue

        for delta in (
            np.arccos(d),
            -np.arccos(d)
        ):

            first = (
                np.arctan2(wz, wx)
                - np.arctan2(
                    l2*np.sin(delta),
                    l1+l2*np.cos(delta)
                )
            )

            q2 = alpha-first
            q3 = -alpha-delta
            q4 = pitch-q2-q3

            q = np.array([q1,q2,q3,q4])

            if np.all(q > LIMITS[:,0]) and \
               np.all(q < LIMITS[:,1]):
                yield q


def solve_ik(xyz, state, seed):

    req = GetPositionIK.Request()

    req.ik_request.group_name = "arm"
    req.ik_request.ik_link_name = TIP

    req.ik_request.robot_state = with_arm(
        state, seed
    )

    pose = fk(req.ik_request.robot_state)

    pose.position.x = float(xyz[0])
    pose.position.y = float(xyz[1])
    pose.position.z = float(xyz[2])

    req.ik_request.pose_stamped.header.frame_id = "world"
    req.ik_request.pose_stamped.pose = pose

    req.ik_request.avoid_collisions = True

    req.ik_request.timeout.nanosec = 200000000

    response = call(
        GetPositionIK,
        "/compute_ik",
        req
    )

    if response.error_code.val != 1:
        return None

    result = with_arm(
        state, arm_values(response.solution)
    )

    error = np.linalg.norm(
        xyz_of(fk(result))-xyz
    )

    if error > 0.003 or not valid(result):
        return None

    return result


def plan_transit(start, goal):

    req = GetMotionPlan.Request()
    motion = req.motion_plan_request

    motion.group_name = "arm"
    motion.pipeline_id = "ompl"

    motion.planner_id = "RRTConnectkConfigDefault"

    motion.start_state = start
    motion.allowed_planning_time = 5.0
    motion.num_planning_attempts = 3

    motion.max_velocity_scaling_factor = 0.06
    motion.max_acceleration_scaling_factor = 0.03

    constraints = Constraints()

    for name, angle in zip(ARM, arm_values(goal)):

        jc = JointConstraint()

        jc.joint_name = name
        jc.position = float(angle)
        jc.tolerance_above = 0.001
        jc.tolerance_below = 0.001
        jc.weight = 1.0

        constraints.joint_constraints.append(jc)

    motion.goal_constraints = [constraints]

    orientation = OrientationConstraint()

    orientation.header.frame_id = "world"
    orientation.link_name = TIP
    orientation.orientation = fk(start).orientation

    orientation.absolute_x_axis_tolerance = 0.40
    orientation.absolute_y_axis_tolerance = 0.65
    orientation.absolute_z_axis_tolerance = 0.45

    orientation.parameterization = 1
    orientation.weight = 1.0

    for compact in (True, False):

        motion.path_constraints.orientation_constraints = (
            [orientation] if compact else []
        )

        response = call(
            GetMotionPlan,
            "/plan_kinematic_path",
            req
        ).motion_plan_response

        print("OMPL CODE =", response.error_code.val)

        if response.error_code.val != 1:
            continue

        trajectory = response.trajectory

        points = trajectory.joint_trajectory.points

        if not points:
            continue

        positions = np.array([
            p.positions for p in points
        ])

        names = trajectory.joint_trajectory.joint_names

        indices = [
            names.index(n)
            for n in ARM[1:]
        ]

        pitch = np.degrees(
            positions[:,indices].sum(axis=1)
        )

        print("TRANSIT PITCH RANGE DEG =",
              [float(pitch.min()), float(pitch.max())])

        if np.max(np.abs(pitch)) > 45:
            print("EXCESSIVE DETOUR: TRY NEXT PLAN")
            continue

        return trajectory

    return None


def final_state(start, trajectory):

    joint = trajectory.joint_trajectory

    values = dict(zip(
        joint.joint_names,
        joint.points[-1].positions
    ))

    return with_arm(
        start, [values[n] for n in ARM]
    )


def plan_approach(start, goal):

    req = GetCartesianPath.Request()

    req.header.frame_id = "world"
    req.start_state = start
    req.group_name = "arm"
    req.link_name = TIP

    req.waypoints = [fk(goal)]

    req.max_step = 0.002
    req.jump_threshold = 1.5
    req.avoid_collisions = True

    response = call(
        GetCartesianPath,
        "/compute_cartesian_path",
        req
    )

    print("CARTESIAN FRACTION =", response.fraction)

    if response.error_code.val != 1:
        return None

    if response.fraction < 0.999:
        return None

    trajectory = response.solution

    if not trajectory.joint_trajectory.points:
        return None

    end = final_state(start, trajectory)

    error = np.linalg.norm(
        xyz_of(fk(end))-xyz_of(fk(goal))
    )

    print("APPROACH END ERROR MM =", error*1000)

    if error > 0.003:
        return None

    return trajectory


def prepare_execution(trajectory, state, label):

    joint = trajectory.joint_trajectory

    names = joint.joint_names

    assert set(names) == set(ARM)

    q = np.array([
        p.positions for p in joint.points
    ])

    t = np.array([
        p.time_from_start.sec
        + p.time_from_start.nanosec/1e9
        for p in joint.points
    ])

    assert len(q) >= 2
    assert np.all(np.isfinite(q))
    assert np.all(np.diff(t) > 0)

    MAX_SPEED = 0.025
    MAX_STEP = 0.003

    dense_q = [q[0].copy()]
    dense_t = [0.5]

    elapsed = 0.5

    for i in range(1,len(q)):

        delta = q[i]-q[i-1]

        distance = np.max(np.abs(delta))

        count = max(
            1, int(np.ceil(distance/MAX_STEP))
        )

        duration = max(
            t[i]-t[i-1],
            distance/MAX_SPEED,
            count*0.05
        )

        for k in range(1,count+1):

            fraction = k/count

            dense_q.append(
                q[i-1]+delta*fraction
            )

            dense_t.append(
                elapsed+duration*fraction
            )

        elapsed += duration

    dense_q = np.asarray(dense_q)
    dense_t = np.asarray(dense_t)

    speed = np.max(
        np.abs(np.diff(dense_q,axis=0))
        / np.diff(dense_t)[:,None]
    )

    assert speed <= MAX_SPEED+1e-8

    order = [names.index(n) for n in ARM]

    print("\n===== VALIDATING", label, "=====")
    print("DENSE POINTS =", len(dense_q))
    print("DURATION SEC =", dense_t[-1])
    print("MAX SPEED RAD/S =", speed)

    for i, position in enumerate(dense_q):

        s = with_arm(state,position[order])

        if not valid(s):
            print("COLLISION AT POINT =", i)
            return None

        if i % 200 == 0:
            print("CHECKED =", i)

    result = copy.deepcopy(trajectory)

    result.joint_trajectory.points = []

    for position, stamp in zip(dense_q,dense_t):

        point = JointTrajectoryPoint()

        point.positions = position.tolist()

        ns = round(float(stamp)*1e9)

        point.time_from_start.sec = ns//1000000000
        point.time_from_start.nanosec = ns%1000000000

        result.joint_trajectory.points.append(point)

    print(label, "DENSE COLLISION CHECK = PASS")

    return trajectory


try:

    configure_scene()

    start = current_state()

    assert valid(start), "START STATE INVALID"

    result = None

    for offset in (0, 10, 15):

        grasp = np.array(target["grasp_xyz_m"])
        pre = np.array(target["pregrasp_xyz_m"])

        grasp[2] += offset/1000
        pre[2] += offset/1000

        print("\n===== GRASP CANDIDATE =====")
        print("HEIGHT OFFSET MM =", offset)
        print("GRASP MM =", grasp*1000)
        print("PREGRASP MM =", pre*1000)

        for seed in ik_seeds(grasp):

            goal = solve_ik(grasp, start, seed)

            if goal is None:
                continue

            pre_goal = solve_ik(
                pre, start, arm_values(goal)
            )

            if pre_goal is None:
                continue

            print("PREGRASP IK = PASS")
            print("GRASP IK = PASS")

            transit = plan_transit(start, pre_goal)

            if transit is None:
                print("OMPL TRANSIT = FAILED")
                continue

            print("OMPL TRANSIT = PASS")

            approach = plan_approach(
                final_state(start, transit),
                goal
            )

            if approach is None:
                continue

            transit = prepare_execution(
                transit, start, "TRANSIT"
            )

            if transit is None:
                continue

            approach_start = final_state(
                start, transit
            )

            approach = prepare_execution(
                approach, approach_start, "APPROACH"
            )

            if approach is None:
                continue

            approach_end = final_state(
                approach_start, approach
            )

            print("FINAL GRASP Q =", arm_values(approach_end))

            result = {
                "source": "MoveIt 2",
                "max_execution_speed_rad_s": 0.025,
                "target_timestamp": target["source_timestamp"],
                "height_offset_mm": offset,
                "grasp_xyz_m": grasp.tolist(),
                "pregrasp_xyz_m": pre.tolist(),
                "start_q": arm_values(start).tolist(),
                "pregrasp_q": arm_values(approach_start).tolist(),
                "grasp_q": arm_values(approach_end).tolist(),
                "transit": message_to_ordereddict(transit),
                "approach": message_to_ordereddict(approach),
                "assumed_gripper_width_mm": 1000*(.042+2*start.joint_state.position[list(start.joint_state.name).index("gripper_left_joint")]),
                "execution_authorized": False
            }

            print("TRANSIT POINTS =",
                  len(transit.joint_trajectory.points))

            print("APPROACH POINTS =",
                  len(approach.joint_trajectory.points))

            break

        if result is not None:
            break

    assert result is not None, "NO FEASIBLE GRASP PLAN"

    output.write_text(
        json.dumps(result, indent=2)
    )

    print("\n===== FINAL RESULT =====")
    print("PLAN SAVED =", output)
    print("MOVEIT GRASP PLANNING = PASS")

finally:

    print("NEW CAMERA FRAMES USED = 0")
    print("EXECUTION AUTHORIZED = NO")
    print("MOTION REQUESTS = 0")

    node.destroy_node()
    rclpy.try_shutdown()
