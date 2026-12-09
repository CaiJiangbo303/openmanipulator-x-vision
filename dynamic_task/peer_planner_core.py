
import copy
import math
import numpy as np

from trajectory_msgs.msg import JointTrajectoryPoint

from moveit_msgs.msg import (
    Constraints,
    JointConstraint,
    OrientationConstraint
)

from moveit_msgs.srv import (
    GetPositionIK,
    GetPositionFK,
    GetStateValidity,
    GetMotionPlan,
    GetCartesianPath
)



ARM = ['joint1', 'joint2', 'joint3', 'joint4']
TIP = 'end_effector_link'
LIMITS = np.array([[-math.pi, math.pi], [-1.5, 1.5], [-1.5, 1.4], [-1.7, 1.97]])

def with_arm(state, q):
    result = copy.deepcopy(state)
    values = dict(zip(result.joint_state.name, result.joint_state.position))
    values.update(zip(ARM, map(float, q)))
    result.joint_state.name = list(values)
    result.joint_state.position = list(values.values())
    return result

def arm_values(state):
    values = dict(zip(state.joint_state.name, state.joint_state.position))
    return np.array([values[n] for n in ARM])

def valid(state):
    req = GetStateValidity.Request()
    req.group_name = ''
    req.robot_state = state
    result = call(GetStateValidity, '/check_state_validity', req)
    return result.valid

def fk(state):
    req = GetPositionFK.Request()
    req.header.frame_id = 'world'
    req.fk_link_names = [TIP]
    req.robot_state = state
    result = call(GetPositionFK, '/compute_fk', req)
    assert result.error_code.val == 1
    return result.pose_stamped[0].pose

def xyz_of(pose):
    p = pose.position
    return np.array([p.x, p.y, p.z])

def ik_seeds(xyz):
    (x, y, z) = xyz
    radial = np.hypot(x - 0.012, y)
    q1 = -np.arctan2(y, x - 0.012)
    l1 = np.hypot(0.024, 0.128)
    l2 = 0.124
    alpha = np.arctan2(0.128, 0.024)
    for degrees in (0, 5, -5, 10, -10, 15, -15, 20, -20):
        pitch = math.radians(degrees)
        wx = radial - 0.126 * np.cos(pitch)
        wz = -z - 0.0765 + 0.126 * np.sin(pitch)
        d = (wx * wx + wz * wz - l1 * l1 - l2 * l2) / (2 * l1 * l2)
        if abs(d) > 1:
            continue
        for delta in (np.arccos(d), -np.arccos(d)):
            first = np.arctan2(wz, wx) - np.arctan2(l2 * np.sin(delta), l1 + l2 * np.cos(delta))
            q2 = alpha - first
            q3 = -alpha - delta
            q4 = pitch - q2 - q3
            q = np.array([q1, q2, q3, q4])
            if np.all(q > LIMITS[:, 0]) and np.all(q < LIMITS[:, 1]):
                yield q

def solve_ik(xyz, state, seed):
    req = GetPositionIK.Request()
    req.ik_request.group_name = 'arm'
    req.ik_request.ik_link_name = TIP
    req.ik_request.robot_state = with_arm(state, seed)
    pose = fk(req.ik_request.robot_state)
    pose.position.x = float(xyz[0])
    pose.position.y = float(xyz[1])
    pose.position.z = float(xyz[2])
    req.ik_request.pose_stamped.header.frame_id = 'world'
    req.ik_request.pose_stamped.pose = pose
    req.ik_request.avoid_collisions = True
    req.ik_request.timeout.nanosec = 200000000
    response = call(GetPositionIK, '/compute_ik', req)
    if response.error_code.val != 1:
        return None
    result = with_arm(state, arm_values(response.solution))
    error = np.linalg.norm(xyz_of(fk(result)) - xyz)
    if error > 0.003 or not valid(result):
        return None
    return result

def plan_transit(start, goal):
    req = GetMotionPlan.Request()
    motion = req.motion_plan_request
    motion.group_name = 'arm'
    motion.pipeline_id = 'ompl'
    motion.planner_id = 'RRTConnectkConfigDefault'
    motion.start_state = start
    motion.allowed_planning_time = 5.0
    motion.num_planning_attempts = 3
    motion.max_velocity_scaling_factor = 0.06
    motion.max_acceleration_scaling_factor = 0.03
    constraints = Constraints()
    for (name, angle) in zip(ARM, arm_values(goal)):
        jc = JointConstraint()
        jc.joint_name = name
        jc.position = float(angle)
        jc.tolerance_above = 0.001
        jc.tolerance_below = 0.001
        jc.weight = 1.0
        constraints.joint_constraints.append(jc)
    motion.goal_constraints = [constraints]
    orientation = OrientationConstraint()
    orientation.header.frame_id = 'world'
    orientation.link_name = TIP
    orientation.orientation = fk(start).orientation
    orientation.absolute_x_axis_tolerance = 0.4
    orientation.absolute_y_axis_tolerance = 0.65
    orientation.absolute_z_axis_tolerance = 0.45
    orientation.parameterization = 1
    orientation.weight = 1.0
    for compact in (True, False):
        motion.path_constraints.orientation_constraints = [orientation] if compact else []
        response = call(GetMotionPlan, '/plan_kinematic_path', req).motion_plan_response
        print('OMPL CODE =', response.error_code.val)
        if response.error_code.val != 1:
            continue
        trajectory = response.trajectory
        points = trajectory.joint_trajectory.points
        if not points:
            continue
        positions = np.array([p.positions for p in points])
        names = trajectory.joint_trajectory.joint_names
        indices = [names.index(n) for n in ARM[1:]]
        pitch = np.degrees(positions[:, indices].sum(axis=1))
        print('TRANSIT PITCH RANGE DEG =', [float(pitch.min()), float(pitch.max())])
        if np.max(np.abs(pitch)) > 45:
            print('EXCESSIVE DETOUR: TRY NEXT PLAN')
            continue
        return trajectory
    return None

def final_state(start, trajectory):
    joint = trajectory.joint_trajectory
    values = dict(zip(joint.joint_names, joint.points[-1].positions))
    return with_arm(start, [values[n] for n in ARM])

def plan_approach(start, goal):
    req = GetCartesianPath.Request()
    req.header.frame_id = 'world'
    req.start_state = start
    req.group_name = 'arm'
    req.link_name = TIP
    req.waypoints = [fk(goal)]
    req.max_step = 0.002
    req.jump_threshold = 1.5
    req.avoid_collisions = True
    response = call(GetCartesianPath, '/compute_cartesian_path', req)
    print('CARTESIAN FRACTION =', response.fraction)
    if response.error_code.val != 1:
        return None
    if response.fraction < 0.999:
        return None
    trajectory = response.solution
    if not trajectory.joint_trajectory.points:
        return None
    end = final_state(start, trajectory)
    error = np.linalg.norm(xyz_of(fk(end)) - xyz_of(fk(goal)))
    print('APPROACH END ERROR MM =', error * 1000)
    if error > 0.003:
        return None
    return trajectory

def prepare_execution(trajectory, state, label):
    joint = trajectory.joint_trajectory
    names = joint.joint_names
    assert set(names) == set(ARM)
    q = np.array([p.positions for p in joint.points])
    t = np.array([p.time_from_start.sec + p.time_from_start.nanosec / 1000000000.0 for p in joint.points])
    assert len(q) >= 2
    assert np.all(np.isfinite(q))
    assert np.all(np.diff(t) > 0)
    MAX_SPEED = 0.025
    MAX_STEP = 0.003
    dense_q = [q[0].copy()]
    dense_t = [0.5]
    elapsed = 0.5
    for i in range(1, len(q)):
        delta = q[i] - q[i - 1]
        distance = np.max(np.abs(delta))
        count = max(1, int(np.ceil(distance / MAX_STEP)))
        duration = max(t[i] - t[i - 1], distance / MAX_SPEED, count * 0.05)
        for k in range(1, count + 1):
            fraction = k / count
            dense_q.append(q[i - 1] + delta * fraction)
            dense_t.append(elapsed + duration * fraction)
        elapsed += duration
    dense_q = np.asarray(dense_q)
    dense_t = np.asarray(dense_t)
    speed = np.max(np.abs(np.diff(dense_q, axis=0)) / np.diff(dense_t)[:, None])
    assert speed <= MAX_SPEED + 1e-08
    order = [names.index(n) for n in ARM]
    print('\n===== VALIDATING', label, '=====')
    print('DENSE POINTS =', len(dense_q))
    print('DURATION SEC =', dense_t[-1])
    print('MAX SPEED RAD/S =', speed)
    for (i, position) in enumerate(dense_q):
        s = with_arm(state, position[order])
        if not valid(s):
            print('COLLISION AT POINT =', i)
            return None
        if i % 200 == 0:
            print('CHECKED =', i)
    result = copy.deepcopy(trajectory)
    result.joint_trajectory.points = []
    for (position, stamp) in zip(dense_q, dense_t):
        point = JointTrajectoryPoint()
        point.positions = position.tolist()
        ns = round(float(stamp) * 1000000000.0)
        point.time_from_start.sec = ns // 1000000000
        point.time_from_start.nanosec = ns % 1000000000
        result.joint_trajectory.points.append(point)
    print(label, 'DENSE COLLISION CHECK = PASS')
    return trajectory