"""ROS task adapter: explicit plan/execute services, no startup motion.

Only the worker thread waits for services/actions; the executor remains available
for telemetry, cancellation and responses. Hardware bringup is outside this node.
"""
import hashlib
import json
import os
from pathlib import Path as FilePath
import signal
import threading
import time
import xml.etree.ElementTree as ET

from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory, GripperCommand
from control_msgs.msg import JointTolerance
from controller_manager_msgs.srv import ListControllers
from geometry_msgs.msg import Pose
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, Constraints, JointConstraint, PlanningSceneComponents, RobotState
from moveit_msgs.srv import GetMotionPlan, GetPlanningScene, GetStateValidity
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from rclpy.duration import Duration
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
from rosidl_runtime_py.convert import message_to_ordereddict
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import String
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectoryPoint
import yaml

from .geometry import Cube, finite, from_pose, inverse, load_config, pose_dict, pose_error
from .kinematics import Arm, HIGH, LOW, NAMES, verify_description
from .planning import Path, PathChecker, candidates, retime
from .policy import Runner, TargetGate, check_drift, only_support_contacts


def ros_pose(matrix):
    d = pose_dict(matrix)
    p = Pose()
    p.position.x, p.position.y, p.position.z = d['position_m']
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = d['quaternion_xyzw']
    return p


def scene_digest(scene):
    # Ignore publication times, preserve actual geometry, ACM and fixed frames.
    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items() if k != 'stamp'}
        if isinstance(obj, (list, tuple)):
            return [clean(v) for v in obj]
        return obj
    data = [message_to_ordereddict(scene.world), message_to_ordereddict(scene.allowed_collision_matrix),
            [message_to_ordereddict(v) for v in scene.fixed_frame_transforms],
            [message_to_ordereddict(v) for v in scene.robot_state.attached_collision_objects]]
    return hashlib.sha256(json.dumps(clean(data), sort_keys=True).encode()).hexdigest()


class GraspTask(Node):
    def __init__(self, **kwargs):
        super().__init__('grasp_task', **kwargs)
        for name, value in [('config', ''), ('mesh_dir', ''), ('handeye_profile', ''), ('enable_execution', False), ('simulation_execution', False)]:
            self.declare_parameter(name, value)
        self.simulation = self.get_parameter('simulation_execution').value is True
        if self.simulation and (not self.get_parameter('use_sim_time').value or os.environ.get('ROS_DOMAIN_ID') != '86'):
            raise ValueError('Simulation execution requires use_sim_time=true and isolated ROS_DOMAIN_ID=86')
        self.simulation_description_ok = False
        self.c = load_config(self.get_parameter('config').value)
        self.enabled = self.get_parameter('enable_execution').value is True
        mesh_dir = self.get_parameter('mesh_dir').value or str(FilePath(get_package_share_directory('open_manipulator_x_description'))/'meshes')
        self.arm = Arm(self.c['planning']['tcp_offset_tool_m'], mesh_dir)
        self.target = TargetGate(self.c)
        self.profile_path = self.get_parameter('handeye_profile').value
        self.busy, self.joint_lock = threading.Lock(), threading.RLock()
        self.plan_lock = threading.Lock()
        self.cancel = threading.Event()
        self.joints, self.joint_ns, self.joint_received = None, 0, 0.
        self.description_ok, self.description_hash = False, ''
        self.plan, self.worker = None, None
        self.goal, self.result_future, self.pending_send = None, None, None
        self.scene_checked_at = 0.
        self.held_transform = None
        self.cb = ReentrantCallbackGroup()
        self.telemetry_cb = MutuallyExclusiveCallbackGroup()
        self.publisher = self.create_publisher(String, '/grasp/status', 10)
        self.preview = self.create_publisher(String, '/grasp/plan', 1)
        self.create_subscription(String, self.c['target_topic'], self.on_target, 10, callback_group=self.telemetry_cb)
        self.create_subscription(JointState, self.c['joint_topic'], self.on_joints, qos_profile_sensor_data, callback_group=self.telemetry_cb)
        self.create_subscription(String, '/robot_description', self.on_description,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL), callback_group=self.telemetry_cb)
        self.validity = self.create_client(GetStateValidity, '/check_state_validity', callback_group=self.cb)
        self.motion = self.create_client(GetMotionPlan, '/plan_kinematic_path', callback_group=self.cb)
        self.scene = self.create_client(GetPlanningScene, '/get_planning_scene', callback_group=self.cb)
        self.controllers = self.create_client(ListControllers, '/controller_manager/list_controllers', callback_group=self.cb)
        self.gripper_params = self.create_client(GetParameters, '/gripper_controller/get_parameters', callback_group=self.cb)
        self.arm_action = ActionClient(self, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory', callback_group=self.cb)
        self.gripper_action = ActionClient(self, GripperCommand, '/gripper_controller/gripper_cmd', callback_group=self.cb)
        self.runner = Runner(self)
        for name, job in [('plan', self.make_plan), ('align', self.align), ('execute', self.execute)]:
            self.create_service(Trigger, '/grasp/'+name, self.job_callback(job), callback_group=self.cb)
        self.create_service(Trigger, '/grasp/cancel', self.on_cancel, callback_group=self.cb)
        self.status('IDLE', 'Observation/plan only' if not self.enabled else 'Execution enabled; awaiting explicit request')

    def destroy_node(self):
        # Action clients own waitable entities beyond ordinary Node clients.
        # Destroy them explicitly before the node/context to release DDS names.
        self.arm_action.destroy()
        self.gripper_action.destroy()
        return super().destroy_node()

    def status(self, state, reason=''):
        self.publisher.publish(String(data=json.dumps({'schema_version': 1, 'state': state, 'reason': reason,
                                                      'stamp_ns': self.get_clock().now().nanoseconds}, allow_nan=False)))
        self.get_logger().info(state+(': '+reason if reason else ''))

    def on_description(self, msg):
        self.description_ok = False
        self.simulation_description_ok = False
        try:
            verify_description(msg.data)
            plugins = [p.text for p in ET.fromstring(msg.data).findall('ros2_control/hardware/plugin')]
            self.simulation_description_ok = len(plugins) == 1 and plugins[0] in {
                'gz_ros2_control/GazeboSimSystem', 'manipulator_x_gz_control/ConfiguredGazeboSimSystem'}
            if self.simulation and not self.simulation_description_ok:
                raise ValueError('Simulation context requires a Gazebo hardware plugin')
            self.description_hash = hashlib.sha256(msg.data.encode()).hexdigest()
            self.description_ok = True
        except Exception as exc:
            self.get_logger().error('Robot description rejected: '+str(exc))

    def on_target(self, msg):
        try:
            data = json.loads(msg.data)
        except Exception as exc:
            # Invalid parse must revoke the previous observation too.
            with self.target.lock:
                self.target.data = None
                self.target.reason = 'Malformed target JSON: '+str(exc)
            return
        try:
            self.target.update(data, self.get_clock().now().nanoseconds)
        except Exception as exc:
            with self.target.lock:
                self.target.reason = str(exc)

    def on_joints(self, msg):
        with self.joint_lock:
            stamp = Time.from_msg(msg.header.stamp).nanoseconds
            if stamp <= self.joint_ns:
                return  # do not replace fresh feedback with a delayed sample
            self.joints = None
            try:
                if len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
                    raise ValueError('Malformed joint state')
                values = dict(zip(msg.name, finite(msg.position)))
                if not all(name in values for name in NAMES+['gripper_left_joint']):
                    raise ValueError('Missing measured joint')
                self.joint_ns, self.joint_received = stamp, time.monotonic()
                velocities = dict(zip(msg.name, finite(msg.velocity))) if len(msg.velocity) == len(msg.name) else None
                self.joints = (values, velocities)
            except Exception:
                pass

    def current(self, stopped=False):
        with self.joint_lock:
            p = self.c['planning']
            if self.simulation:
                # /clock and JointState use independent DDS readers. A new
                # physics-step sample may arrive just before its clock tick.
                # Wait briefly for that tick; do not accept future feedback.
                deadline = time.monotonic()+.02
                ahead = self.joint_ns-self.get_clock().now().nanoseconds
                while 0 < ahead <= 10000000 and time.monotonic() < deadline:
                    time.sleep(.001)
                    ahead = self.joint_ns-self.get_clock().now().nanoseconds
            age = (self.get_clock().now().nanoseconds-self.joint_ns)*1e-9
            if self.joints is None or not 0 <= age <= p['max_joint_age_s'] or time.monotonic()-self.joint_received > p['max_joint_age_s']:
                raise ValueError('No fresh valid joint state')
            values, velocity = self.joints
            q = finite([values[n] for n in NAMES], (4,))
            grip = values['gripper_left_joint']
            if np.any(q < LOW) or np.any(q > HIGH) or not self.c['gripper']['min_joint_m'] <= grip <= self.c['gripper']['max_joint_m']:
                raise ValueError('Measured joints outside verified model limits')
            if stopped and (velocity is None or max(abs(velocity[n]) for n in NAMES) > .02):
                raise ValueError('Arm must have fresh stopped-velocity feedback')
            return q.copy(), float(grip), values.copy()

    def job_callback(self, operation):
        def callback(request, response):
            if not self.busy.acquire(blocking=False):
                response.success, response.message = False, 'Busy; use /grasp/cancel to stop'
                return response
            if self.runner.state in ('HELD_VERIFIED', 'FAILED_HOLD', 'STOP_UNCONFIRMED', 'STOP_UNCONFIRMED_HOLD'):
                self.busy.release()
                response.success, response.message = False, 'Holding/uncertain state; inspect and handle manually before restarting task node'
                return response
            self.cancel.clear()
            def work():
                try:
                    operation()
                except Exception as exc:
                    self.plan = None
                    self.status(self.runner.state if operation in (self.execute, self.align) else 'PLAN_FAILED', str(exc))
                finally:
                    self.busy.release()
            self.worker = threading.Thread(target=work, daemon=True)
            self.worker.start()
            response.success, response.message = True, 'Request accepted; inspect /grasp/status for outcome'
            return response
        return callback

    def on_cancel(self, request, response):
        with self.plan_lock:
            self.cancel.set()
            self.plan = None
        response.success, response.message = True, 'Cancellation requested; terminal action confirmation is reported in /grasp/status'
        return response

    def wait(self, future, timeout, guard=None, cancellable=True):
        done = threading.Event()
        future.add_done_callback(lambda _: done.set())
        deadline = time.monotonic()+timeout
        while not done.wait(.025):
            if cancellable and self.cancel.is_set():
                raise ValueError('Cancelled')
            if time.monotonic() > deadline:
                raise TimeoutError('ROS response timed out')
            if guard is not None:
                guard()
        if cancellable and self.cancel.is_set():
            raise ValueError('Cancelled')
        if guard is not None:
            guard()
        return future.result()

    def call(self, client, request, timeout=5., guard=None):
        if not client.service_is_ready():
            raise ValueError('Required service unavailable: '+client.srv_name)
        return self.wait(client.call_async(request), timeout, guard)

    def read_scene(self, guard=None):
        req = GetPlanningScene.Request()
        req.components.components = (PlanningSceneComponents.WORLD_OBJECT_GEOMETRY | PlanningSceneComponents.OCTOMAP |
                                     PlanningSceneComponents.ALLOWED_COLLISION_MATRIX | PlanningSceneComponents.TRANSFORMS |
                                     PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS)
        scene = self.call(self.scene, req, timeout=1., guard=guard).scene
        if scene.robot_state.attached_collision_objects:
            raise ValueError('Existing attached bodies require an explicit task-specific model')
        return scene_digest(scene)

    def robot_state(self, q, grip, attached=None):
        _, _, values = self.current()
        # JointState broadcasters may include simulator mimic handles or other
        # auxiliary joints. Only the verified URDF chain belongs in MoveIt.
        values = {n: values[n] for n in NAMES+['gripper_left_joint']}
        values.update(zip(NAMES, q))
        values.update(gripper_left_joint=grip, gripper_right_joint=grip)
        state = RobotState()
        state.is_diff = False
        state.joint_state.name = list(values)
        state.joint_state.position = [float(values[n]) for n in values]
        if attached is not None:
            obj = AttachedCollisionObject()
            obj.link_name = 'end_effector_link'
            obj.touch_links = ['gripper_left_link', 'gripper_right_link']
            obj.object.header.frame_id = 'end_effector_link'
            obj.object.id, obj.object.operation = 'grasp_cube_preview', CollisionObject.ADD
            primitive = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[self.c['cube']['side_m']]*3)
            obj.object.primitives = [primitive]
            # attached is relative to contact TCP; MoveIt uses end_effector_link.
            from .geometry import transform
            obj.object.primitive_poses = [ros_pose(transform(translation=self.arm.tcp_offset) @ attached)]
            state.attached_collision_objects = [obj]
        return state

    def remote_check(self, q, grip, attached=None):
        req = GetStateValidity.Request()
        req.robot_state = self.robot_state(q, grip, attached)
        req.group_name = ''  # full robot, including gripper/attached-body collisions
        response = self.call(self.validity, req)
        if response.valid:
            return
        contacts = [(v.contact_body_1, v.contact_body_2, v.depth) for v in response.contacts]
        table = self.c['planning']['table']
        if attached is not None:
            cube = Cube(self.c['cube']).box(self.arm.fk(q) @ attached)
            near_support = abs(cube.vertices()[:, 2].min()-table['top_z']) <= .001
            # Humble GetStateValidity reports all contact pairs (max N^2).
            # This handles intended support contact without disabling the
            # table or accepting collisions with fingers/arm/other objects.
            if only_support_contacts(contacts, table.get('collision_object_id'), near_support,
                                     [v.result for v in response.constraint_result]):
                return
        raise ValueError('MoveIt rejects full robot/scene collision state: '+str(contacts))

    def transit(self, start, end, grip):
        req = GetMotionPlan.Request()
        m = req.motion_plan_request
        m.group_name, m.pipeline_id = 'arm', 'ompl'
        m.num_planning_attempts, m.allowed_planning_time = 3, 4.
        m.max_velocity_scaling_factor, m.max_acceleration_scaling_factor = .05, .05
        m.start_state = self.robot_state(start, grip)
        constraint = Constraints()
        constraint.joint_constraints = [JointConstraint(joint_name=n, position=float(v), tolerance_above=.001, tolerance_below=.001, weight=1.) for n, v in zip(NAMES, end)]
        m.goal_constraints = [constraint]
        response = self.call(self.motion, req, 15.).motion_plan_response
        trajectory = response.trajectory.joint_trajectory
        if response.error_code.val != 1 or set(trajectory.joint_names) != set(NAMES) or not trajectory.points:
            raise ValueError('MoveIt could not produce an arm transit path')
        indices = [trajectory.joint_names.index(n) for n in NAMES]
        qs = [finite([point.positions[i] for i in indices], (4,)) for point in trajectory.points]
        if np.max(np.abs(qs[0]-start)) > .005 or np.max(np.abs(qs[-1]-end)) > .002:
            raise ValueError('Planner path start/end differs from request')
        return [start] + qs + [end]

    def check_profile(self, observation):
        if not self.profile_path:
            raise ValueError('An active handeye_profile file is required for planning')
        profile = yaml.safe_load(FilePath(self.profile_path).read_text())
        expected_serial = 'SIMULATED' if self.simulation else '148522070556'
        if self.simulation and profile.get('calibration_type') != 'simulation':
            raise ValueError('Simulation requires an explicitly identified simulation camera profile')
        if profile['status'] != 'active' or profile['parent_frame'] != self.c['world_frame'] or profile['optical_frame'] != self.c['optical_frame'] or profile['camera_serial'] != expected_serial or profile['transform_semantics'] != 'parent_to_optical':
            raise ValueError('Handeye profile does not match the validated bench')
        t = profile['transform']
        expected = from_pose({'position_m': [t['translation'][k] for k in 'xyz'],
                              'quaternion_xyzw': [t['rotation'][k] for k in ['x', 'y', 'z', 'w']]})
        check_drift(expected, from_pose(observation['camera_pose']), .0001, .05)

    def make_plan(self):
        self.plan = None
        self.runner.state = 'PLANNING'
        self.status('PLANNING')
        if not self.description_ok:
            raise ValueError('Missing or incompatible live /robot_description')
        initial = self.target.snapshot(self.get_clock().now().nanoseconds)
        self.check_profile(initial)
        start, current_grip, _ = self.current(stopped=True)
        digest = self.read_scene()
        possible = candidates(self.c, self.arm, from_pose(initial['pose']), start)
        failures = []
        for candidate in possible[:12]:
            try:
                checker = PathChecker(self.c, self.arm, initial)
                g = self.c['gripper']
                contact_grip = (candidate['width_m']-g['gap_at_zero_m'])/g['gap_per_joint']
                if not g['min_joint_m'] <= contact_grip <= g['max_joint_m']:
                    raise ValueError('Contact opening outside calibrated gripper range')
                paths = {
                    'transit': Path('transit', self.transit(start, candidate['pre_q'], g['open_joint_m']), g['open_joint_m']),
                    'descend': Path('descend', candidate['descend'], g['open_joint_m']),
                    'lift': Path('lift', candidate['lift'], contact_grip, True),
                }
                # Opening sweep occurs before transit. Closing occurs only at grasp.
                self.check_gripper_sweep(checker, start, current_grip, g['open_joint_m'], candidate)
                self.check_gripper_sweep(checker, candidate['grasp_q'], g['open_joint_m'], contact_grip, candidate, contact=True)
                timed, count = {}, 0
                for name, path in paths.items():
                    timed[name] = retime(path.joints, self.c)
                    # Check exactly the commanded quintic path as well as original waypoints.
                    sampled = Path(name, [v['q'] for v in timed[name]], path.grip, path.attached)
                    count += checker.check_path(sampled, candidate['grasp_q'], self.remote_check)
                latest = self.target.snapshot(self.get_clock().now().nanoseconds)
                check_drift(from_pose(initial['pose']), from_pose(latest['pose']), self.c['planning']['target_drift_m'], self.c['planning']['target_drift_deg'])
                if self.read_scene() != digest:
                    raise ValueError('Planning scene changed during validation')
                with self.plan_lock:
                    if self.cancel.is_set():
                        raise ValueError('Cancelled')
                    self.plan = {'initial': initial, 'start': start, 'current_grip': current_grip, 'candidate': candidate,
                                 'paths': paths, 'timed': timed, 'scene_digest': digest, 'description_hash': self.description_hash,
                                 'created': time.monotonic(), 'checker': checker, 'contact_grip': contact_grip}
                self.preview.publish(String(data=json.dumps({
                    'schema_version': 1, 'frame_id': self.c['world_frame'], 'source_stamp_ns': initial['stamp_ns'],
                    'pitch_rad': candidate['pitch'], 'grasp_q': candidate['grasp_q'].tolist(), 'checked_samples': count,
                    'minimum_visible_faces': checker.worst_visible, 'execution_enabled': self.enabled,
                    'paths': {name: [{'q': v['q'].tolist(), 't': v['t']} for v in values] for name, values in timed.items()},
                }, allow_nan=False)))
                self.runner.state = 'PLANNED'
                self.status('PLANNED', 'Validated preview ready; no motion sent')
                return
            except (ValueError, TimeoutError) as exc:
                failures.append(str(exc))
                if self.cancel.is_set():
                    raise
        raise ValueError('No safe visible reachable candidate: '+('; '.join(dict.fromkeys(failures)) or 'kinematic/orientation constraints'))

    def check_gripper_sweep(self, checker, q, start, end, candidate, contact=False):
        count = max(2, int(np.ceil(abs(end-start)/.001)))
        for grip in np.linspace(start, end, count+1):
            checker.check(q, float(grip), contact=contact)
            # Intended contact is allowed locally; attached cube conveys finger touch links to MoveIt.
            relative = inverse(self.arm.fk(q)) @ checker.cube_pose if contact else None
            self.remote_check(q, float(grip), relative)

    def guard(self, plan, held=False):
        if self.cancel.is_set():
            raise ValueError('Cancelled')
        q, grip, _ = self.current()
        if not self.description_ok or plan['description_hash'] != self.description_hash:
            raise ValueError('Robot description changed')
        observation = self.target.snapshot(self.get_clock().now().nanoseconds)
        self.check_profile(observation)
        reference = self.arm.fk(q) @ self.held_transform if held else from_pose(plan['initial']['pose'])
        p = self.c['planning']
        check_drift(reference, from_pose(observation['pose']), p['held_tolerance_m'] if held else p['target_drift_m'],
                    p['held_tolerance_deg'] if held else p['target_drift_deg'])
        return observation

    def preflight(self, plan):
        sim_clock = self.get_parameter('use_sim_time').value is True
        if not self.enabled or (sim_clock and not self.simulation):
            raise ValueError('Real execution disabled (requires explicit enable_execution and wall clock)')
        if self.simulation and (not sim_clock or os.environ.get('ROS_DOMAIN_ID') != '86' or not self.simulation_description_ok):
            raise ValueError('Simulation isolation/clock/Gazebo model check failed')
        if not self.c['planning']['measurements_verified'] or not self.c['gripper']['measurements_verified']:
            raise ValueError('TCP/table/workspace/gripper measurements are not verified')
        if time.monotonic()-plan['created'] > self.c['planning']['max_plan_age_s']:
            raise ValueError('Plan expired')
        q, grip, _ = self.current(stopped=True)
        if np.max(np.abs(q-plan['start'])) > self.c['planning']['start_tolerance_rad'] or abs(grip-plan['current_grip']) > .001:
            raise ValueError('Robot moved since plan creation')
        self.guard(plan)
        if self.read_scene() != plan['scene_digest']:
            raise ValueError('Planning scene changed since planning')
        active = {v.name: v.state for v in self.call(self.controllers, ListControllers.Request()).controller}
        if any(active.get(n) != 'active' for n in ['arm_controller', 'gripper_controller']):
            raise ValueError('Required controllers are not active')
        params = self.call(self.gripper_params, GetParameters.Request(names=['goal_tolerance', 'allow_stalling'])).values
        if len(params) != 2 or params[0].type != ParameterType.PARAMETER_DOUBLE or not 0 < params[0].double_value <= .001 or params[1].type != ParameterType.PARAMETER_BOOL or not params[1].bool_value:
            raise ValueError('Gripper requires goal_tolerance <= 0.001 and allow_stalling=true; inspect controller configuration')
        if not self.arm_action.server_is_ready() or not self.gripper_action.server_is_ready():
            raise ValueError('Required action server unavailable')

    def execute(self, align_only=False):
        with self.plan_lock:
            if self.plan is None:
                self.runner.state = 'FAILED'
                raise ValueError('Create a fresh validated plan first')
            plan, self.plan = self.plan, None  # single use, even if execution fails
        self.held_transform = None
        self.runner.run(plan, align_only=align_only)

    def align(self):
        self.execute(align_only=True)

    def action(self, client, goal, timeout, plan, held=False, extra_guard=None):
        self.guard(plan, held)
        self.goal, self.result_future = None, None
        self.pending_send = client.send_goal_async(goal)
        def cancel_late(future):
            # Even after an unconfirmed send timeout, a late accepted goal must
            # receive cancellation while this process/context remains alive.
            try:
                handle = future.result()
                if self.cancel.is_set() and handle.accepted:
                    handle.cancel_goal_async()
            except Exception as exc:
                self.get_logger().error('Late-goal cancellation failed: '+str(exc))
        self.pending_send.add_done_callback(cancel_late)
        self.goal = self.wait(self.pending_send, 3., lambda: self.guard(plan, held))
        self.pending_send = None
        if not self.goal.accepted:
            self.goal = None
            raise ValueError('Controller rejected action goal')
        self.result_future = self.goal.get_result_async()
        def live_guard():
            self.guard(plan, held)
            if extra_guard is not None:
                extra_guard()
        def monitor():
            live_guard()
            if time.monotonic()-self.scene_checked_at > .5:
                if self.read_scene(guard=live_guard) != plan['scene_digest']:
                    raise ValueError('Planning scene changed during motion')
                self.scene_checked_at = time.monotonic()
        result = self.wait(self.result_future, timeout, monitor)
        self.goal, self.result_future = None, None
        if result.status != GoalStatus.STATUS_SUCCEEDED:
            raise ValueError(f'Action terminated without success: {result.status}')
        return result.result

    def open(self, plan):
        q, grip, _ = self.current(stopped=True)
        self.check_gripper_sweep(plan['checker'], q, grip, self.c['gripper']['open_joint_m'], plan['candidate'])
        goal = GripperCommand.Goal()
        goal.command.position, goal.command.max_effort = self.c['gripper']['open_joint_m'], self.c['gripper']['max_effort']
        result = self.action(self.gripper_action, goal, self.c['gripper']['timeout_s'], plan)
        if not result.reached_goal or abs(self.current()[1]-goal.command.position) > .001:
            raise ValueError('Measured gripper did not reach opening')

    def move(self, plan, stage):
        held = stage == 'lift'
        self.guard(plan, held)
        q, grip, _ = self.current(stopped=True)
        timed = plan['timed'][stage]
        if np.max(np.abs(q-timed[0]['q'])) > self.c['planning']['start_tolerance_rad']:
            raise ValueError('Stage start differs from measured arm state')
        if stage != 'transit' and pose_error(self.arm.fk(q), self.arm.fk(timed[0]['q']))[0] > self.c['planning']['max_cartesian_error_m']:
            raise ValueError('Measured Cartesian start outside validated corridor')
        # Include the measured start, so a tolerated small difference is never
        # an unchecked instantaneous jump to the first point at time zero.
        timed = retime([q]+plan['paths'][stage].joints, self.c)
        if self.read_scene() != plan['scene_digest']:
            raise ValueError('Scene changed before stage')
        path = Path(stage, [v['q'] for v in timed], grip, held)
        current_observation = self.target.snapshot(self.get_clock().now().nanoseconds)
        checker = PathChecker(self.c, self.arm, current_observation)
        # For lift the checker reference is the cube pose at the grasp, not the
        # newest moving observation or the original pre-plan estimate.
        if held:
            checker.cube_pose = self.arm.fk(plan['candidate']['grasp_q']) @ self.held_transform
        checker.check_path(path, plan['candidate']['grasp_q'], self.remote_check)
        self.guard(plan, held)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = NAMES
        start_ns = self.get_clock().now().nanoseconds+200000000
        goal.trajectory.header.stamp = Time(nanoseconds=start_ns).to_msg()
        tolerance = self.c['planning']['tracking_tolerance_rad']
        goal.path_tolerance = [JointTolerance(name=n, position=tolerance) for n in NAMES]
        goal.goal_tolerance = [JointTolerance(name=n, position=self.c['planning']['start_tolerance_rad']) for n in NAMES]
        goal.goal_time_tolerance = Duration(seconds=1.).to_msg()
        for v in timed:
            point = JointTrajectoryPoint()
            point.positions, point.velocities, point.accelerations = v['q'].tolist(), v['v'].tolist(), v['a'].tolist()
            ns = int(round(v['t']*1e9))
            point.time_from_start.sec, point.time_from_start.nanosec = divmod(ns, 1000000000)
            goal.trajectory.points.append(point)
        def tracking_guard():
            # Compare encoder /joint_states at their own timestamp against the
            # scheduled path, independent of controller open-loop feedback.
            with self.joint_lock:
                actual = self.current()[0]
                elapsed = (self.joint_ns-start_ns)*1e-9
            expected = np.array([np.interp(elapsed, [v['t'] for v in timed], [v['q'][j] for v in timed]) for j in range(4)])
            if np.max(np.abs(actual-expected)) > tolerance:
                raise ValueError('Measured joint tracking error exceeds tolerance')
        result = self.action(self.arm_action, goal, timed[-1]['t']+5., plan, held, tracking_guard)
        if result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            raise ValueError('Arm trajectory controller returned error')
        if np.max(np.abs(self.current()[0]-timed[-1]['q'])) > self.c['planning']['start_tolerance_rad']:
            raise ValueError('Measured arm did not reach stage endpoint')

    def close(self, plan):
        self.guard(plan)
        q, grip, _ = self.current(stopped=True)
        if np.max(np.abs(q-plan['candidate']['grasp_q'])) > self.c['planning']['start_tolerance_rad']:
            raise ValueError('Arm is not at planned grasp pose')
        command = max(self.c['gripper']['close_joint_m'], plan['contact_grip']-.001)
        self.check_gripper_sweep(plan['checker'], q, grip, command, plan['candidate'], contact=True)
        goal = GripperCommand.Goal()
        goal.command.position, goal.command.max_effort = command, self.c['gripper']['max_effort']
        result = self.action(self.gripper_action, goal, self.c['gripper']['timeout_s'], plan)
        if not (result.stalled or result.reached_goal):
            raise ValueError('No gripper completion/contact evidence')
        actual_gap = self.c['gripper']['gap_at_zero_m']+self.c['gripper']['gap_per_joint']*self.current()[1]
        if abs(actual_gap-plan['candidate']['width_m']) > self.c['gripper']['contact_gap_tolerance_m']:
            raise ValueError('Measured opening inconsistent with cube contact')
        observation = self.guard(plan)
        self.held_transform = inverse(self.arm.fk(self.current()[0])) @ from_pose(observation['pose'])

    def verify(self, plan):
        # Wait for a new post-lift image, not a cached pre-lift success signal.
        after = self.get_clock().now().nanoseconds
        deadline = time.monotonic()+2.
        while time.monotonic() < deadline:
            observation = self.guard(plan, held=True)
            if observation['stamp_ns'] > after:
                delta = from_pose(observation['pose'])[:3, 3]-from_pose(plan['initial']['pose'])[:3, 3]
                if delta[2] < self.c['planning']['lift_m']-self.c['planning']['held_tolerance_m']:
                    raise ValueError('Vision does not confirm physical lift')
                return
            self.cancel.wait(.025)
        raise ValueError('No post-lift visual confirmation')

    def stop(self):
        self.cancel.set()
        # A send timeout can still result in a later accepted goal: resolve it.
        if self.pending_send is not None:
            self.goal = self.wait(self.pending_send, 3., cancellable=False)
            self.pending_send = None
            if not self.goal.accepted:
                self.goal = None
        if self.goal is not None:
            result = self.result_future or self.goal.get_result_async()
            if not result.done():
                self.wait(self.goal.cancel_goal_async(), 3., cancellable=False)
            terminal = self.wait(result, 5., cancellable=False)
            if terminal.status not in (GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_CANCELED):
                raise ValueError('Action stop could not be confirmed')
        self.goal, self.result_future = None, None


def main(args=None):
    # Preserve ROS until action cancellation has a terminal acknowledgement.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = GraspTask()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    shutdown = threading.Event()
    def request_shutdown(signum, frame):
        node.cancel.set()
        shutdown.set()
    handlers = {sig: signal.signal(sig, request_shutdown) for sig in [signal.SIGINT, signal.SIGTERM]}
    try:
        while rclpy.ok() and not shutdown.is_set():
            executor.spin_once(timeout_sec=.1)
    finally:
        node.cancel.set()
        # Keep callbacks alive briefly so worker can resolve action cancellation.
        deadline = time.monotonic()+9.
        while node.worker is not None and node.worker.is_alive() and time.monotonic() < deadline and rclpy.ok():
            executor.spin_once(timeout_sec=.05)
        if node.worker is not None and node.worker.is_alive():
            node.get_logger().error('Shutdown before stop confirmation; inspect controller/hardware')
        executor.shutdown()
        node.destroy_node()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        if rclpy.ok():
            rclpy.shutdown()
