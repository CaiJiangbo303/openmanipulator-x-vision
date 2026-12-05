import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.signals import SignalHandlerOptions

from sensor_msgs.msg import JointState
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from moveit_msgs.srv import GetStateValidity
from action_msgs.msg import GoalStatus

rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
node = Node("dynamic_first_real_step")

names = ["joint1", "joint2", "joint3", "joint4"]

home = np.array([
    0.05215535, -0.8145438,
    0.84982536, -0.03681554
])

first = np.array([
    0.04196918, -0.73664108,
    0.80933406, -0.07422696
])

latest = [None]
handle = None

def callback(msg):
    latest[0] = msg

def read_q():
    p = dict(zip(latest[0].name, latest[0].position))
    return np.array([p[n] for n in names])

def wait(future, timeout=5.0):
    rclpy.spin_until_future_complete(
        node, future, timeout_sec=timeout
    )
    assert future.done(), "REQUEST TIMEOUT"
    return future.result()

node.create_subscription(
    JointState, "/joint_states", callback, 10
)

try:
    for _ in range(40):
        rclpy.spin_once(node, timeout_sec=0.1)
        if latest[0] is not None:
            break

    assert latest[0] is not None, "NO JOINT STATES"

    q0 = read_q()

    assert np.max(np.abs(q0-home)) < 0.01, \
        "ARM NOT AT HOME"

    q1 = q0 + (first-q0)/3.0

    print("START Q =", q0)
    print("TEST Q  =", q1)

    validity = node.create_client(
        GetStateValidity, "/check_state_validity"
    )

    assert validity.wait_for_service(
        timeout_sec=5.0
    ), "MOVEIT NOT READY"

    for u in np.linspace(0, 1, 15):
        q = q0 + u*(q1-q0)

        req = GetStateValidity.Request()
        req.robot_state.is_diff = True
        req.robot_state.joint_state.name = list(
            latest[0].name
        )

        p = dict(zip(
            latest[0].name,
            latest[0].position
        ))

        p.update(zip(names, q.tolist()))

        req.robot_state.joint_state.position = [
            p[n] for n in latest[0].name
        ]

        result = wait(validity.call_async(req))

        assert result.valid, \
            "COLLISION OR INVALID STATE"

    print("COLLISION CHECK = PASS")

    action = ActionClient(
        node,
        FollowJointTrajectory,
        "/arm_controller/follow_joint_trajectory"
    )

    assert action.wait_for_server(timeout_sec=5.0)

    assert input(
        "Workspace clear? Type STEP: "
    ).strip() == "STEP"

    latest[0] = None

    for _ in range(40):
        rclpy.spin_once(node, timeout_sec=0.1)
        if latest[0] is not None:
            break

    assert latest[0] is not None
    assert np.max(np.abs(read_q()-q0)) < 0.003, \
        "START POSITION CHANGED"

    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = names

    p0 = JointTrajectoryPoint()
    p0.positions = q0.tolist()
    p0.velocities = [0.0]*4

    p1 = JointTrajectoryPoint()
    p1.positions = q1.tolist()
    p1.velocities = [0.0]*4
    p1.time_from_start.sec = 1

    goal.trajectory.points = [p0, p1]

    handle = wait(action.send_goal_async(goal))

    assert handle.accepted, "GOAL REJECTED"
    print("GOAL ACCEPTED = PASS")

    result = wait(
        handle.get_result_async(), 5.0
    )

    assert result.status == GoalStatus.STATUS_SUCCEEDED
    assert result.result.error_code == 0

    rclpy.spin_once(node, timeout_sec=0.1)

    error = np.max(np.abs(read_q()-q1))

    print("ACTUAL Q =", read_q())
    print("FINAL JOINT ERROR =", error)

    assert error < 0.01

    print("FIRST REAL STEP = PASS")
    handle = None

finally:
    if handle is not None:
        try:
            wait(handle.cancel_goal_async(), 2.0)
        except Exception:
            print("CANCEL NOT VERIFIED: USE SAFETY STOP")

    node.destroy_node()
    rclpy.try_shutdown()
