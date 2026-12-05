import os
import time
import fcntl
import rclpy
import numpy as np

from controller_manager_msgs.srv import (
    ListControllers,
    SwitchController,
    LoadController,
    UnloadController,
    ConfigureController
)
from sensor_msgs.msg import JointState
from rclpy.qos import qos_profile_sensor_data

assert os.environ["ROS_DOMAIN_ID"] == "201"

lock = open("peer/.auto_task.lock", "a")
fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

rclpy.init()
node = rclpy.create_node("arm_controller_recovery")

NAME = "arm_controller"
names = ["joint1", "joint2", "joint3", "joint4"]
latest = [None]

def callback(msg):
    latest[0] = msg

sub = node.create_subscription(
    JointState, "/joint_states",
    callback, qos_profile_sensor_data
)

def read_q():
    latest[0] = None
    deadline = time.monotonic() + 2

    while latest[0] is None:
        assert time.monotonic() < deadline
        rclpy.spin_once(node, timeout_sec=0.05)

    msg = latest[0]
    p = dict(zip(msg.name, msg.position))
    q = np.array([p[n] for n in names])
    assert np.all(np.isfinite(q))
    return q

def call(typ, service, req):
    c = node.create_client(
        typ, "/controller_manager/" + service
    )
    assert c.wait_for_service(timeout_sec=5)

    f = c.call_async(req)
    rclpy.spin_until_future_complete(
        node, f, timeout_sec=8
    )
    assert f.done(), service + " TIMEOUT"
    result = f.result()
    node.destroy_client(c)
    return result

def states():
    r = call(
        ListControllers,
        "list_controllers",
        ListControllers.Request()
    )
    return {c.name: c.state for c in r.controller}

def switch(on):
    req = SwitchController.Request()

    activate = [NAME] if on else []
    deactivate = [] if on else [NAME]

    if hasattr(req, "activate_controllers"):
        req.activate_controllers = activate
        req.deactivate_controllers = deactivate
    else:
        req.start_controllers = activate
        req.stop_controllers = deactivate

    req.strictness = 2
    req.timeout.sec = 5

    assert call(
        SwitchController,
        "switch_controller", req
    ).ok

def operation(typ, service):
    req = typ.Request()
    req.name = NAME
    assert call(typ, service, req).ok, service
    print(service, "= PASS")

try:
    before = states()
    print("INITIAL =", before)

    assert before[NAME] == "active"
    assert before["gripper_controller"] == "active"
    assert before["joint_state_broadcaster"] == "active"

    q0 = read_q()
    print("START Q =", q0)

    assert input(
        "Arm supported and clear? Type RESET: "
    ).strip() == "RESET"

    assert np.max(np.abs(read_q()-q0)) < 0.005

    switch(False)
    print("DEACTIVATE ARM = PASS")

    operation(UnloadController, "unload_controller")
    operation(LoadController, "load_controller")
    operation(ConfigureController, "configure_controller")

    assert np.max(np.abs(read_q()-q0)) < 0.005

    switch(True)
    print("ACTIVATE ARM = PASS")

    final = states()
    print("FINAL =", final)

    assert final == before

    for _ in range(20):
        drift = np.max(np.abs(read_q()-q0))
        assert drift < 0.005, "UNEXPECTED MOVEMENT"

    print("FINAL Q =", read_q())
    print("ARM CONTROLLER RESET = PASS")
    print("MOTION GOALS SENT = 0")

except Exception as e:
    print("RESET FAILED:", e)
    print("KEEP SUPPORT; DO NOT SEND MOTION GOALS")
    raise

finally:
    node.destroy_node()
    rclpy.try_shutdown()
    lock.close()