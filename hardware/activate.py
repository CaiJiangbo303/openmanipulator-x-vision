import os
import rclpy

from rclpy.node import Node
from dynamixel_interfaces.srv import GetDataFromDxl

from controller_manager_msgs.srv import (
    SwitchController,
    ListControllers
)

PORT = (
    "/dev/serial/by-id/"
    "usb-FTDI_FT232R_USB_UART_AB0KOPW9-if00-port0"
)

rclpy.init()

node = Node("grasp_controller_activation")

bus = node.create_client(
    GetDataFromDxl,
    "/dynamixel_hardware_interface/get_dxl_data"
)

switch = node.create_client(
    SwitchController,
    "/controller_manager/switch_controller"
)

listing = node.create_client(
    ListControllers,
    "/controller_manager/list_controllers"
)

def call(client, req, timeout=5.0):

    assert client.wait_for_service(
        timeout_sec=3
    ), "SERVICE UNAVAILABLE"

    future = client.call_async(req)

    rclpy.spin_until_future_complete(
        node, future, timeout_sec=timeout
    )

    assert future.done(), "SERVICE TIMEOUT"

    result = future.result()

    assert result is not None

    return result

def read(id, name):

    assert os.path.exists(PORT), "USB LOST"

    req = GetDataFromDxl.Request()

    req.id = id
    req.item_name = name
    req.timeout_sec = 0.2

    result = call(bus, req, 0.5)

    assert result.result, (id, name)

    return result.item_data

def verify_bus():

    positions = {}

    for id in range(11, 16):

        torque = read(id, "Torque Enable")
        error = read(id, "Hardware Error Status")
        present = read(id, "Present Position")
        goal = read(id, "Goal Position")

        print(
            "ID =", id,
            "TORQUE =", torque,
            "ERROR =", error,
            "PRESENT =", present,
            "GOAL =", goal
        )

        assert torque == 1, ("TORQUE OFF", id)
        assert error == 0, ("HARDWARE ERROR", id)
        assert abs(present-goal) <= 3, (
            "POSITION MISMATCH", id
        )

        positions[id] = present

    assert 0 <= read(15, "Bus Watchdog") <= 127
    assert read(15, "Goal Current") == 50
    assert read(15, "Profile Velocity") == 10
    assert read(15, "Profile Acceleration") == 5
    assert read(15, "Operating Mode") == 5
    assert read(15, "Drive Mode") & 4 == 0

    return positions

def controllers():

    result = call(
        listing,
        ListControllers.Request()
    )

    states = {
        c.name: c.state
        for c in result.controller
    }

    for name, state in states.items():
        print(name, "=", state)

    return states

try:

    print("===== REAL BUS PREFLIGHT =====")

    baseline = verify_bus()

    print("REAL BUS CHECK = PASS")

    print("\n===== INITIAL CONTROLLERS =====")

    states = controllers()

    assert states["joint_state_broadcaster"] == "active"
    assert states["arm_controller"] == "inactive"
    assert states["gripper_controller"] == "inactive"

    confirm = input(
        "Arm supported and area clear? Type YES: "
    )

    assert confirm == "YES"

    latest = verify_bus()

    for id in baseline:
        assert abs(
            latest[id]-baseline[id]
        ) <= 3, ("POSITION CHANGED", id)

    req = SwitchController.Request()

    names = [
        "arm_controller",
        "gripper_controller"
    ]

    if hasattr(req, "activate_controllers"):
        req.activate_controllers = names
        req.deactivate_controllers = []
    else:
        req.start_controllers = names
        req.stop_controllers = []

    req.strictness = 2
    req.timeout.sec = 5

    print("\n===== ACTIVATE CONTROLLERS =====")

    result = call(switch, req, 8.0)

    assert result.ok, "ACTIVATION FAILED"

    states = controllers()

    assert states["arm_controller"] == "active"
    assert states["gripper_controller"] == "active"

    print("\n===== POST ACTIVATION CHECK =====")

    final = verify_bus()

    for id in baseline:

        drift = abs(final[id]-baseline[id])

        print("ID =", id, "DRIFT =", drift)

        assert drift <= 3, (
            "UNEXPECTED MOVEMENT", id
        )

    print("ARM CONTROLLER = ACTIVE")
    print("GRIPPER CONTROLLER = ACTIVE")
    print("CONTROLLER ACTIVATION = PASS")
    print("MOTION REQUESTS = 0")

except Exception:

    print("ABORT: DO NOT SEND MOTION GOALS")
    print("KEEP MECHANICAL SUPPORT")

    raise

finally:

    node.destroy_node()
    rclpy.try_shutdown()
