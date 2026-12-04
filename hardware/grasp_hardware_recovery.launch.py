from pathlib import Path
import xml.etree.ElementTree as ET
import yaml
import time
import json

from ament_index_python.packages import (
    get_package_share_directory
)

from launch import LaunchDescription
from launch.actions import RegisterEventHandler, LogInfo
from launch.event_handlers import OnProcessExit

from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    root = Path(__file__).resolve().parent

    urdf = root / "grasp_hardware.urdf"

    description = urdf.read_text()

    tree = ET.fromstring(description)

    gpio = tree.find(
        ".//ros2_control/gpio[@name='dxl5']"
    )

    assert gpio is not None

    expected = {
        "ID": "15",
        "Goal Current": "50",
        "Profile Velocity": "10",
        "Profile Acceleration": "5",
    }

    for name, value in expected.items():
        param = gpio.find(f"param[@name='{name}']")
        assert param is not None
        assert param.text.strip() == value

    config = str(
        Path(get_package_share_directory(
            "open_manipulator_x_bringup"
        ))
        / "config"
        / "hardware_controller_manager.yaml"
    )

    # The physical calibration and torque-off preparation must be performed first.
    seed = root.parent / "diagnostics/peer_preflight.json"
    record = json.loads(seed.read_text())
    if time.time()-record["created"] > 180 or time.time() < record["created"]:
        raise RuntimeError("Run hardware/prepare_peer.py immediately before launch")
    seed.unlink()
    cfg = yaml.safe_load(Path(config).read_text())
    cfg["controller_manager"]["ros__parameters"]["update_rate"] = 50
    gp = cfg["gripper_controller"]["ros__parameters"]
    gp.pop("conversion_factor", None)
    gp.update(allow_stalling=True, stall_timeout=1.0,
              stall_velocity_threshold=.001, goal_tolerance=.001, max_effort=0.0)
    config = str(root.parent / "diagnostics/hardware_controllers.yaml")
    Path(config).write_text(yaml.safe_dump(cfg))

    robot_description = {
        "robot_description": ParameterValue(
            description, value_type=str
        )
    }

    control = Node(
        package="controller_manager",
        executable="ros2_control_node",
        parameters=[robot_description, config],
        output="screen"
    )

    state_pub = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[
            robot_description,
            {"use_sim_time": False}
        ],
        output="screen"
    )

    joint_state = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_state_broadcaster",
            "--controller-manager",
            "/controller_manager"
        ],
        output="screen"
    )

    arm = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "arm_controller",
            "--controller-manager",
            "/controller_manager",
            "--inactive"
        ],
        output="screen"
    )

    gripper = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "gripper_controller",
            "--controller-manager",
            "/controller_manager",
            "--inactive"
        ],
        output="screen"
    )

    def after_joint_state(event, context):
        if event.returncode != 0:
            return [LogInfo(
                msg="ABORT: Joint state broadcaster failed"
            )]
        return [arm]

    def after_arm(event, context):
        if event.returncode != 0:
            return [LogInfo(
                msg="ABORT: Arm controller failed"
            )]
        return [gripper]

    return LaunchDescription([
        RegisterEventHandler(
            OnProcessExit(
                target_action=joint_state,
                on_exit=after_joint_state
            )
        ),

        RegisterEventHandler(
            OnProcessExit(
                target_action=arm,
                on_exit=after_arm
            )
        ),

        control,
        state_pub,
        joint_state,
    ])
