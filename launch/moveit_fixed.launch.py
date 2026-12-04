from pathlib import Path

import yaml

from launch import LaunchDescription
from launch_ros.actions import Node

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/moveit"

def load_yaml(name):
    return yaml.safe_load(
        (CONFIG / name).read_text()
    )

def generate_launch_description():

    ompl = load_yaml("ompl_planning.yaml")

    ompl.update({
        "planning_plugin":
            "ompl_interface/OMPLPlanner",

        "request_adapters": (
            "default_planner_request_adapters/"
            "AddTimeOptimalParameterization "
            "default_planner_request_adapters/"
            "FixWorkspaceBounds "
            "default_planner_request_adapters/"
            "FixStartStateBounds "
            "default_planner_request_adapters/"
            "FixStartStatePathConstraints"
        )
    })

    params = {
        "robot_description": (
            ROOT / "config/robot/robot.urdf"
        ).read_text(),

        "robot_description_semantic": (
            CONFIG / "open_manipulator_x.srdf"
        ).read_text(),

        "robot_description_kinematics":
            load_yaml("kinematics.yaml"),

        "robot_description_planning":
            load_yaml("joint_limits.yaml"),

        "planning_pipelines": ["ompl"],
        "default_planning_pipeline": "ompl",

        "ompl": ompl,

        "moveit_controller_manager":
            "moveit_simple_controller_manager/"
            "MoveItSimpleControllerManager",

        "moveit_simple_controller_manager":
            load_yaml("moveit_controllers.yaml"),

        "moveit_manage_controllers": False,
        "allow_trajectory_execution": False,

        "use_sim_time": False,

        "publish_planning_scene": True,
        "publish_geometry_updates": True,
        "publish_state_updates": True,
        "publish_transforms_updates": True,
        "publish_robot_description": True,
        "publish_robot_description_semantic": True,
    }

    return LaunchDescription([
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            name="move_group",
            output="screen",
            parameters=[params]
        )
    ])
