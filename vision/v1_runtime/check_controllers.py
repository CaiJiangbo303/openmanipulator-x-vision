import rclpy

from rclpy.node import Node
from controller_manager_msgs.srv import ListControllers


def main():
    rclpy.init()
    node = Node("v1_controller_check")

    try:
        client = node.create_client(
            ListControllers,
            "/controller_manager/list_controllers"
        )

        if not client.wait_for_service(timeout_sec=15):
            raise RuntimeError("Controller manager unavailable")

        future = client.call_async(
            ListControllers.Request()
        )

        rclpy.spin_until_future_complete(
            node, future, timeout_sec=10
        )

        if not future.done() or future.result() is None:
            raise RuntimeError("Controller query failed")

        controllers = future.result().controller

        states = {
            c.name: c.state for c in controllers
        }

        for c in controllers:
            print(c.name, c.type, c.state)

        required = (
            "joint_state_broadcaster",
            "arm_controller",
            "gripper_controller"
        )

        for name in required:
            if states.get(name) != "active":
                raise RuntimeError(
                    f"Controller not active: {name}"
                )

        print("CONTROLLERS = PASS")

    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
