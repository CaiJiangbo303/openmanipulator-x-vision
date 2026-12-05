#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/humble/setup.bash
source "$HOME/openmanipulator-x-vision-v1/real_hw_ws/install/setup.bash"
cd "$ROOT/driver_ws"
colcon build --symlink-install --packages-select dynamixel_interfaces dynamixel_hardware_interface --cmake-args -DBUILD_TESTING=OFF
