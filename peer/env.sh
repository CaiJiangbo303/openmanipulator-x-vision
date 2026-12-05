#!/usr/bin/env bash
export FIXED_GRASP_ROOT="$HOME/openmanipulator-x-fixed-grasp-v1-peer"
export SENIOR_ROOT="$HOME/manipulator-x"
export REAL_HW_ROOT="$HOME/openmanipulator-x-vision-v1/real_hw_ws"
export DRIVER_ROOT="$FIXED_GRASP_ROOT/driver_ws"
source /opt/ros/humble/setup.bash || return 1
source "$REAL_HW_ROOT/install/setup.bash" || return 1
source "$DRIVER_ROOT/install/local_setup.bash" || return 1
export ROS_DOMAIN_ID=195 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/openmanipulator-x-vision-v1/v1_runtime/cyclonedds_v1.xml"
export ROS_LOG_DIR="$FIXED_GRASP_ROOT/logs" PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
cd "$FIXED_GRASP_ROOT" || return 1
[[ "$(ros2 pkg prefix dynamixel_hardware_interface)" == "$DRIVER_ROOT/install/"* ]] || { echo 'WRONG DRIVER'; return 1; }
echo "V1 PEER READY: $ROS_DOMAIN_ID $FIXED_GRASP_ROOT"
