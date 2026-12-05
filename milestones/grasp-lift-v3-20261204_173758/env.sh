#!/usr/bin/env bash

export DYNAMIC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export V1_ROOT="$DYNAMIC_ROOT/vision"
export FIXED_GRASP_ROOT="$DYNAMIC_ROOT/peer"
export REAL_HW_ROOT="$V1_ROOT/real_hw_ws"
export DRIVER_ROOT="$FIXED_GRASP_ROOT/driver_ws"

for k in AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH; do
    case "${!k-}" in
        *"$HOME/openmanipulator-x-vision"*|\
        *"$HOME/openmanipulator-x-fixed-grasp"*|\
        *"$HOME/manipulator-x"*)
            echo "ERROR: OLD PROJECT OVERLAY: $k"
            return 1
            ;;
    esac
done

source /opt/ros/humble/setup.bash || return 1
source "$REAL_HW_ROOT/install/local_setup.bash" || return 1
source "$V1_ROOT/vision_ws/install/local_setup.bash" || return 1
source "$DRIVER_ROOT/install/local_setup.bash" || return 1

export ROS_DOMAIN_ID=201
export ROS_LOCALHOST_ONLY=1
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

export CYCLONEDDS_URI="file://$V1_ROOT/v1_runtime/cyclonedds_v1.xml"

export PYTHONPATH="$V1_ROOT/third_party/senior_ik${PYTHONPATH:+:$PYTHONPATH}"

export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export ROS_LOG_DIR="$DYNAMIC_ROOT/logs"

cd "$DYNAMIC_ROOT" || return 1

echo "===== DYNAMIC GRASP V1 READY ====="
echo "ROOT: $DYNAMIC_ROOT"
echo "DOMAIN: $ROS_DOMAIN_ID"
