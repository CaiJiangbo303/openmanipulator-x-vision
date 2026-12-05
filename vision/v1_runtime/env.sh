# Source only in a fresh normal WSL shell, or in the clean v1_shell.sh entry.
V1_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export V1_ROOT
for k in AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH; do
  if [[ ":${!k-}:" == *"$HOME/openmanipulator-x-vision/"* ]]; then
    echo "ERROR: active R&D overlay in $k; use v1_shell.sh" >&2; return 1
  fi
done
source /opt/ros/humble/setup.bash || return
source "$V1_ROOT/real_hw_ws/install/local_setup.bash" || return
source "$V1_ROOT/vision_ws/install/local_setup.bash" || return
export ROS_DOMAIN_ID=189 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
unset CYCLONEDDS_URI
export PYTHONPATH="$V1_ROOT/third_party/senior_ik${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export ROS_LOG_DIR="$V1_ROOT/v1_runtime/ros_logs"
cd "$V1_ROOT"
