#!/bin/bash
set -e -o pipefail

P="$HOME/openmanipulator-x-vision-v1"
S="$HOME/openmanipulator-x-vision"
A="$P/archive_v1"
R="$P/v1_runtime"
T="$1"

B=4482430af799c5be33ad814e77f62d0700bbf34a
F=a713b2915e3c54e79dae7a06b96ef10506625c1b6b525700a829a4b41300bedc

cd "$P"

test -f "$T/assets.sha256"
test -f "$P/real_hw_ws/install/local_setup.bash"
test -f "$P/vision_ws/install/local_setup.bash"

printf '\n===== 5. V1 ENTRY AND OFFLINE CHECK =====\n'
cat > "$R/env.sh" <<'EOF'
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
EOF
cat > "$R/v1_shell.sh" <<'EOF'
#!/bin/bash
P="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
exec env -i HOME="$HOME" USER="$(id -un)" PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin LANG=C.UTF-8 TERM="${TERM:-xterm}" DISPLAY="${DISPLAY:-}" WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-}" XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-}" /bin/bash --noprofile --rcfile "$P/v1_runtime/env.sh" -i
EOF
chmod +x "$R/v1_shell.sh"
# Store the exact historical scripts, and report original hard-coded paths without editing them.
git grep -n -F openmanipulator-x-vision "$B" -- '*.sh' '*.py' > "$T/historical_hardcoded_paths.txt" || true
source "$R/env.sh"
for pkg in open_manipulator_x_bringup dynamixel_hardware_interface object_detector object_tracker object_segmenter object_localizer dynamixel_interfaces open_manipulator_x_description; do
  prefix=$(ros2 pkg prefix "$pkg")
  [[ $prefix == "$P/"* ]] || { echo "WRONG OVERLAY: $pkg $prefix"; exit 1; }
  echo "LOCAL PACKAGE: $pkg $prefix"
done
echo "===== OPTIONAL VIEWER ====="
if ros2 pkg prefix vision_debug_viewer 2>/dev/null; then
    echo "VIEWER ROS INDEX = PASS"
elif PYTHONPATH="$P/vision_ws/src/vision_debug_viewer:$PYTHONPATH" \
    /usr/bin/python3 -c 'import vision_debug_viewer.viewer_node'; then
    echo "VIEWER PYTHON IMPORT = PASS"
else
    echo "WARNING: optional viewer unavailable"
fi

echo "===== REALSENSE DEPENDENCY ====="
ros2 pkg prefix realsense2_camera

echo "===== DDS DEPENDENCY ====="
ros2 pkg prefix rmw_cyclonedds_cpp
/usr/bin/python3 - <<'PY'
import torch, ultralytics, onnxruntime, rclpy
import object_detector.detector_node, object_tracker.tracker_node, object_localizer.mask_localizer_node
print('System Python:', torch.__version__, ultralytics.__version__, onnxruntime.__version__)
print('CUDA:', torch.cuda.is_available(), torch.version.cuda)
assert torch.cuda.is_available(), 'CUDA unavailable'
import runpy
runpy.run_path(
    'run_nodes/real_visual_tracker_final.py',
    run_name='v1_offline_import'
)
print('FINAL AND IK IMPORT = PASS')
PY
PYTHONPATH="$P/third_party/sam2:$PYTHONPATH" "$P/.venv-sam2/bin/python" - <<'PY'
import os, torch, sam2
from pathlib import Path
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import object_segmenter.segmenter_node
p=Path(os.environ['V1_ROOT'])
assert Path(sam2.__file__).resolve().is_relative_to(p), sam2.__file__
assert torch.cuda.is_available(), 'SAM2 CUDA unavailable'
print('SAM2 source:', sam2.__file__, 'Torch:', torch.__version__)
PY
# Use historical perception algorithms without the global cleanup and hard-coded root in start_mode.sh.
cat > "$R/vision.sh" <<'EOF'
#!/bin/bash
set -e -o pipefail
P="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
source "$P/v1_runtime/env.sh"
# Camera-only test; never start hardware or motion. The user must release D435 from other stacks first.
if pgrep -af 'realsense2_camera_node|[r]ealsense2_camera.*rs_launch.py' | grep -v 'pgrep' >/dev/null; then echo 'D435 may already be in use; stop its existing owner first.'; exit 1; fi
# No pre-existing nodes in this historical domain; do not attach to another stack.
existing=$(timeout 8s ros2 node list --no-daemon)
[[ -z $existing ]] || { printf 'Domain 189 already in use:\n%s\n' "$existing"; exit 1; }
L="$P/v1_runtime/vision_$(date +%Y%m%d_%H%M%S)"; mkdir "$L"
pids=()
cleanup() { for pid in "${pids[@]}"; do kill -INT -- "-$pid" 2>/dev/null || true; done; for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done; }
trap cleanup EXIT
trap 'exit 130' INT TERM
start() { local name=$1; shift; setsid "$@" > "$L/$name.log" 2>&1 & pids+=("$!"); }
start camera ros2 launch realsense2_camera rs_launch.py enable_color:=true enable_depth:=true enable_sync:=true align_depth.enable:=true rgb_camera.color_profile:=640x480x30 depth_module.depth_profile:=640x480x30 wait_for_device_timeout:=10.0
ready=0
for _ in {1..12}; do if timeout 3s ros2 topic list --no-daemon | grep -qx '/camera/camera/color/image_raw'; then ready=1; break; fi; sleep 1; done
[[ $ready == 1 ]] || { echo "Camera topic missing: $L/camera.log"; exit 1; }
cd "$P/vision_ws"
start detector ros2 run object_detector object_detector --ros-args --params-file "$P/vision_ws/src/object_detector/config/detector.yaml" -p backend:=yolo -p model:="$P/vision_ws/yolo11s.pt" -p image_topic:=/camera/camera/color/image_raw -p use_sim_time:=false
start tracker ros2 run object_tracker object_tracker --ros-args -p use_sim_time:=false
cd "$P"
start sam2 env PYTHONPATH="$P/third_party/sam2:$PYTHONPATH" "$P/.venv-sam2/bin/python" -m object_segmenter.segmenter_node --ros-args -p checkpoint:="$P/third_party/sam2/checkpoints/sam2.1_hiera_small.pt" -p image_topic:=/camera/camera/color/image_raw -p use_sim_time:=false
start mask3d ros2 run object_localizer mask_localizer --ros-args --params-file "$P/vision_ws/src/object_localizer/config/realsense.yaml" -p world_frame:=camera_color_optical_frame -p use_sim_time:=false
printf 'V1 camera-only startup requested. Logs: %s\nCtrl+C stops only these process groups.\n' "$L"
wait -n "${pids[@]}"
EOF
chmod +x "$R/vision.sh"
cat > "$T/REPRODUCTION.md" <<'EOF'
# V1 local reproduction
Historical baseline: 4482430, Domain 189, Python 3.10.12, torch 2.14.1+cu130, Ultralytics 8.4.208, ONNX Runtime 1.23.2, YOLO11s + SAM2.1 Hiera Small.
The package inventory and SAM2 checkout in this directory are current snapshots, not historical dependency locks. Model sizes match historical records; original model hashes remain unknown. The shared OS/ROS and senior IK repository remain external dependencies.
Original scripts are retained; do not run them directly in the isolated checkout because of hard-coded paths and global cleanup. Use v1_runtime/v1_shell.sh to enter the new environment, then v1_runtime/vision.sh for the camera-only acceptance. No physical hardware activation or arm trajectories have been executed. Full V1 physical tracking is not yet validated. Calibration identity is documented in calibration_check.txt and physical accuracy must be revalidated after remounting.
EOF
git diff --exit-code "$B" -- real_hw_ws vision_ws run_nodes start_mode.sh start_real_tracking.sh clear_all.sh restart_all.sh
printf '%s  %s\n' "$F" "$P/run_nodes/real_visual_tracker_final.py" | sha256sum -c -
sha256sum -c "$T/assets.sha256"
touch "$R/offline_ready"
printf '\nV1_OFFLINE_BUILD_AND_IMPORTS=PASS\nARCHIVE=%s\nPHYSICAL_TRACKING=NOT_TESTED\n' "$T"
