#!/bin/bash
set -e -o pipefail
P="$(cd -- "$(dirname -- "$0")/../vision" && pwd -P)"
source "$P/../env.sh"
# Camera-only test; never start hardware or motion. The user must release D435 from other stacks first.
if pgrep -af 'realsense2_camera_node|[r]ealsense2_camera.*rs_launch.py' | grep -v 'pgrep' >/dev/null; then echo 'D435 may already be in use; stop its existing owner first.'; exit 1; fi
# No pre-existing nodes in this historical domain; do not attach to another stack.
existing=$(timeout 8s ros2 node list --no-daemon)
[[ -z $existing ]] || { printf 'Domain 201 already in use:\n%s\n' "$existing"; exit 1; }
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
start detector ros2 run object_detector object_detector --ros-args --params-file "$P/vision_ws/src/object_detector/config/detector.yaml" -p backend:=blue_block -p model:="$P/vision_ws/yolo11s.pt" -p image_topic:=/camera/camera/color/image_raw -p use_sim_time:=false
start tracker ros2 run object_tracker object_tracker --ros-args -p use_sim_time:=false
cd "$P"
start sam2 env PYTHONPATH="$P/third_party/sam2:$PYTHONPATH" "$P/.venv-sam2/bin/python" -m object_segmenter.segmenter_node --ros-args -p checkpoint:="$P/third_party/sam2/checkpoints/sam2.1_hiera_small.pt" -p image_topic:=/camera/camera/color/image_raw -p use_sim_time:=false
start mask3d ros2 run object_localizer mask_localizer --ros-args --params-file "$P/vision_ws/src/object_localizer/config/realsense.yaml" -p world_frame:=camera_color_optical_frame -p use_sim_time:=false
printf 'V1 camera-only startup requested. Logs: %s\nCtrl+C stops only these process groups.\n' "$L"
wait -n "${pids[@]}"
