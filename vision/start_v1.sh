#!/bin/bash
set -e -o pipefail

P="$(cd "$(dirname "$0")" && pwd -P)"

if [[ "${V1_ALL_CLEAN:-0}" != 1 ]]; then
    exec env -i \
        HOME="$HOME" USER="$(id -un)" \
        PATH=/usr/local/bin:/usr/bin:/bin \
        LANG=C.UTF-8 \
        DISPLAY="${DISPLAY:-}" \
        WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-}" \
        XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-}" \
        XAUTHORITY="${XAUTHORITY:-}" \
        V1_ALL_CLEAN=1 \
        TRACK_CLASS="${TRACK_CLASS:-blue block}" \
        bash "$P/start_v1.sh" "$@"
fi

source "$P/v1_runtime/env.sh"
cd "$P"

MODE="${1:-all}"
HWFILE="$P/v1_runtime/hardware.pid"

if [[ "$MODE" == "stop-hardware" ]]; then
    test -f "$HWFILE"
    read -r pid stamp < "$HWFILE"
    test -r "/proc/$pid/stat"
    [[ "$(awk '{print $22}' "/proc/$pid/stat")" == "$stamp" ]]
    echo "Support the arm before disabling hardware."
    read -rp "Type STOP: " answer
    [[ "$answer" == STOP ]] || exit 1
    kill -INT -- "-$pid"
    echo "Hardware shutdown requested."
    exit 0
fi

[[ "$MODE" == all || "$MODE" == vision ]] || exit 1

existing=$(timeout 8s ros2 node list --no-daemon)
[[ -z "$existing" ]] || {
    echo "V1 ROS domain already in use:"
    echo "$existing"
    exit 1
}

if pgrep -f '[r]ealsense2_camera_node' >/dev/null; then
    echo "RealSense already in use."
    exit 1
fi

if [[ "$MODE" == all ]]; then
    test -c /dev/ttyUSB0 || {
        echo "Mechanical arm not connected."
        exit 1
    }
fi

L="$P/v1_runtime/full_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$L"

pids=()

cleanup() {
    for ((i=${#pids[@]}-1; i>=0; i--)); do
        kill -INT -- "-${pids[i]}" 2>/dev/null || true
    done
    echo "Vision and tracking shutdown requested."
    if [[ -f "$HWFILE" ]]; then
        echo "Hardware may still be enabled."
        echo "Support the arm, then run:"
        echo "./start_v1.sh stop-hardware"
    fi
    echo "Logs: $L"
}

trap cleanup EXIT
trap 'exit 130' INT TERM

start() {
    local name="$1"
    shift
    echo "Starting $name ..."
    setsid "$@" > "$L/$name.log" 2>&1 &
    pids+=("$!")
}

RGB=/camera/camera/color/image_raw

start camera \
    ros2 launch realsense2_camera rs_launch.py \
    enable_color:=true \
    enable_depth:=true \
    enable_sync:=true \
    align_depth.enable:=true \
    rgb_camera.color_profile:=640x480x30 \
    depth_module.depth_profile:=640x480x30

timeout 30s ros2 topic echo --once "$RGB" \
    --qos-profile sensor_data >/dev/null

echo "CAMERA = READY"

start detector \
    ros2 run object_detector object_detector \
    --ros-args \
    --params-file "$P/vision_ws/src/object_detector/config/detector.yaml" \
    -p backend:=yolo \
    -p model:="$P/vision_ws/yolo11s.pt" \
    -p image_topic:="$RGB" \
    -p use_sim_time:=false

start tracker \
    ros2 run object_tracker object_tracker

start sam2 \
    env PYTHONPATH="$P/third_party/sam2:$PYTHONPATH" \
    "$P/.venv-sam2/bin/python" \
    -m object_segmenter.segmenter_node \
    --ros-args \
    -p checkpoint:="$P/third_party/sam2/checkpoints/sam2.1_hiera_small.pt" \
    -p image_topic:="$RGB" \
    -p use_sim_time:=false

start mask3d \
    ros2 run object_localizer mask_localizer \
    --ros-args \
    --params-file "$P/vision_ws/src/object_localizer/config/realsense.yaml" \
    -p world_frame:=camera_color_optical_frame \
    -p use_sim_time:=false

start viewer \
    env PYTHONPATH="$P/vision_ws/src/vision_debug_viewer:$PYTHONPATH" \
    python3 -u -m vision_debug_viewer.viewer_node \
    --ros-args \
    -r "/camera/image:=$RGB"

start calibration_tf \
    python3 -u run_nodes/publish_calibrated_camera_tf.py

sleep 10

for pid in "${pids[@]}"; do
    kill -0 "$pid" 2>/dev/null || {
        echo "NODE STARTUP FAILED: check $L"
        exit 1
    }
done

grep -q 'STATIC TF BROADCAST = PASS' \
    "$L/calibration_tf.log"

echo "========================================"
echo " V1 PERCEPTION + VIEWER + TF READY"
echo "========================================"

if [[ "$MODE" == vision ]]; then
    wait -n "${pids[@]}"
    exit
fi

if fuser -s /dev/ttyUSB0 ||
   pgrep -f '[r]os2_control_node' >/dev/null; then
    echo "Existing hardware owner detected."
    exit 1
fi

echo "WARNING: MOTOR TORQUE WILL BE ENABLED."
echo "Support the arm and confirm a safe workspace."

read -rp "Type ENABLE: " answer
[[ "$answer" == ENABLE ]] || exit 1

nohup setsid ros2 launch \
    open_manipulator_x_bringup hardware.launch.py \
    use_sim:=false \
    use_fake_hardware:=false \
    port_name:=/dev/ttyUSB0 \
    start_rviz:=false \
    startup_pose:=none \
    disable_torque_at_init:=false \
    </dev/null > "$L/hardware.log" 2>&1 &

hw=$!
sleep 2

kill -0 "$hw"

echo "$hw $(awk '{print $22}' "/proc/$hw/stat")" \
    > "$HWFILE"

sleep 8

echo "===== START FINAL TRACKER ====="

TRACK_CLASS="$TRACK_CLASS" \
    ./v1_runtime/start.sh tracking
