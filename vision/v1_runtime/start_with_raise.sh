#!/bin/bash
set -e -o pipefail

P="$(cd "$(dirname "$0")/.." && pwd -P)"

if [[ "${V1_ENTRY_CLEAN:-0}" != 1 ]]; then
    exec env -i \
        HOME="$HOME" USER="$(id -un)" \
        PATH=/usr/local/bin:/usr/bin:/bin \
        LANG=C.UTF-8 \
        V1_ENTRY_CLEAN=1 \
        TRACK_CLASS="${TRACK_CLASS:-}" \
        bash "$P/v1_runtime/start_with_raise.sh" "$@"
fi

source "$P/v1_runtime/env_with_raise.sh"
cd "$P"

case "${1:-help}" in

check)
    echo "===== V1 LAUNCH CHECK ====="
    bash -n v1_runtime/vision.sh
    bash -n v1_runtime/env.sh
    ros2 launch open_manipulator_x_bringup \
        hardware.launch.py --show-args

    echo "V1 STARTUP CONFIG CHECK = PASS"
    ;;

vision)
    exec bash v1_runtime/vision.sh
    ;;

hardware)
    test -c /dev/ttyUSB0 || {
        echo "SERIAL DEVICE NOT CONNECTED"
        exit 1
    }

    if fuser -s /dev/ttyUSB0 ||
       pgrep -f '[r]os2_control_node' >/dev/null; then
        echo "EXISTING HARDWARE OWNER: STOP AND CHECK FIRST"
        exit 1
    fi

    echo "WARNING: MOTOR TORQUE WILL BE ENABLED."
    echo "Support the arm and prepare emergency stop."
    read -rp "Type ENABLE to proceed: " answer
    [[ "$answer" == "ENABLE" ]] || exit 1

    exec ros2 launch open_manipulator_x_bringup \
        hardware.launch.py \
        use_sim:=false \
        use_fake_hardware:=false \
        port_name:=/dev/ttyUSB0 \
        start_rviz:=false \
        startup_pose:=none \
        disable_torque_at_init:=false
    ;;

tf)
    exec python3 -u \
        run_nodes/publish_calibrated_camera_tf.py
    ;;

tracking)
    echo "===== TRACKING PRECHECK ====="

    controllers=$(python3 -B "$P/v1_runtime/check_controllers.py")
    echo "$controllers"

    echo "$controllers" |
        grep -E '^arm_controller[[:space:]].*[[:space:]]active[[:space:]]*$'

    for topic in \
        /joint_states \
        /camera/camera/color/image_raw \
        /object_localizer/detections_3d_mask
    do
        timeout 8s ros2 topic echo --once \
            "$topic" --qos-profile sensor_data >/dev/null
        echo "DATA READY: $topic"
    done

    python3 - <<'PY'
import time
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

rclpy.init()
node = Node("v1_startup_precheck")
buf = Buffer()
listener = TransformListener(buf, node)

try:
    end = time.monotonic() + 5
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
        if buf.can_transform(
            "world", "camera_color_optical_frame", Time()
        ):
            print("WORLD CAMERA TF = PASS")
            break
    else:
        raise RuntimeError("WORLD CAMERA TF = FAIL")
finally:
    node.destroy_node()
    rclpy.shutdown()
PY

    [[ -n "$TRACK_CLASS" ]] || {
        echo "Specify TRACK_CLASS before physical tracking."
        exit 1
    }

    echo "Target class: $TRACK_CLASS"
    echo "Confirm safe initial pose and clear workspace."
    read -rp "Type TRACK to enable motion: " answer
    [[ "$answer" == "TRACK" ]] || exit 1

    python3 -u v1_runtime/raise_v1.py

    exec python3 -u \
        run_nodes/real_visual_tracker_final.py
    ;;

status)
    echo "===== V1 DOMAIN: $ROS_DOMAIN_ID ====="
    ros2 node list --no-daemon
    ros2 topic list --no-daemon
    ;;

*)
    echo "Usage: $0 {check|vision|hardware|tf|tracking|status}"
    ;;
esac
