#!/bin/bash
set -e -o pipefail
P="$(cd -- "$(dirname -- "$0")/../vision" && pwd -P)"
source "$P/../env.sh"
# Attach perception to the existing camera.
# Never start hardware, MoveIt or another camera.

exec 9>"$P/../integration/.perception.lock"

flock -n 9 || {
    echo "PERCEPTION STACK ALREADY RUNNING"
    exit 1
}

python3 - <<'CHECK'
import time
import rclpy

rclpy.init()
node = rclpy.create_node("vision_attach_preflight")

try:
    deadline = time.monotonic()+3

    while time.monotonic()<deadline:
        rclpy.spin_once(node,timeout_sec=.1)

    names = [
        name for name,ns
        in node.get_node_names_and_namespaces()
    ]

    duplicate = [
        n for n in names
        if any(k in n.lower() for k in (
            "object_detector",
            "object_tracker",
            "object_segmenter",
            "segmenter_node",
            "mask_localizer",
            "object_localizer"
        ))
    ]

    if duplicate:
        raise RuntimeError(
            "VISION NODES ALREADY RUNNING: "
            + str(duplicate)
        )

    topics = (
        "/camera/camera/color/image_raw",
        "/camera/camera/aligned_depth_to_color/image_raw",
        "/camera/camera/color/camera_info"
    )

    for topic in topics:
        count = len(
            node.get_publishers_info_by_topic(topic)
        )

        print(topic,"PUBLISHERS =",count)

        if count != 1:
            raise RuntimeError(
                "EXPECTED ONE CAMERA PUBLISHER: "
                + topic
            )

    outputs = (
        "/object_detector/detections",
        "/object_localizer/detections_3d_mask"
    )

    for topic in outputs:
        if node.get_publishers_info_by_topic(topic):
            raise RuntimeError(
                "EXISTING VISION PUBLISHER: "
                + topic
            )

    print("EXISTING CAMERA GRAPH = PASS")
    print("PERCEPTION DUPLICATE CHECK = PASS")

finally:
    node.destroy_node()
    rclpy.shutdown()
CHECK

L="$P/v1_runtime/vision_$(date +%Y%m%d_%H%M%S)"; mkdir "$L"
pids=()
cleanup() { for pid in "${pids[@]}"; do kill -INT -- "-$pid" 2>/dev/null || true; done; for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done; }
trap cleanup EXIT
trap 'exit 130' INT TERM
start() { local name=$1; shift; setsid "$@" > "$L/$name.log" 2>&1 & pids+=("$!"); }
cd "$P/vision_ws"
start detector ros2 run object_detector object_detector --ros-args --params-file "$P/vision_ws/src/object_detector/config/detector.yaml" -p backend:=blue_block -p model:="$P/vision_ws/yolo11s.pt" -p image_topic:=/camera/camera/color/image_raw -p use_sim_time:=false
start tracker ros2 run object_tracker object_tracker --ros-args -p use_sim_time:=false
cd "$P"
start sam2 env PYTHONPATH="$P/third_party/sam2:$PYTHONPATH" "$P/.venv-sam2/bin/python" -m object_segmenter.segmenter_node --ros-args -p process_every_n_frames:=2 -p profile_every_n_processed:=10 -p checkpoint:="$P/third_party/sam2/checkpoints/sam2.1_hiera_small.pt" -p image_topic:=/camera/camera/color/image_raw -p use_sim_time:=false
start mask3d ros2 run object_localizer mask_localizer --ros-args --params-file "$P/vision_ws/src/object_localizer/config/realsense.yaml" -p world_frame:=camera_color_optical_frame -p use_sim_time:=false
printf 'DYNAMIC PERCEPTION startup requested. Logs: %s\nCtrl+C stops only these process groups.\n' "$L"
wait -n "${pids[@]}"
