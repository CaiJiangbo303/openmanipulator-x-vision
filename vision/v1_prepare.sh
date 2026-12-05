#!/usr/bin/env bash
set -e -o pipefail
export GIT_OPTIONAL_LOCKS=0
# Run in the normal WSL shell; re-exec with clean ROS overlay environment.
if [[ ${V1_CLEAN_ENV:-0} != 1 ]]; then
  exec env -i HOME="$HOME" USER="$(id -un)" PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin LANG=C.UTF-8 V1_CLEAN_ENV=1 /bin/bash --noprofile --norc "$0" "$@"
fi
export GIT_OPTIONAL_LOCKS=0
S="$HOME/openmanipulator-x-vision"
P="$HOME/openmanipulator-x-vision-v1"
B=4482430af799c5be33ad814e77f62d0700bbf34a
F=a713b2915e3c54e79dae7a06b96ef10506625c1b6b525700a829a4b41300bedc
cd "$P"
[[ $(git rev-parse --show-toplevel) == "$P" && $(git rev-parse HEAD) == "$B" && $(git rev-parse 'real-vision-tracking-v0.1^{commit}') == "$B" ]]
[[ $(realpath "$S") != $(realpath "$P") ]]
# No changes to tracked historical runtime files; README may have archive edits.
git diff --exit-code "$B" -- real_hw_ws vision_ws run_nodes start_mode.sh start_real_tracking.sh clear_all.sh restart_all.sh
printf '%s  %s\n' "$F" run_nodes/real_visual_tracker_final.py | sha256sum -c -
A="$P/archive_v1"
R="$P/v1_runtime"
# Refuse destination symlinks pointing outside the isolated checkout.
python3 - "$P" <<'PY'
import sys
from pathlib import Path
p=Path(sys.argv[1]).resolve()
for rel in ('archive_v1','v1_runtime','real_hw_ws','vision_ws','third_party/sam2','.venv-sam2','camera_world_calibration_points.csv','vision_ws/yolo11s.pt','third_party/sam2/checkpoints/sam2.1_hiera_small.pt','real_hw_ws/build','real_hw_ws/install','real_hw_ws/log','vision_ws/build','vision_ws/install','vision_ws/log','third_party/sam2/sam2'):
    q=p/rel
    if not q.resolve().is_relative_to(p):
        raise SystemExit(f'Unsafe external destination: {q}')
PY
mkdir -p "$A" "$R" "$P/vision_ws" "$P/third_party/sam2/checkpoints"
T="$A/reproduction_$(date +%Y%m%d_%H%M%S)"
mkdir "$T"
exec > >(tee "$T/prepare.log") 2>&1
trap 'echo "PREPARE FAILED: see $T/prepare.log"' ERR
printf 'BASE=%s\n' "$B" > "$T/baseline.txt"
git ls-tree -r --name-only "$B" > "$T/source_files.txt"
date -Is > "$T/captured_at.txt"
cp /etc/os-release "$T/os-release.txt"
dpkg-query -W > "$T/apt_packages.txt"
/usr/bin/python3 -m pip list --format=freeze > "$T/system_python_packages.txt" 2>&1 || echo 'WARN: pip inventory unavailable'
nvidia-smi > "$T/nvidia_smi.txt" 2>&1 || true
printf '\n===== 1. MODEL ASSETS =====\n'
copy_model() {
  local rel=$1 size=$2 alt=$3 from
  from="$A/models/$alt"
  [[ -f $from ]] || from="$S/$rel"
  [[ -f $from && $(stat -c%s "$from") == "$size" ]] || { echo "MISSING OR SIZE MISMATCH: $from"; return 1; }
  if [[ -e $P/$rel ]]; then cmp -s "$from" "$P/$rel" || { echo "Existing V1 model differs: $rel"; return 1; }
  else cp --reflink=auto -p "$from" "$P/$rel"; fi
  printf 'source=%s; historical size=%s; byte identity to source verified; original historical SHA unavailable\n' "$from" "$size" >> "$T/provenance.txt"
  sha256sum "$P/$rel" >> "$T/assets.sha256"
}
copy_model vision_ws/yolo11s.pt 19313732 yolo11s.pt
copy_model third_party/sam2/checkpoints/sam2.1_hiera_small.pt 184416285 sam2.1_hiera_small.pt
printf '\n===== 2. CALIBRATION =====\n'
CAL=camera_world_calibration_points.csv
if git cat-file -e "$B:$CAL" 2>/dev/null; then
  git show "$B:$CAL" > "$T/$CAL"
  echo 'CSV: exact V1 Git blob' >> "$T/provenance.txt"
else
  C="$A/calibration/$CAL"; [[ -f $C ]] || C="$S/$CAL"
  [[ -f $C ]] || { echo 'MISSING calibration CSV'; exit 1; }
  cp -p "$C" "$T/$CAL"
  echo "CSV candidate: $C" >> "$T/provenance.txt"
fi
if [[ -e $P/$CAL ]]; then cmp -s "$T/$CAL" "$P/$CAL" || { echo 'V1 calibration CSV differs'; exit 1; }
else cp -p "$T/$CAL" "$P/$CAL"; fi
H="$HOME/vision_diagnostics/h1_0/calibration/original_sha256.txt"
if [[ -f $H ]]; then cp -p "$H" "$T/historical_calibration_hashes.txt"; fi
python3 - "$P" "$H" "$B" "$T" <<'PY'
import hashlib, subprocess, sys
from pathlib import Path
p,h,base,t=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4])
paths=['camera_world_calibration_points.csv','run_nodes/calibrate_camera_world.py','run_nodes/publish_calibrated_camera_tf.py']
record=[]
for rel in paths:
    f=p/rel
    digest=hashlib.sha256(f.read_bytes()).hexdigest()
    historical=[]
    if h.is_file():
        for line in h.read_text().splitlines():
            parts=line.split(maxsplit=1)
            if len(parts)==2 and Path(parts[1].lstrip('*')).name==f.name: historical.append(parts[0])
    tracked=subprocess.run(['git','-C',str(p),'cat-file','-e',base+':'+rel],capture_output=True).returncode==0
    git_match=tracked and hashlib.sha256(subprocess.check_output(['git','-C',str(p),'show',base+':'+rel])).hexdigest()==digest
    status='MATCH_GIT' if git_match else ('MATCH_HISTORICAL_SHA' if digest in historical else ('MISMATCH_HISTORICAL_SHA' if historical else 'UNVERIFIED_HISTORY'))
    if historical and digest not in historical: status+='; H1 hash differs' if git_match else ''
    record.append(f'{status} {digest} {rel}')
(t/'calibration_check.txt').write_text('\n'.join(record)+'\n')
print('\n'.join(record))
PY
sha256sum "$P/$CAL" >> "$T/assets.sha256"
printf '\n===== 3. LOCAL SAM2 RUNTIME =====\n'
[[ -d $S/third_party/sam2/sam2 && -x $S/.venv-sam2/bin/python ]]
# Copy the present SAM2 import package, including Hydra configuration files.
# This is a current snapshot, not proof of the historical SAM2 commit.
if [[ ! -d $P/third_party/sam2/sam2 ]]; then
  cp -a --reflink=auto "$S/third_party/sam2/sam2" "$P/third_party/sam2/"
fi
record_repo() {
  local repo="$1" name="$2" top
  if top=$(git -C "$repo" rev-parse --show-toplevel 2>/dev/null) &&
     [[ "$top" == "$repo" ]] &&
     git -C "$repo" rev-parse HEAD > "$T/${name}_commit.txt" 2>/dev/null; then
    git -C "$repo" status --porcelain > "$T/${name}_status.txt" || true
    echo "Git metadata: $name OK"
  else
    echo "UNKNOWN: no valid Git metadata" > "$T/${name}_commit.txt"
    echo "WARNING: $name Git metadata unavailable; continuing"
  fi
}

record_repo "$S/third_party/sam2" sam2_source
record_repo "$HOME/manipulator-x" senior_repo
# Re-create a venv rather than moving a venv. Reuse local wheel contents on the same WSL/Python ABI.
OLD_SITE="$S/.venv-sam2/lib/python3.10/site-packages"
NEW_SITE="$P/.venv-sam2/lib/python3.10/site-packages"
[[ -d $OLD_SITE ]]
if [[ ! -f $R/sam2_copy_complete ]]; then
  /usr/bin/python3 -m venv --system-site-packages --without-pip "$P/.venv-sam2"
  cp -a --reflink=auto "$OLD_SITE/." "$NEW_SITE/"
  python3 - "$S" "$P" "$NEW_SITE" <<'PY'
import sys
from pathlib import Path
old,new,site=sys.argv[1:]
for f in list(Path(site).glob('*.pth'))+list(Path(site).glob('__editable__*.py')):
    if f.is_file() and not f.is_symlink():
        s=f.read_text(); n=s.replace(old+'/',new+'/')
        if s!=n: f.write_text(n)
for root in (Path(new)/'.venv-sam2',Path(new)/'third_party/sam2/sam2'):
    for f in root.rglob('*'):
        if f.is_symlink() and f.resolve().is_relative_to(Path(old)):
            raise SystemExit(f'External symlink to active repo: {f}')
PY
  touch "$R/sam2_copy_complete"
fi
"$P/.venv-sam2/bin/python" -m pip list --format=freeze > "$T/sam2_python_packages.txt" 2>&1 || true
printf '\n===== 4. BUILD BOTH WORKSPACES =====\n'
source /opt/ros/humble/setup.bash
export CMAKE_BUILD_PARALLEL_LEVEL=2 MAKEFLAGS=-j2 OPENBLAS_NUM_THREADS=1
# No rosdep install, no sudo, no package changes to the common OS.
for ws in real_hw_ws vision_ws; do
  (
    cd "$P/$ws"
    colcon list | tee "$T/${ws}_packages.txt"
    colcon build --parallel-workers 2 --symlink-install
  ) 2>&1 | tee "$T/${ws}_build.log"
  source "$P/$ws/install/local_setup.bash"
done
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
