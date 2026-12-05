import os
import sys
import json
import subprocess
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent

assert os.environ.get("ROS_DOMAIN_ID") == "201"

results = []

for i in range(3):

    print(f"\n===== GRASP GEOMETRY {i+1}/3 =====")

    for name in (
        "targets/target.json",
        "targets/grasp_target.json",
        "targets/rgbd_snapshot.npz"
    ):
        (ROOT/name).unlink(missing_ok=True)

    for name in (
        "scripts/perception/locate_once.py",
        "scripts/planning/build_grasp_target.py"
    ):

        subprocess.run(
            [sys.executable, "-u", str(ROOT/name)],
            cwd=ROOT,
            check=True,
            timeout=30
        )

    result = json.loads(
        (ROOT/"targets/grasp_target.json").read_text()
    )

    assert result["execution_authorized"] is False

    results.append(result)

centers = np.array([
    r["object_center_m"]
    for r in results
])

grasps = np.array([
    r["grasp_xyz_m"]
    for r in results
])

heights = np.array([
    r["object_height_m"]
    for r in results
])

timestamps = [
    r["source_timestamp"]
    for r in results
]

assert np.all(np.diff(timestamps)>0)

deviation = np.linalg.norm(
    grasps-grasps.mean(axis=0),
    axis=1
)*1000

print("\n===== DYNAMIC GRASP GEOMETRY =====")

print("OBJECT CENTERS MM =")
print(np.round(centers*1000, 2))

print("OBJECT HEIGHTS MM =",
      np.round(heights*1000, 2))

print("GRASP DEVIATION MM =",
      np.round(deviation, 2))

print("LATEST PREGRASP MM =",
      np.round(
          np.array(results[-1]["pregrasp_xyz_m"])*1000,
          2
      ))

print("LATEST GRASP MM =",
      np.round(grasps[-1]*1000, 2))

print("GEOMETRY PIPELINE = PASS")
print("MOTION GOALS SENT = 0")
print("GRIPPER COMMANDS SENT = 0")
